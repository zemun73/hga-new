"""
Health Supervisor: look at every component, heal what can be healed, say the rest.

Each component registers a *check* (a probe that says ok / degraded / failing)
and, if there is one, a *recovery* (an async repair). One pass of the supervisor:

* probes every check, and treats a component that stopped sending heartbeats as
  degraded;
* opens one incident per unhealthy component (``health:<name>``) and closes it
  when the component is well again;
* tries the recovery, but not in a loop: it waits longer after every failed try
  (``base`` seconds, doubled each time) and gives up after ``max_attempts``,
  raising the incident to critical so the person hears about it;
* notices a component that keeps flipping between ok and not ok ("flapping")
  and says so in the incident;
* keeps a bounded history of what it did, and a heartbeat of its own that the
  task engine's watchdog watches, so nobody is left unwatched.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from ..gateway.audit import AuditLog  # noqa: TID252
    from ..tasks.incidents import IncidentManager  # noqa: TID252

FLAP_WINDOW_S = 600.0
FLAP_LIMIT = 4
MAX_HISTORY = 100


class Level(StrEnum):
    """How well a component is."""

    OK = "ok"
    DEGRADED = "degraded"
    FAILING = "failing"


@dataclass(slots=True, frozen=True)
class CheckResult:
    """The outcome of one probe."""

    level: Level = Level.OK
    detail: str = ""


OK = CheckResult()


@dataclass(slots=True)
class Check:
    """One component the supervisor watches."""

    name: str
    probe: Callable[[], CheckResult | str | None]
    recover: Callable[[], Awaitable[str | None]] | None = None
    heartbeat_s: float | None = None  # degraded if no beat for this long
    max_attempts: int = 3
    base_backoff_s: float = 60.0
    # runtime state
    level: Level = Level.OK
    detail: str = ""
    last_beat: float = 0.0
    last_ok: float = 0.0
    attempts: int = 0
    next_try: float = 0.0
    recoveries: int = 0
    given_up: bool = False
    transitions: deque[float] = field(default_factory=lambda: deque(maxlen=20))


class HealthSupervisor:
    """Watch the components, repair them, escalate what repair cannot fix."""

    def __init__(
        self,
        audit: AuditLog,
        incidents: IncidentManager,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Create a supervisor with nothing registered."""
        self.audit = audit
        self.incidents = incidents
        self.clock = clock
        self.checks: dict[str, Check] = {}
        self.history: deque[dict[str, Any]] = deque(maxlen=MAX_HISTORY)
        self.last_run = 0.0
        self.runs = 0
        self.created = clock()

    # -- registering -----------------------------------------------------------

    def register(self, check: Check) -> None:
        """Add (or replace) a check; it starts as healthy and has just beaten."""
        now = self.clock()
        check.last_beat = now
        check.last_ok = now
        self.checks[check.name] = check

    def beat(self, name: str) -> None:
        """Say that a component is alive (call from its own loop)."""
        check = self.checks.get(name)
        if check is not None:
            check.last_beat = self.clock()

    # -- the pass ----------------------------------------------------------------

    def _probe(self, check: Check, now: float) -> CheckResult:
        try:
            raw = check.probe()
        except Exception as err:  # noqa: BLE001 - a broken probe is a finding
            return CheckResult(Level.DEGRADED, f"probe failed: {err}")
        if isinstance(raw, CheckResult):
            result = raw
        elif raw:
            result = CheckResult(Level.DEGRADED, str(raw))
        else:
            result = OK
        if (
            result.level is Level.OK
            and check.heartbeat_s is not None
            and now - check.last_beat > check.heartbeat_s
        ):
            silent = round(now - check.last_beat)
            return CheckResult(Level.DEGRADED, f"no heartbeat for {silent} s")
        return result

    async def run_once(self) -> dict[str, Any]:
        """Probe everything, heal what is due, return the report."""
        now = self.clock()
        self.last_run = now
        self.runs += 1
        for check in list(self.checks.values()):
            await self._check_one(check, now)
        return self.report()

    async def _check_one(self, check: Check, now: float) -> None:
        result = self._probe(check, now)
        if result.level is not Level.OK:
            await self._unwell(check, result, now)
            return
        was_unwell = check.level is not Level.OK
        check.level, check.detail = Level.OK, ""
        check.last_ok = now
        if was_unwell:
            self._note_transition(check, now)
            self._log("recovered", check, check.detail)
            check.attempts = 0
            check.given_up = False
        self.incidents.resolve(f"health:{check.name}")

    async def _unwell(self, check: Check, result: CheckResult, now: float) -> None:
        if check.level is Level.OK:
            self._note_transition(check, now)
        check.level, check.detail = result.level, result.detail
        await self._report_incident(check)
        if check.recover is None or check.given_up or now < check.next_try:
            return
        check.attempts += 1
        try:
            note = await check.recover()
            ok = True
        except Exception as err:  # noqa: BLE001
            note, ok = str(err), False
        self._log("repair_ok" if ok else "repair_failed", check, note or "")
        if ok:
            check.recoveries += 1
            again = self._probe(check, self.clock())
            if again.level is Level.OK:
                check.level, check.detail = Level.OK, ""
                check.last_ok = self.clock()
                check.attempts = 0
                self.incidents.resolve(f"health:{check.name}")
                self._log("recovered", check, note or "")
                return
        check.next_try = now + check.base_backoff_s * 2 ** (check.attempts - 1)
        if check.attempts >= check.max_attempts:
            check.given_up = True
            await self._report_incident(check)

    async def _report_incident(self, check: Check) -> None:
        severity = (
            "critical" if check.level is Level.FAILING or check.given_up else "warning"
        )
        detail = check.detail
        if check.given_up:
            detail = f"automatic repair failed {check.attempts}x; {detail}"
        elif check.recover is not None and check.attempts:
            detail = f"repair tried {check.attempts}x; {detail}"
        if self._flapping(check):
            detail = f"keeps flapping; {detail}"
        key = f"health:{check.name}"
        existing = self.incidents.incidents.get(key)
        if existing is not None and existing.open and severity == "critical":
            if existing.severity != "critical":
                # warning -> critical: close the old one so it is announced.
                self.incidents.resolve(key)
            else:
                existing.detail = detail[:300]
                existing.count += 1
                return
        await self.incidents.open(
            key,
            f"{check.name} is {check.level.value}",
            severity=severity,
            detail=detail,
        )

    def _note_transition(self, check: Check, now: float) -> None:
        check.transitions.append(now)

    def _flapping(self, check: Check) -> bool:
        now = self.clock()
        recent = [t for t in check.transitions if now - t <= FLAP_WINDOW_S]
        return len(recent) >= FLAP_LIMIT

    def _log(self, event: str, check: Check, detail: str) -> None:
        row = {
            "at": self.clock(),
            "event": event,
            "component": check.name,
            "detail": detail[:200],
        }
        self.history.append(row)
        self.audit.record(f"health_{event}", component=check.name, detail=detail[:200])

    # -- manual repair -------------------------------------------------------------

    async def recover(self, name: str) -> dict[str, Any]:
        """Run one component's repair now, ignoring backoff (admin request)."""
        check = self.checks.get(name)
        if check is None:
            msg = f"no component called {name}"
            raise KeyError(msg)
        if check.recover is None:
            return {"component": name, "repaired": False, "note": "no repair known"}
        check.given_up = False
        check.next_try = 0.0
        check.attempts = 0
        await self._check_one(check, self.clock())
        if check.level is Level.OK and not check.recoveries:
            return {"component": name, "repaired": False, "note": "already healthy"}
        return {
            "component": name,
            "repaired": check.level is Level.OK,
            "level": check.level.value,
            "detail": check.detail,
        }

    # -- reading ---------------------------------------------------------------------

    def overall(self) -> Level:
        """Return the worst level of any component."""
        levels = {c.level for c in self.checks.values()}
        if Level.FAILING in levels or any(c.given_up for c in self.checks.values()):
            return Level.FAILING
        return Level.DEGRADED if Level.DEGRADED in levels else Level.OK

    def stale(self, max_age_s: float) -> str | None:
        """Return a problem if the supervisor itself has not run lately."""
        now = self.clock()
        last = self.last_run or self.created
        if now - last > max_age_s:
            return f"the health supervisor has not run for {round(now - last)} s"
        return None

    def report(self) -> dict[str, Any]:
        """Return the full picture."""
        now = self.clock()
        total = len(self.checks) or 1
        well = sum(c.level is Level.OK for c in self.checks.values())
        return {
            "status": self.overall().value,
            "score": round(100 * well / total),
            "last_run_age_s": round(now - self.last_run) if self.last_run else None,
            "runs": self.runs,
            "components": {
                c.name: {
                    "level": c.level.value,
                    "detail": c.detail,
                    "attempts": c.attempts,
                    "repairs": c.recoveries,
                    "gave_up": c.given_up,
                    "has_repair": c.recover is not None,
                    "heartbeat_age_s": (
                        round(now - c.last_beat) if c.heartbeat_s else None
                    ),
                    "flapping": self._flapping(c),
                }
                for c in self.checks.values()
            },
            "open_incidents": self.incidents.status()["open"],
        }

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return the latest things the supervisor did."""
        return list(self.history)[-limit:]
