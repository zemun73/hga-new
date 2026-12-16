"""
The "Laku noć" command and the kitchen night mode that follows it.

It switches the living room and kitchen lights off, lights the bedside lamp
and keeps the kitchen in a soft night mode until 07:00.

* living room and kitchen lights go off (only the lights that are on);
* the bedside lamp (``switch.svetlo_lampa``) goes on and stays on: nothing here
  ever switches it off again;
* the kitchen night mode (see ``environment/kitchen.py``) takes the kitchen
  over until 07:00: ten percent when somebody walks in, off after two minutes
  without presence. At 07:00 the mode ends by itself and the normal kitchen
  behaviour returns.

Every command goes through the Tool Gateway. Entities are listed here, checked
against what exists in this home, and anything missing or unavailable is
reported instead of guessed. The mode survives a restart (it is stored) and a
repeated "Laku noć" only runs it again, it never extends the end time.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .environment.kitchen import DEFAULT_BULBS
from .environment.lights import AGENT as LIGHTS_AGENT
from .memory.semantic import fold
from .night_rules import KEEP_TAG, keep_on_entities
from .types import (
    AgentIdentity,
    ExecutionOutcome,
    PermissionLevel,
    ToolCall,
    new_task_id,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .runtime import HgaNewRuntime

LOGGER = logging.getLogger(__name__)

STORAGE_KEY = "home_generative_agent.hga_new_night"
STORAGE_VERSION = 1
NIGHT_AGENT = AgentIdentity("night", PermissionLevel.CONTROLLED_EXECUTION)
END_AT = time(7, 0)

BEDSIDE_LAMP = "switch.svetlo_lampa"  # "Lampa pored kreveta", Spavaća soba
LIVING_ROOM_LIGHTS = (
    "light.lampa1",
    "light.lampa2",
    "light.lampa_3",
    "light.dnevna_soba_glavno_svetlo_switch_1",
    "light.dnevna_soba_glavno_svetlo_switch_2",
    "light.svetlo_slika",
)
KITCHEN_LIGHTS = (*DEFAULT_BULBS, "light.radno_svetlo_kuhinja")

_GOODNIGHT = re.compile(
    r"^(?:(?:hej|ej|ok|okej|hga|brain|asistente)\s+)*"
    r"(?:laku|lako|lagu)\s+noc(?:\s+(?:hga|svima|brain|asistente|dragi))*$|"
    r"^(?:hga\s+)?good\s*night(?:\s+hga)?$"
)
_BAD = {"unknown", "unavailable", "none", ""}


def is_goodnight(text: str) -> bool:
    """Return whether the whole sentence is just "Laku noć" (not a song title)."""
    flat = re.sub(r"[^\w\s]", " ", fold(text))
    return bool(_GOODNIGHT.match(" ".join(flat.split())))


def next_end(now: datetime) -> datetime:
    """Return the next 07:00 after ``now`` (local time)."""
    end = datetime.combine(now.date(), END_AT, tzinfo=now.tzinfo)
    return end if end > now else end + timedelta(days=1)


@dataclass
class NightResult:
    """What one "Laku noć" really did."""

    done: dict[str, str] = field(default_factory=dict)  # entity -> outcome
    already: list[str] = field(default_factory=list)  # nothing to do
    missing: list[str] = field(default_factory=list)  # not in this home
    kept: list[str] = field(default_factory=list)  # left on by the person's rule
    unavailable: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)  # entity -> why
    until: str | None = None

    @property
    def attempted(self) -> int:
        """Return how many entities a command was sent for."""
        return len(self.done) + len(self.failed)

    def as_dict(self) -> dict[str, Any]:
        """Return the result as plain data."""
        return {
            "done": dict(self.done),
            "already": list(self.already),
            "missing": list(self.missing),
            "kept": list(self.kept),
            "unavailable": list(self.unavailable),
            "failed": dict(self.failed),
            "until": self.until,
        }


class NightMode:
    """The "Laku noć" command and the kitchen night mode that follows it."""

    def __init__(self, hass: HomeAssistant, runtime: HgaNewRuntime) -> None:
        """Bind to the runtime."""
        self._hass = hass
        self._rt = runtime
        self._store: Store = Store(hass, STORAGE_VERSION, STORAGE_KEY)
        self.state: dict[str, Any] = {}
        self.last: dict[str, Any] | None = None

    # -- state ---------------------------------------------------------------

    async def async_load(self) -> None:
        """Load the stored mode; one that ended while Home Assistant was off is gone."""
        data = await self._store.async_load()
        self.state = data if isinstance(data, dict) else {}
        if self.state and not self.active:
            self.state = {}
            self._save()

    def _save(self) -> None:
        self._store.async_delay_save(lambda: dict(self.state), 1)

    @property
    def active(self) -> bool:
        """Return whether the night mode is on (it ends at 07:00)."""
        until = self.state.get("until")
        if not until:
            return False
        try:
            return dt_util.now() < datetime.fromisoformat(str(until))
        except ValueError:
            return False

    def since(self) -> float | None:
        """Return when the mode began (epoch seconds), or ``None`` when it is off."""
        if not self.active:
            return None
        try:
            return datetime.fromisoformat(str(self.state["since"])).timestamp()
        except (KeyError, ValueError):
            return None

    def end(self, reason: str) -> bool:
        """End the mode (nothing is switched); return whether it was on."""
        was = bool(self.state)
        if was:
            self._rt.audit.record(
                "night_ended", reason=reason, since=self.state.get("since")
            )
        self.state = {}
        self._save()
        if was:
            self._rt.notify()
        return was

    def status(self) -> dict[str, Any]:
        """Return the state for the status service and the dashboard."""
        return {
            "active": self.active,
            "since": self.state.get("since") if self.active else None,
            "until": self.state.get("until") if self.active else None,
            "ends_at": "07:00 Europe/Belgrade",
            "last": self.last,
        }

    # -- the command -----------------------------------------------------------

    def _check(self, eids: tuple[str, ...], res: NightResult) -> list[str]:
        """Return the entities that exist and answer; report the others."""
        ok = []
        for eid in eids:
            st = self._hass.states.get(eid)
            if st is None:
                res.missing.append(eid)
            elif st.state in _BAD:
                res.unavailable.append(eid)
            else:
                ok.append(eid)
        return ok

    async def _send(
        self,
        agent: AgentIdentity,
        domain: str,
        service: str,
        eids: list[str],
        res: NightResult,
    ) -> None:
        if not eids:
            return
        out = await self._rt.gateway.async_execute(
            agent,
            ToolCall(
                domain,
                service,
                list(eids),
                task_id=new_task_id(),
                reason="Laku noć",
            ),
        )
        good = out.outcome in (
            ExecutionOutcome.VERIFIED,
            ExecutionOutcome.EXECUTED,
            ExecutionOutcome.DUPLICATE,  # the same command a moment ago
        )
        for eid in eids:
            if good:
                res.done[eid] = out.outcome.value
            else:
                res.failed[eid] = f"{out.outcome.value}: {out.detail}"[:120]

    def _kept_on(self) -> set[str]:
        """Return the lights a stored rule says to leave on at "Laku noć"."""
        try:
            items = self._rt.memory.peek([KEEP_TAG])
        except Exception:
            LOGGER.exception("Could not read the keep-on rules; none applied")
            return set()
        return keep_on_entities(list(items))

    async def start(self, now: datetime | None = None) -> tuple[bool, str, NightResult]:
        """Run "Laku noć"; return (ok, the sentence to say, what was done)."""
        now = now or dt_util.now()
        res = NightResult()
        until = next_end(now)
        res.until = until.isoformat()
        was_on = self.active
        # The mode starts first: somebody still standing in the kitchen must walk
        # out and in again before the soft light comes on after the lights go off.
        if not was_on:
            self.state = {"since": now.isoformat(), "until": res.until}
            self._save()
        kitchen = self._rt.kitchen
        if kitchen is not None:
            kitchen.mark_command()
        kitchen_ids = self._check(KITCHEN_LIGHTS, res)
        living_ids = self._check(LIVING_ROOM_LIGHTS, res)
        keep = self._kept_on()
        for eids in (kitchen_ids, living_ids):
            on = [e for e in eids if self._hass.states.get(e).state == "on"]  # type: ignore[union-attr]
            res.kept += [e for e in on if e in keep]
            on = [e for e in on if e not in keep]
            res.already += [e for e in eids if e not in on]
            await self._send(LIGHTS_AGENT, "light", "turn_off", on, res)
        lamp = self._check((BEDSIDE_LAMP,), res)
        if lamp:
            if self._hass.states.get(BEDSIDE_LAMP).state == "on":  # type: ignore[union-attr]
                res.already.append(BEDSIDE_LAMP)
            else:
                await self._send(NIGHT_AGENT, "switch", "turn_on", lamp, res)
        blocked = res.attempted > 0 and not res.done
        if blocked and not was_on:
            self.state = {}  # nothing could be done: do not claim a night mode
            self._save()
        elif not was_on:
            self._rt.audit.record(
                "night_started",
                until=res.until,
                done=sorted(res.done),
                failed=res.failed,
            )
        self.last = {"at": now.isoformat(), **res.as_dict()}
        self._rt.notify()
        return not blocked, self._say(res, blocked), res

    @staticmethod
    def _say(res: NightResult, blocked: bool) -> str:  # noqa: FBT001
        if blocked:
            why = "; ".join(f"{k}: {v}" for k, v in list(res.failed.items())[:2])
            return f"Laku noć, ali ništa nisam uspeo da izvršim ({why})."
        parts = ["Laku noć."]
        off = [e for e in res.done if e.startswith("light.")]
        if off:
            parts.append(f"Ugasio sam svetla u dnevnoj sobi i kuhinji ({len(off)}).")
        else:
            parts.append("Svetla u dnevnoj sobi i kuhinji su već bila ugašena.")
        if res.kept:
            parts.append(
                "Ostavio sam upaljeno po tvom pravilu: " + ", ".join(res.kept) + "."
            )
        if BEDSIDE_LAMP in res.done:
            parts.append("Lampa pored kreveta svetli.")
        elif BEDSIDE_LAMP in res.already:
            parts.append("Lampa pored kreveta već svetli.")
        parts.append(
            f"Kuhinja je u noćnom režimu do {END_AT:%H:%M}: "
            "10% kad neko uđe, gasi se posle 2 minuta."
        )
        problems = []
        if res.failed:
            problems.append("nije uspelo: " + ", ".join(sorted(res.failed)))
        if res.missing:
            problems.append("nedostaje: " + ", ".join(sorted(res.missing)))
        if res.unavailable:
            problems.append("nedostupno: " + ", ".join(sorted(res.unavailable)))
        if problems:
            parts.append("Pažnja, " + "; ".join(problems) + ".")
        return " ".join(parts)
