"""
Task engine: workers, scheduler, watchdog, heartbeat, health and metrics.

Workers wait for work on an event, so an idle engine holds no timers at all.
The maintenance loop (scheduler and watchdog) sleeps between rounds only
while there is work or a schedule; otherwise it waits too. While a handler
runs, the worker extends the task's lease with heartbeats; if the worker or
the whole process dies, the lease runs out and the watchdog returns the task
to the queue (attempts are capped). Handlers are plain async functions
registered by kind, so every agent can be a task.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from homeassistant.helpers.storage import Store

from .queue import STORAGE_KEY, STORAGE_VERSION, TERMINAL, State, Task, TaskQueue

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.core import HomeAssistant

    from ..gateway.audit import AuditLog  # noqa: TID252
    from .incidents import IncidentManager

LOGGER = logging.getLogger(__name__)
Handler = "Callable[[Task], Awaitable[dict[str, Any]]]"


@dataclass(slots=True)
class Schedule:
    """Create a task of ``kind`` every ``every_s`` seconds."""

    name: str
    every_s: float
    kind: str
    payload: dict[str, Any]
    last_run: float = 0.0
    enabled: bool = True


class TaskEngine:
    """Owns the queue, the workers and the upkeep."""

    def __init__(  # noqa: PLR0913
        self,
        hass: HomeAssistant | None,
        audit: AuditLog,
        incidents: IncidentManager,
        *,
        workers: int = 2,
        lease_s: float = 60.0,
        task_timeout_s: float = 120.0,
        maint_interval_s: float = 15.0,
        stuck_s: float = 300.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Set sizes and timings; nothing runs until ``start``."""
        self._hass = hass
        self._audit = audit
        self.incidents = incidents
        self.queue = TaskQueue(hass, clock=clock)
        self._store: Store | None = (
            Store(hass, STORAGE_VERSION, STORAGE_KEY) if hass is not None else None
        )
        self.workers = workers
        self.on_beat: Callable[[], None] | None = None  # the health supervisor's pulse
        self.lease_s = lease_s
        self.task_timeout_s = task_timeout_s
        self.maint_interval_s = maint_interval_s
        self.stuck_s = stuck_s
        self._clock = clock
        self.handlers: dict[str, Callable[[Task], Awaitable[dict[str, Any]]]] = {}
        self.probes: dict[str, Callable[[], str | None]] = {}
        self.schedules: dict[str, Schedule] = {}
        self._worker_tasks: dict[str, asyncio.Task[None]] = {}
        self._maint: asyncio.Task[None] | None = None
        self._wake = asyncio.Event()
        self._busy = asyncio.Event()
        self._stopping = False
        self._started_at = clock()
        self._totals = {"succeeded": 0, "failed": 0, "retried": 0, "lost_leases": 0}

    # -- persistence ---------------------------------------------------------

    async def async_load(self) -> None:
        """Load queue and schedules; tasks left running are recovered."""
        if self._store is None:
            return
        data = await self._store.async_load()
        if not isinstance(data, dict):
            return
        self.queue.load(data)
        for raw in data.get("schedules", []):
            try:
                self.schedules[raw["name"]] = Schedule(**raw)
            except (TypeError, KeyError):
                continue
        if self.queue.recovered:
            await self.incidents.open(
                "recovery:restart",
                "Tasks recovered after a restart",
                detail=f"{self.queue.recovered} task(s) were running when HA stopped",
            )

    def _save(self) -> None:
        if self._store is not None:
            self._store.async_delay_save(
                lambda: (
                    self.queue.dump()
                    | {"schedules": [asdict(s) for s in self.schedules.values()]}
                ),
                5,
            )

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        """Start the workers and the maintenance loop."""
        self._stopping = False
        for n in range(self.workers):
            self._start_worker(f"w{n}")
        self._maint = self._spawn(self._maintenance_loop(), "hga_new_maintenance")
        self._wake.set()
        self._busy.set()

    def _spawn(self, coro: Any, name: str) -> asyncio.Task[None]:
        if self._hass is not None:
            return self._hass.async_create_background_task(coro, name)
        return asyncio.ensure_future(coro)

    def _start_worker(self, name: str) -> None:
        self._worker_tasks[name] = self._spawn(self._worker(name), f"hga_new_{name}")

    async def stop(self) -> None:
        """Stop everything; running tasks are cancelled and keep their lease."""
        self._stopping = True
        self._wake.set()
        self._busy.set()
        tasks = [*self._worker_tasks.values(), *([self._maint] if self._maint else [])]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._worker_tasks.clear()
        self._maint = None
        self._save()

    async def selftest(self, name: str = "w0") -> dict[str, Any]:
        """
        Stop one idle worker and report whether the watchdog brings it back.

        Touches only the engine's own worker (no device, no queue entry). It
        refuses while a task is running, so no work is cut off.
        """
        old = self._worker_tasks.get(name)
        if old is None:
            msg = f"no worker {name}"
            raise ValueError(msg)
        if any(t.state is State.RUNNING for t in self.queue.all()):
            return {"ok": False, "worker": name, "reason": "a task is running"}
        old.cancel()
        await asyncio.gather(old, return_exceptions=True)
        await self._watchdog()
        new = self._worker_tasks.get(name)
        replaced = new is not None and new is not old and not new.done()
        opened = f"worker:{name}" in self.incidents.incidents
        await asyncio.sleep(0)
        await self._watchdog()
        inc = self.incidents.incidents.get(f"worker:{name}")
        return {
            "ok": bool(replaced and opened and inc is not None and not inc.open),
            "worker": name,
            "noticed": opened,
            "restarted": replaced,
            "incident_closed": inc is not None and not inc.open,
            "workers_alive": self.health()["workers_alive"],
        }

    # -- adding --------------------------------------------------------------

    def add(
        self, kind: str, payload: dict[str, Any] | None = None, **opts: Any
    ) -> Task:
        """Queue a task and wake a worker."""
        if kind not in self.handlers:
            msg = f"no handler for task kind {kind!r}"
            raise ValueError(msg)
        task = self.queue.add(Task(kind, dict(payload or {}), **opts))
        self._audit.record(
            "task_queued", task_id=task.id, kind=kind, source=task.source
        )
        self._save()
        self._wake.set()
        self._busy.set()
        return task

    def schedule(
        self,
        name: str,
        every_s: float,
        kind: str,
        payload: dict[str, Any] | None = None,
    ) -> Schedule:
        """Create or replace a recurring task; the first run is after ``every_s``."""
        if kind not in self.handlers:
            msg = f"no handler for task kind {kind!r}"
            raise ValueError(msg)
        if every_s < 10:  # noqa: PLR2004
            msg = "a schedule needs at least 10 seconds between runs"
            raise ValueError(msg)
        sched = Schedule(
            name, float(every_s), kind, dict(payload or {}), last_run=self._clock()
        )
        self.schedules[name] = sched
        self._save()
        self._busy.set()
        return sched

    def unschedule(self, name: str) -> bool:
        """Remove a schedule."""
        found = self.schedules.pop(name, None) is not None
        self._save()
        return found

    # -- workers -------------------------------------------------------------

    async def _worker(self, name: str) -> None:
        while not self._stopping:
            task = self.queue.claim(name, self.lease_s)
            if task is None:
                self._wake.clear()
                if self.queue.ready():
                    continue
                await self._wake.wait()
                continue
            self._save()
            await self._run(name, task)
            self._save()
            self._wake.set()  # a finished task may free its dependents

    async def _run(self, worker: str, task: Task) -> None:
        handler = self.handlers.get(task.kind)
        if handler is None:
            self.queue.fail(task.id, worker, "no handler", retry=False)
            return
        runner = asyncio.ensure_future(handler(task))
        beat = max(0.05, self.lease_s / 3)
        try:
            async with asyncio.timeout(self.task_timeout_s):
                while True:
                    done, _ = await asyncio.wait({runner}, timeout=beat)
                    if done:
                        break
                    if not self.queue.heartbeat(task.id, worker, self.lease_s):
                        self._totals["lost_leases"] += 1
                        return
            result = runner.result()
        except TimeoutError:
            await self._failed(worker, task, f"timeout after {self.task_timeout_s:g} s")
            return
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001
            LOGGER.warning("task %s (%s) failed: %s", task.id, task.kind, err)
            await self._failed(worker, task, f"{type(err).__name__}: {err}")
            return
        finally:
            if not runner.done():
                runner.cancel()
        safe = result if isinstance(result, dict) else {"value": str(result)[:300]}
        if self.queue.complete(task.id, worker, safe):
            self._totals["succeeded"] += 1
            self._audit.record("task_succeeded", task_id=task.id, kind=task.kind)
            self.incidents.resolve(f"task:{task.kind}")

    async def _failed(self, worker: str, task: Task, error: str) -> None:
        self.incidents.log_error(f"task:{task.kind}", error)
        state = self.queue.fail(task.id, worker, error)
        if state is State.PENDING:
            self._totals["retried"] += 1
            return
        self._totals["failed"] += 1
        self._audit.record("task_failed", task_id=task.id, kind=task.kind, error=error)
        await self.incidents.open(
            f"task:{task.kind}", f"Task {task.kind} failed", detail=error
        )

    # -- maintenance ---------------------------------------------------------

    def _needs_maintenance(self) -> bool:
        return any(s.enabled for s in self.schedules.values()) or any(
            t.state not in TERMINAL for t in self.queue.all()
        )

    async def _maintenance_loop(self) -> None:
        while not self._stopping:
            if not self._needs_maintenance():
                self._busy.clear()
                await self._busy.wait()
                continue
            await asyncio.sleep(self.maint_interval_s)
            try:
                await self.maintenance_once()
            except Exception:
                LOGGER.exception("task maintenance failed")
                self.incidents.log_error("maintenance", "round failed")

    async def maintenance_once(self) -> None:
        """One round: scheduler, then watchdog."""
        if self.on_beat is not None:
            self.on_beat()
        self._run_schedules()
        await self._watchdog()
        self._wake.set()

    def _run_schedules(self) -> None:
        now = self._clock()
        for s in self.schedules.values():
            if not s.enabled or now - s.last_run < s.every_s:
                continue
            open_ = any(
                t.source == f"schedule:{s.name}" and t.state not in TERMINAL
                for t in self.queue.all()
            )
            s.last_run = now
            if not open_:
                self.add(s.kind, s.payload, source=f"schedule:{s.name}")

    async def _watchdog(self) -> None:
        recovered = self.queue.recover_expired()
        if recovered:
            self._totals["lost_leases"] += len(recovered)
            await self.incidents.open(
                "lease:expired",
                "A worker stopped answering",
                detail="returned to the queue: " + ", ".join(t.id for t in recovered),
            )
            self._save()
        else:
            self.incidents.resolve("lease:expired")
        for name, wt in list(self._worker_tasks.items()):
            if wt.done() and not self._stopping:
                await self.incidents.open(
                    f"worker:{name}",
                    f"Worker {name} died",
                    severity="critical",
                    detail=str(wt.exception() if not wt.cancelled() else "cancelled"),
                )
                self._start_worker(name)
            else:
                self.incidents.resolve(f"worker:{name}")
        now = self._clock()
        stuck = [
            t
            for t in self.queue.ready()
            if now - max(t.created, t.run_after) > self.stuck_s
        ]
        if stuck and not any(t.state is State.RUNNING for t in self.queue.all()):
            await self.incidents.open(
                "queue:stuck",
                "Ready tasks are not being picked up",
                detail=f"{len(stuck)} waiting",
            )
        else:
            self.incidents.resolve("queue:stuck")
        for name, probe in self.probes.items():
            try:
                problem = probe()
            except Exception as err:  # noqa: BLE001
                problem = f"probe failed: {err}"
            if problem:
                await self.incidents.open(
                    f"probe:{name}", f"{name} needs attention", detail=problem
                )
            else:
                self.incidents.resolve(f"probe:{name}")

    # -- reading -------------------------------------------------------------

    async def wait_idle(self, wait_s: float = 5.0) -> bool:
        """Wait until no task is pending (and ready) or running (tests, callers)."""
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            if not any(
                t.state is State.RUNNING
                or (t.state is State.PENDING and t in self.queue.ready())
                for t in self.queue.all()
            ):
                return True
            await asyncio.sleep(0.01)
        return False

    def health(self) -> dict[str, Any]:
        """Return ok / degraded / failing with the reasons."""
        inc = self.incidents.status()
        alive = sum(not t.done() for t in self._worker_tasks.values())
        reasons = []
        if not self._worker_tasks:
            reasons.append("engine not started")
        elif alive < self.workers:
            reasons.append(f"{alive}/{self.workers} workers alive")
        reasons += [f"{i['severity']}: {i['title']}" for i in inc["incidents"]]
        status = "ok"
        if reasons:
            status = "failing" if inc["critical"] or alive == 0 else "degraded"
        return {
            "status": status,
            "reasons": reasons,
            "workers_alive": alive,
            "open_incidents": inc["open"],
        }

    def metrics(self) -> dict[str, Any]:
        """Return counters and timings."""
        tasks = self.queue.all()
        by_state = {s.value: 0 for s in State}
        for t in tasks:
            by_state[t.state.value] += 1
        done = [
            t for t in tasks if t.state is State.SUCCEEDED and t.finished and t.started
        ]
        recent = done[-50:]
        avg = (
            sum(t.finished - t.started for t in recent) / len(recent)
            if recent
            else None
        )
        now = self._clock()
        return {
            "uptime_s": round(now - self._started_at),
            "tasks": by_state,
            "queue_depth": by_state["pending"],
            "totals": dict(self._totals),
            "recovered_leases": self.queue.recovered,
            "avg_duration_s": round(avg, 3) if avg is not None else None,
            "schedules": {
                n: {"every_s": s.every_s, "kind": s.kind, "enabled": s.enabled}
                for n, s in self.schedules.items()
            },
            "workers": {
                n: ("alive" if not t.done() else "dead")
                for n, t in self._worker_tasks.items()
            },
            "heartbeat_s": round(self.lease_s / 3, 1),
        }

    def status(self) -> dict[str, Any]:
        """Return health, metrics and the open incidents in one view."""
        return {
            "health": self.health(),
            "metrics": self.metrics(),
            "incidents": self.incidents.status(),
        }
