"""
The task queue: states, dependencies, leases, retries. No I/O except storage.

A task is ``pending`` until its dependencies have succeeded and its
``run_after`` time has come; a worker ``claim``s it, which gives it a lease
(``running``) it must keep extending with heartbeats. A lease that runs out
(a worker died, the process restarted) returns the task to ``pending`` with
one attempt spent; attempts are capped, so a task that keeps killing its
worker ends ``failed``, not in an endless loop. A task whose dependency
failed or was cancelled is ``cancelled`` and says why.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from homeassistant.helpers.storage import Store

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

STORAGE_KEY = "home_generative_agent.hga_new_tasks"
STORAGE_VERSION = 1
MAX_KEPT_FINISHED = 200


class State(StrEnum):
    """Task states."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL = {State.SUCCEEDED, State.FAILED, State.CANCELLED}


@dataclass(slots=True)
class Task:
    """One unit of work."""

    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: f"t-{uuid.uuid4().hex[:10]}")
    state: State = State.PENDING
    priority: int = 5  # lower runs first
    depends_on: list[str] = field(default_factory=list)
    run_after: float = 0.0
    attempts: int = 0
    max_attempts: int = 3
    lease_owner: str | None = None
    lease_until: float = 0.0
    heartbeat_at: float = 0.0
    created: float = 0.0
    started: float = 0.0
    finished: float = 0.0
    result: dict[str, Any] | None = None
    error: str | None = None
    source: str = "user"  # user | schedule:<name> | agent:<id>

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        d = asdict(self)
        d["state"] = self.state.value
        return d


class TaskQueue:
    """Bounded, persisted queue."""

    def __init__(
        self,
        hass: HomeAssistant | None = None,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """``hass=None`` keeps everything in memory (tests)."""
        self._tasks: dict[str, Task] = {}
        self._store: Store | None = (
            Store(hass, STORAGE_VERSION, STORAGE_KEY) if hass is not None else None
        )
        self._clock = clock
        self.recovered = 0

    # -- persistence -------------------------------------------------------

    def dump(self) -> dict[str, Any]:
        """Return the persisted form of the queue."""
        return {"tasks": [t.as_dict() for t in self._tasks.values()]}

    def load(self, data: dict[str, Any]) -> None:
        """Load persisted tasks; a task left ``running`` is from a dead process."""
        for raw in data.get("tasks", []):
            try:
                raw = dict(raw)  # noqa: PLW2901
                raw["state"] = State(raw["state"])
                task = Task(**raw)
            except (TypeError, ValueError, KeyError):
                continue
            self._tasks[task.id] = task
        for task in self._tasks.values():
            if task.state is State.RUNNING:
                self._release(task, "process restarted")

    def changed(self) -> None:
        """Mark the queue as changed (the owner persists it)."""

    # -- adding ------------------------------------------------------------

    def add(self, task: Task) -> Task:
        """Add a task after checking its dependencies exist."""
        missing = [d for d in task.depends_on if d not in self._tasks]
        if missing:
            msg = f"unknown dependency: {', '.join(missing)}"
            raise ValueError(msg)
        task.created = self._clock()
        self._tasks[task.id] = task
        self._trim()
        return task

    def _trim(self) -> None:
        done = sorted(
            (t for t in self._tasks.values() if t.state in TERMINAL),
            key=lambda t: t.finished,
        )
        referenced = {d for t in self._tasks.values() for d in t.depends_on}
        for t in done[: max(0, len(done) - MAX_KEPT_FINISHED)]:
            if t.id not in referenced:
                del self._tasks[t.id]

    # -- reading -----------------------------------------------------------

    def get(self, task_id: str) -> Task | None:
        """Return one task."""
        return self._tasks.get(task_id)

    def all(self, state: State | None = None) -> list[Task]:
        """Return tasks (oldest first), optionally of one state."""
        rows = [t for t in self._tasks.values() if state is None or t.state is state]
        return sorted(rows, key=lambda t: t.created)

    def _deps_state(self, task: Task) -> str:
        """Return ``ok``, ``waiting`` or the id of a dependency that ended badly."""
        waiting = False
        for dep_id in task.depends_on:
            dep = self._tasks.get(dep_id)
            if dep is None or dep.state in (State.FAILED, State.CANCELLED):
                return dep_id
            if dep.state is not State.SUCCEEDED:
                waiting = True
        return "waiting" if waiting else "ok"

    def settle_dependencies(self) -> int:
        """Cancel pending tasks whose dependency failed; return how many."""
        n = 0
        for task in self.all(State.PENDING):
            dep = self._deps_state(task)
            if dep not in ("ok", "waiting"):
                self._finish(task, State.CANCELLED, f"dependency {dep} did not succeed")
                n += 1
        return n

    def ready(self) -> list[Task]:
        """Return pending tasks that may run now, best first."""
        now = self._clock()
        out = [
            t
            for t in self.all(State.PENDING)
            if t.run_after <= now and self._deps_state(t) == "ok"
        ]
        return sorted(out, key=lambda t: (t.priority, t.created))

    # -- working -----------------------------------------------------------

    def claim(self, worker: str, lease_s: float) -> Task | None:
        """Give the best ready task to ``worker`` under a lease."""
        self.settle_dependencies()
        ready = self.ready()
        if not ready:
            return None
        task = ready[0]
        now = self._clock()
        task.state = State.RUNNING
        task.lease_owner = worker
        task.lease_until = now + lease_s
        task.heartbeat_at = now
        task.started = now
        task.attempts += 1
        return task

    def heartbeat(self, task_id: str, worker: str, lease_s: float) -> bool:
        """Extend the lease; False when the task is no longer this worker's."""
        task = self._tasks.get(task_id)
        if (
            task is None
            or task.state is not State.RUNNING
            or task.lease_owner != worker
        ):
            return False
        now = self._clock()
        task.heartbeat_at = now
        task.lease_until = now + lease_s
        return True

    def complete(self, task_id: str, worker: str, result: dict[str, Any]) -> bool:
        """Finish a task as succeeded (only by the worker that holds it)."""
        task = self._tasks.get(task_id)
        if (
            task is None
            or task.lease_owner != worker
            or task.state is not State.RUNNING
        ):
            return False
        task.result = result
        self._finish(task, State.SUCCEEDED, None)
        return True

    def fail(
        self, task_id: str, worker: str, error: str, *, retry: bool = True
    ) -> State:
        """Record a failure: retry with backoff while attempts remain."""
        task = self._tasks.get(task_id)
        if (
            task is None
            or task.lease_owner != worker
            or task.state is not State.RUNNING
        ):
            return State.CANCELLED
        task.error = error[:300]
        if retry and task.attempts < task.max_attempts:
            task.state = State.PENDING
            task.lease_owner = None
            task.run_after = self._clock() + min(300.0, 5.0 * 2**task.attempts)
            return State.PENDING
        self._finish(task, State.FAILED, error[:300])
        return State.FAILED

    def cancel(self, task_id: str) -> bool:
        """Cancel a task that has not finished."""
        task = self._tasks.get(task_id)
        if task is None or task.state in TERMINAL:
            return False
        self._finish(task, State.CANCELLED, "cancelled")
        return True

    def recover_expired(self) -> list[Task]:
        """Return running tasks whose lease ran out to ``pending`` (or failed)."""
        now = self._clock()
        out = []
        for task in self.all(State.RUNNING):
            if task.lease_until < now:
                self._release(task, "lease expired")
                out.append(task)
        return out

    def _release(self, task: Task, why: str) -> None:
        self.recovered += 1
        task.lease_owner = None
        if task.attempts >= task.max_attempts:
            self._finish(task, State.FAILED, f"{why}; attempts used up")
        else:
            task.state = State.PENDING
            task.error = why
            task.run_after = 0.0

    def _finish(self, task: Task, state: State, error: str | None) -> None:
        task.state = state
        task.error = error if error is not None else task.error
        task.lease_owner = None
        task.finished = self._clock()
