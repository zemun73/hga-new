# ruff: noqa: S101, ARG001, ARG005, D101, ANN003, RET504
"""HGA NEW planning and autonomy: queue, workers, leases, watchdog, incidents."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from custom_components.home_generative_agent.hga_new.gateway import AuditLog
from custom_components.home_generative_agent.hga_new.tasks import (
    IncidentManager,
    State,
    Task,
    TaskEngine,
    TaskQueue,
)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def make_queue(clock=None) -> TaskQueue:
    return TaskQueue(None, clock=clock or Clock())


# -- queue ----------------------------------------------------------------------


def test_dependencies_order_and_priority() -> None:
    q = make_queue()
    a = q.add(Task("k", priority=5))
    b = q.add(Task("k", priority=1, depends_on=[a.id]))
    c = q.add(Task("k", priority=9))
    assert [t.id for t in q.ready()] == [a.id, c.id]  # b waits for a
    got = q.claim("w", 60)
    assert got.id == a.id
    assert q.ready()[0].id == c.id
    assert q.complete(a.id, "w", {"ok": 1})
    assert [t.id for t in q.ready()] == [b.id, c.id]  # b (priority 1) first now


def test_unknown_dependency_is_refused() -> None:
    q = make_queue()
    with pytest.raises(ValueError, match="unknown dependency"):
        q.add(Task("k", depends_on=["nope"]))


def test_failed_dependency_cancels_the_dependents_with_a_reason() -> None:
    q = make_queue()
    a = q.add(Task("k", max_attempts=1))
    b = q.add(Task("k", depends_on=[a.id]))
    c = q.add(Task("k", depends_on=[b.id]))
    q.claim("w", 60)
    assert q.fail(a.id, "w", "boom") is State.FAILED
    q.settle_dependencies()
    q.settle_dependencies()
    assert q.get(b.id).state is State.CANCELLED
    assert a.id in q.get(b.id).error
    assert q.get(c.id).state is State.CANCELLED


def test_retry_with_backoff_then_failed() -> None:
    clock = Clock()
    q = make_queue(clock)
    t = q.add(Task("k", max_attempts=2))
    q.claim("w", 60)
    assert q.fail(t.id, "w", "x") is State.PENDING
    assert q.ready() == []  # backing off
    clock.t += 11
    assert q.claim("w", 60).id == t.id
    assert q.fail(t.id, "w", "x") is State.FAILED


def test_only_the_lease_holder_can_finish_or_extend() -> None:
    q = make_queue()
    t = q.add(Task("k"))
    q.claim("w1", 60)
    assert not q.complete(t.id, "w2", {})
    assert not q.heartbeat(t.id, "w2", 60)
    assert q.heartbeat(t.id, "w1", 60)
    assert q.complete(t.id, "w1", {})


def test_expired_lease_returns_the_task_and_caps_attempts() -> None:
    clock = Clock()
    q = make_queue(clock)
    t = q.add(Task("k", max_attempts=2))
    q.claim("w", 60)
    clock.t += 61
    assert [x.id for x in q.recover_expired()] == [t.id]
    assert q.get(t.id).state is State.PENDING
    q.claim("w", 60)
    clock.t += 61
    q.recover_expired()
    assert q.get(t.id).state is State.FAILED  # attempts used up
    assert "attempts used up" in q.get(t.id).error


def test_tasks_left_running_by_a_dead_process_are_recovered_on_load() -> None:
    q = make_queue()
    t = q.add(Task("k"))
    q.claim("w", 60)
    data = q.dump()
    again = make_queue()
    again.load(data)
    assert again.get(t.id).state is State.PENDING
    assert again.recovered == 1


def test_cancel_and_corrupt_entries() -> None:
    q = make_queue()
    t = q.add(Task("k"))
    assert q.cancel(t.id)
    assert not q.cancel(t.id)
    q.load({"tasks": [{"junk": 1}, {"kind": "k", "state": "wat"}]})
    assert len(q.all()) == 1


# -- incidents -----------------------------------------------------------------


async def test_incident_is_counted_not_repeated_and_critical_is_announced() -> None:
    seen: list[str] = []

    async def notify(inc) -> None:
        seen.append(inc.key)

    mgr = IncidentManager(AuditLog(None), notify=notify)
    await mgr.open("a", "A broke", detail="1")
    await mgr.open("a", "A broke", detail="2")
    inc = await mgr.open("b", "B burned", severity="critical", detail="x")
    assert mgr.incidents["a"].count == 2
    assert seen == ["b"]
    assert inc.notified
    assert [i.key for i in mgr.open_incidents()] == ["b", "a"]  # worst first
    assert mgr.resolve("a")
    assert not mgr.resolve("a")
    await mgr.open("a", "A again")  # a resolved one opens fresh
    assert mgr.incidents["a"].count == 1
    assert mgr.status()["resolved_total"] == 1


async def test_a_failing_announcement_does_not_break_incidents() -> None:
    async def notify(inc) -> None:
        msg = "down"
        raise RuntimeError(msg)

    mgr = IncidentManager(AuditLog(None), notify=notify)
    inc = await mgr.open("x", "X", severity="critical")
    assert inc.open
    assert not inc.notified
    assert mgr.errors


# -- engine --------------------------------------------------------------------


def make_engine(**kw) -> TaskEngine:
    audit = AuditLog(None)
    eng = TaskEngine(None, audit, IncidentManager(audit), **kw)
    return eng


async def test_workers_run_tasks_in_dependency_order_and_idle_without_timers() -> None:
    eng = make_engine(workers=2)
    order: list[str] = []

    async def h(task: Task) -> dict[str, Any]:
        order.append(task.payload["n"])
        await asyncio.sleep(0)
        return {"n": task.payload["n"]}

    eng.handlers["k"] = h
    eng.start()
    try:
        a = eng.add("k", {"n": "a"})
        b = eng.add("k", {"n": "b"}, depends_on=[a.id])
        c = eng.add("k", {"n": "c"}, depends_on=[b.id])
        assert await eng.wait_idle()
        assert order == ["a", "b", "c"]
        assert eng.queue.get(c.id).state is State.SUCCEEDED
        assert eng.queue.get(c.id).result == {"n": "c"}
        assert eng.metrics()["totals"]["succeeded"] == 3
        assert eng.health()["status"] == "ok"
    finally:
        await eng.stop()


async def test_failure_is_retried_then_becomes_an_incident_and_clears_on_success() -> (
    None
):
    eng = make_engine(workers=1)
    calls = {"n": 0}

    async def flaky(task: Task) -> dict[str, Any]:
        calls["n"] += 1
        msg = "no luck"
        raise RuntimeError(msg)

    async def good(task: Task) -> dict[str, Any]:
        return {}

    eng.handlers["flaky"] = flaky
    eng.handlers["good"] = good
    eng.start()
    try:
        t = eng.add("flaky", max_attempts=1)
        assert await eng.wait_idle()
        assert eng.queue.get(t.id).state is State.FAILED
        assert "no luck" in eng.queue.get(t.id).error
        assert "task:flaky" in eng.incidents.incidents
        assert eng.incidents.incidents["task:flaky"].open
        assert eng.health()["status"] == "degraded"
        eng.handlers["flaky"] = good
        eng.add("flaky")
        assert await eng.wait_idle()
        assert not eng.incidents.incidents["task:flaky"].open
        assert eng.health()["status"] == "ok"
    finally:
        await eng.stop()


async def test_heartbeat_keeps_a_long_task_alive_past_its_first_lease() -> None:
    eng = make_engine(workers=1, lease_s=0.3, task_timeout_s=5)

    async def slow(task: Task) -> dict[str, Any]:
        await asyncio.sleep(0.8)  # longer than the lease
        return {"done": True}

    eng.handlers["slow"] = slow
    eng.start()
    try:
        t = eng.add("slow")
        assert await eng.wait_idle(5)
        assert eng.queue.get(t.id).state is State.SUCCEEDED
        assert eng.queue.get(t.id).attempts == 1
    finally:
        await eng.stop()


async def test_task_timeout_fails_the_task() -> None:
    eng = make_engine(workers=1, lease_s=0.3, task_timeout_s=0.2)

    async def hang(task: Task) -> dict[str, Any]:
        await asyncio.sleep(30)
        return {}

    eng.handlers["hang"] = hang
    eng.start()
    try:
        t = eng.add("hang", max_attempts=1)
        assert await eng.wait_idle(5)
        assert eng.queue.get(t.id).state is State.FAILED
        assert "timeout" in eng.queue.get(t.id).error
    finally:
        await eng.stop()


async def test_watchdog_recovers_a_lost_lease_and_reports_it() -> None:
    clock = Clock()
    eng = make_engine(workers=0, clock=clock)  # no workers: we play a dead one
    eng.handlers["k"] = lambda t: asyncio.sleep(0)
    t = eng.add("k")
    eng.queue.claim("ghost", 60)
    clock.t += 61
    await eng._watchdog()
    assert eng.queue.get(t.id).state is State.PENDING
    assert eng.incidents.incidents["lease:expired"].open
    assert eng.metrics()["totals"]["lost_leases"] == 1
    await eng._watchdog()  # nothing new: the incident closes
    assert not eng.incidents.incidents["lease:expired"].open


async def test_watchdog_restarts_a_dead_worker_critically() -> None:
    eng = make_engine(workers=1)
    eng.handlers["k"] = lambda t: asyncio.sleep(0)
    eng.start()
    try:
        eng._worker_tasks["w0"].cancel()
        await asyncio.gather(eng._worker_tasks["w0"], return_exceptions=True)
        eng._stopping = False
        await eng._watchdog()
        assert eng.incidents.incidents["worker:w0"].severity == "critical"
        assert eng.incidents.incidents["worker:w0"].open
        assert not eng._worker_tasks["w0"].done()  # a new one is running
        await asyncio.sleep(0)
        await eng._watchdog()
        assert not eng.incidents.incidents["worker:w0"].open
    finally:
        await eng.stop()


async def test_probes_open_and_close_incidents_and_stuck_queue_is_noticed() -> None:
    clock = Clock()
    eng = make_engine(workers=0, clock=clock, stuck_s=100)
    problem = {"msg": "no reading"}
    eng.probes["environment"] = lambda: problem["msg"]
    eng.handlers["k"] = lambda t: asyncio.sleep(0)
    await eng._watchdog()
    assert eng.incidents.incidents["probe:environment"].open
    problem["msg"] = None
    await eng._watchdog()
    assert not eng.incidents.incidents["probe:environment"].open
    eng.add("k")
    clock.t += 200
    await eng._watchdog()
    assert eng.incidents.incidents["queue:stuck"].open
    assert eng.health()["status"] in {"degraded", "failing"}


async def test_scheduler_creates_one_task_per_period_and_not_a_pile() -> None:
    clock = Clock()
    eng = make_engine(workers=0, clock=clock)
    eng.handlers["k"] = lambda t: asyncio.sleep(0)
    eng.schedule("tick", 60, "k", {"x": 1})
    with pytest.raises(ValueError, match="at least 10"):
        eng.schedule("fast", 5, "k")
    with pytest.raises(ValueError, match="no handler"):
        eng.schedule("bad", 60, "nope")
    eng._run_schedules()
    assert eng.queue.all() == []  # first run is after one period
    clock.t += 61
    eng._run_schedules()
    assert len(eng.queue.all()) == 1
    assert eng.queue.all()[0].source == "schedule:tick"
    clock.t += 61
    eng._run_schedules()
    assert len(eng.queue.all()) == 1  # the earlier one is still open
    assert eng.unschedule("tick")


async def test_unknown_kind_is_refused() -> None:
    eng = make_engine(workers=0)
    with pytest.raises(ValueError, match="no handler"):
        eng.add("nope")


async def test_engine_persists_and_recovers_after_a_restart(hass) -> None:
    audit = AuditLog(None)
    eng = TaskEngine(hass, audit, IncidentManager(audit), workers=0)
    eng.handlers["k"] = lambda t: asyncio.sleep(0)
    t = eng.add("k", {"a": 1})
    eng.queue.claim("w", 60)
    eng.schedule("s", 60, "k")
    await eng._store.async_save(
        eng.queue.dump()
        | {
            "schedules": [
                {
                    "name": "s",
                    "every_s": 60.0,
                    "kind": "k",
                    "payload": {},
                    "last_run": 0.0,
                    "enabled": True,
                }
            ]
        }
    )
    again = TaskEngine(hass, audit, IncidentManager(audit), workers=0)
    await again.async_load()
    assert again.queue.get(t.id).state is State.PENDING
    assert again.queue.get(t.id).payload == {"a": 1}
    assert "s" in again.schedules
    assert again.incidents.incidents["recovery:restart"].open
    assert again.health()["reasons"]


async def test_stop_leaves_no_tasks_behind() -> None:
    eng = make_engine(workers=2)
    eng.handlers["k"] = lambda t: asyncio.sleep(0)
    eng.start()
    await eng.stop()
    assert eng.metrics()["workers"] == {}


async def test_selftest_kills_one_idle_worker_and_sees_it_come_back() -> None:
    eng = make_engine(workers=2)
    eng.handlers["k"] = lambda t: asyncio.sleep(0)
    eng.start()
    try:
        report = await eng.selftest("w1")
        assert report["ok"] is True
        assert report["noticed"]
        assert report["restarted"]
        assert report["incident_closed"]
        assert report["workers_alive"] == 2
        with pytest.raises(ValueError, match="no worker"):
            await eng.selftest("nope")
    finally:
        await eng.stop()


async def test_selftest_refuses_while_a_task_is_running() -> None:
    eng = make_engine(workers=1)
    gate = asyncio.Event()

    async def slow(_t: object) -> None:
        await gate.wait()

    eng.handlers["k"] = slow
    eng.start()
    try:
        eng.add("k", {})
        for _ in range(50):
            await asyncio.sleep(0.01)
            if any(t.state.value == "running" for t in eng.queue.all()):
                break
        report = await eng.selftest("w0")
        assert report == {"ok": False, "worker": "w0", "reason": "a task is running"}
        assert not eng._worker_tasks["w0"].done()  # nothing was cut off
    finally:
        gate.set()
        await eng.stop()
