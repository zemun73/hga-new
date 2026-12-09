# ruff: noqa: S101, D101, PLW0108, RUF059
"""HGA NEW self-diagnosis and self-healing: the Health Supervisor."""

from __future__ import annotations

import pytest

from custom_components.home_generative_agent.hga_new.gateway import AuditLog
from custom_components.home_generative_agent.hga_new.health import (
    Check,
    CheckResult,
    HealthSupervisor,
    Level,
)
from custom_components.home_generative_agent.hga_new.tasks import IncidentManager


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def make() -> tuple[HealthSupervisor, Clock, list[str]]:
    clock = Clock()
    seen: list[str] = []

    async def notify(inc) -> None:
        seen.append(f"{inc.key}:{inc.severity}")

    audit = AuditLog(None)
    inc = IncidentManager(audit, notify=notify, clock=clock)
    return HealthSupervisor(audit, inc, clock=clock), clock, seen


async def test_a_healthy_house_is_all_ok() -> None:
    sup, _, _ = make()
    sup.register(Check("a", lambda: None))
    sup.register(Check("b", lambda: CheckResult()))
    rep = await sup.run_once()
    assert rep["status"] == "ok"
    assert rep["score"] == 100
    assert rep["open_incidents"] == 0


async def test_a_problem_opens_one_incident_and_closes_when_it_is_over() -> None:
    sup, _, _ = make()
    state = {"bad": True}
    sup.register(Check("a", lambda: "broken" if state["bad"] else None))
    await sup.run_once()
    await sup.run_once()
    inc = sup.incidents.incidents["health:a"]
    assert inc.open
    assert inc.count == 2  # counted, not repeated
    assert "broken" in inc.detail
    assert sup.overall() is Level.DEGRADED
    state["bad"] = False
    await sup.run_once()
    assert not inc.open
    assert sup.overall() is Level.OK
    assert any(h["event"] == "recovered" for h in sup.recent())


async def test_a_repair_that_works_closes_the_incident() -> None:
    sup, _, _ = make()
    state = {"bad": True}

    async def fix() -> str:
        state["bad"] = False
        return "restarted"

    sup.register(Check("a", lambda: "down" if state["bad"] else None, recover=fix))
    rep = await sup.run_once()
    assert rep["status"] == "ok"
    assert rep["components"]["a"]["repairs"] == 1
    events = [h["event"] for h in sup.recent()]
    assert events == ["repair_ok", "recovered"]
    assert not sup.incidents.incidents.get("health:a", None) or (
        not sup.incidents.incidents["health:a"].open
    )


async def test_failed_repairs_back_off_then_give_up_loudly() -> None:
    sup, clock, seen = make()
    calls = {"n": 0}

    async def fix() -> str:
        calls["n"] += 1
        msg = "still broken"
        raise RuntimeError(msg)

    sup.register(Check("a", lambda: "down", recover=fix, base_backoff_s=60))
    await sup.run_once()
    assert calls["n"] == 1
    await sup.run_once()  # too soon: waits
    assert calls["n"] == 1
    clock.t += 61
    await sup.run_once()
    assert calls["n"] == 2
    clock.t += 61
    await sup.run_once()  # the pause doubled to 120 s
    assert calls["n"] == 2
    clock.t += 120
    await sup.run_once()
    assert calls["n"] == 3
    rep = sup.report()
    assert rep["components"]["a"]["gave_up"]
    assert rep["status"] == "failing"
    assert seen == ["health:a:critical"]  # announced once
    assert "automatic repair failed" in sup.incidents.incidents["health:a"].detail
    clock.t += 10_000
    await sup.run_once()
    assert calls["n"] == 3  # it does not try forever


async def test_a_failing_component_is_critical_at_once() -> None:
    sup, _, seen = make()
    sup.register(Check("a", lambda: CheckResult(Level.FAILING, "dead")))
    await sup.run_once()
    assert sup.incidents.incidents["health:a"].severity == "critical"
    assert seen == ["health:a:critical"]
    assert sup.overall() is Level.FAILING


async def test_a_broken_probe_is_a_finding_not_a_crash() -> None:
    sup, _, _ = make()

    def boom() -> None:
        msg = "probe bug"
        raise RuntimeError(msg)

    sup.register(Check("a", boom))
    rep = await sup.run_once()
    assert rep["components"]["a"]["level"] == "degraded"
    assert "probe bug" in rep["components"]["a"]["detail"]


async def test_silence_is_a_problem_and_a_beat_fixes_it() -> None:
    sup, clock, _ = make()
    sup.register(Check("loop", lambda: None, heartbeat_s=30))
    await sup.run_once()
    assert sup.overall() is Level.OK
    clock.t += 31
    rep = await sup.run_once()
    assert rep["components"]["loop"]["level"] == "degraded"
    assert "no heartbeat" in rep["components"]["loop"]["detail"]
    sup.beat("loop")
    sup.beat("unknown")  # ignored
    assert (await sup.run_once())["status"] == "ok"


async def test_flapping_is_called_out() -> None:
    sup, clock, _ = make()
    state = {"bad": False}
    sup.register(Check("a", lambda: "x" if state["bad"] else None))
    for _ in range(4):
        state["bad"] = True
        await sup.run_once()
        state["bad"] = False
        await sup.run_once()
        clock.t += 5
    state["bad"] = True
    await sup.run_once()
    assert sup.report()["components"]["a"]["flapping"]
    assert "flapping" in sup.incidents.incidents["health:a"].detail


async def test_manual_recover() -> None:
    sup, clock, _ = make()
    state = {"bad": True, "fixable": False}

    async def fix() -> str:
        if state["fixable"]:
            state["bad"] = False
        return "tried"

    sup.register(
        Check("a", lambda: "x" if state["bad"] else None, recover=fix, max_attempts=1)
    )
    sup.register(Check("b", lambda: None))
    await sup.run_once()
    assert sup.checks["a"].given_up
    state["fixable"] = True
    out = await sup.recover("a")
    assert out["repaired"]
    assert not sup.checks["a"].given_up
    assert (await sup.recover("b"))["repaired"] is False
    with pytest.raises(KeyError):
        await sup.recover("nope")


async def test_the_supervisor_is_watched_too() -> None:
    sup, clock, _ = make()
    assert sup.stale(300) is None
    clock.t += 400
    assert "has not run" in sup.stale(300)
    await sup.run_once()
    assert sup.stale(300) is None
