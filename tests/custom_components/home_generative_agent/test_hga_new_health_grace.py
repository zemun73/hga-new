# ruff: noqa: S101, D101
"""Health Supervisor start-up grace: causes told apart, shadow before enforce."""

from __future__ import annotations

import time
from types import SimpleNamespace

from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import CoreState, HomeAssistant
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant.common import MockConfigEntry

from custom_components.home_generative_agent.hga_new.gateway import AuditLog
from custom_components.home_generative_agent.hga_new.health import (
    Check,
    CheckResult,
    HealthSupervisor,
    Kind,
    Level,
    Phase,
    Readiness,
    classify_sensor,
)
from custom_components.home_generative_agent.hga_new.health.components import (
    _sensors_candidate,
)
from custom_components.home_generative_agent.hga_new.tasks import IncidentManager

PM25 = "sensor.air_pm25"


class Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def ready_for(hass: HomeAssistant, clock: Clock, *, started: bool = True) -> Readiness:
    hass.set_state(CoreState.running if started else CoreState.starting)
    return Readiness(hass, clock=clock)


# -- readiness -------------------------------------------------------------------


async def test_grace_lasts_until_ha_is_up_and_the_sensors_were_seen(hass) -> None:
    clock = Clock()
    ready = ready_for(hass, clock)
    ready.watch([PM25])
    assert ready.phase() is Phase.STARTING  # inside the grace
    clock.t += 200
    assert ready.phase() is Phase.STARTING  # grace over, sensor never seen
    hass.states.async_set(PM25, "12")
    assert ready.phase() is Phase.STEADY
    assert ready.status()["waiting_for"] == []


async def test_a_sensor_that_never_comes_does_not_hold_the_grace_forever(hass) -> None:
    clock = Clock()
    ready = ready_for(hass, clock)
    ready.watch([PM25])
    clock.t += 700
    assert ready.phase() is Phase.STEADY  # the cap


async def test_grace_waits_for_the_started_event(hass) -> None:
    clock = Clock()
    ready = ready_for(hass, clock, started=False)
    assert ready.phase() is Phase.STARTING
    clock.t += 5000
    assert ready.phase() is Phase.STARTING  # HA never said it started
    hass.bus.async_fire("homeassistant_started")
    await hass.async_block_till_done()
    assert ready.ha_started is not None
    clock.t += 200
    assert ready.phase() is Phase.STEADY
    ready.close()


# -- one sensor, told apart --------------------------------------------------------


def steady(hass) -> Readiness:
    clock = Clock()
    ready = ready_for(hass, clock)
    clock.t += 5000
    assert ready.phase() is Phase.STEADY
    return ready


async def test_unavailable_while_starting_is_not_a_finding(hass) -> None:
    clock = Clock()
    ready = ready_for(hass, clock)
    hass.states.async_set(PM25, "unavailable")
    v = classify_sensor(hass, PM25, "pm25", ready)
    assert v.kind is Kind.STARTING
    assert not v.is_finding


async def test_short_gap_is_transient_and_long_gap_is_a_finding(hass) -> None:
    ready = steady(hass)
    hass.states.async_set(PM25, "unavailable")
    soon = classify_sensor(hass, PM25, "pm25", ready)
    assert soon.kind is Kind.TRANSIENT
    assert not soon.is_finding
    later = classify_sensor(hass, PM25, "pm25", ready, now=time.time() + 400)
    assert later.kind is Kind.PERSISTENT
    assert later.is_finding


async def test_an_integration_still_loading_explains_the_gap(hass) -> None:
    ready = steady(hass)
    entry = MockConfigEntry(domain="airthing", state=ConfigEntryState.SETUP_RETRY)
    entry.add_to_hass(hass)
    er.async_get(hass).async_get_or_create(
        "sensor", "airthing", "pm", config_entry=entry, suggested_object_id="air_pm25"
    )
    hass.states.async_set(PM25, "unavailable")
    v = classify_sensor(hass, PM25, "pm25", ready, now=time.time() + 9999)
    assert v.kind is Kind.LOADING
    assert "setup_retry" in v.detail
    assert not v.is_finding


async def test_a_missing_entity_is_a_finding_once_steady(hass) -> None:
    v = classify_sensor(hass, "sensor.nope", "pm25", steady(hass))
    assert v.kind is Kind.PERSISTENT
    assert "does not exist" in v.detail


async def test_a_value_that_cannot_be_true_is_an_anomaly_not_an_outage(hass) -> None:
    ready = steady(hass)
    for role, value in (
        ("pm25", "-5"),
        ("pm25", "99999"),
        ("humidity", "140"),
        ("temperature", "-90"),
        ("temperature", "warm"),
    ):
        hass.states.async_set(PM25, value)
        v = classify_sensor(hass, PM25, role, ready)
        assert v.kind is Kind.IMPLAUSIBLE, (role, value)
    hass.states.async_set(PM25, "337")  # high but possible (hazardous air)
    assert classify_sensor(hass, PM25, "pm25", ready).kind is Kind.OK


async def test_a_sensor_that_stopped_updating_is_stale(hass) -> None:
    ready = steady(hass)
    hass.states.async_set(PM25, "12")
    fresh = classify_sensor(hass, PM25, "pm25", ready)
    assert fresh.kind is Kind.OK
    old = classify_sensor(hass, PM25, "pm25", ready, now=time.time() + 4000)
    assert old.kind is Kind.STALE


async def test_a_value_is_judged_even_while_starting(hass) -> None:
    ready = ready_for(hass, Clock())
    hass.states.async_set(PM25, "-5")
    assert classify_sensor(hass, PM25, "pm25", ready).kind is Kind.IMPLAUSIBLE


# -- the sensors check -------------------------------------------------------------


def fake_runtime() -> SimpleNamespace:
    ent = SimpleNamespace(pm25=PM25, temperature=None, humidity=None, purifier=None)
    return SimpleNamespace(environment=SimpleNamespace(entities=ent))


async def test_candidate_is_quiet_while_starting_and_urgent_for_nonsense(hass) -> None:
    ready = ready_for(hass, Clock())
    hass.states.async_set(PM25, "unavailable")
    assert _sensors_candidate(hass, fake_runtime(), ready).level is Level.OK
    hass.states.async_set(PM25, "-5")
    res = _sensors_candidate(hass, fake_runtime(), ready)
    assert res.level is Level.DEGRADED
    assert res.urgent
    assert "implausible" in res.detail


# -- supervisor: shadow / enforce / off ------------------------------------------------


def make_sup() -> tuple[HealthSupervisor, Clock]:
    clock = Clock()
    audit = AuditLog(None)
    return HealthSupervisor(
        audit, IncidentManager(audit, clock=clock), clock=clock
    ), clock


async def test_shadow_reports_what_would_change_but_changes_nothing() -> None:
    sup, _ = make_sup()
    cand = {"r": CheckResult(Level.OK)}
    sup.register(
        Check(
            "sensors",
            lambda: CheckResult(Level.DEGRADED, "cannot read pm25"),  # the old rule
            candidate=lambda: cand["r"],
        )
    )
    assert sup.grace_mode == "shadow"
    await sup.run_once()
    await sup.run_once()
    assert sup.incidents.incidents["health:sensors"].open  # old behaviour kept
    assert sup.shadow == {"would_suppress": 1, "would_open": 0}  # said once
    events = [h["event"] for h in sup.recent()]
    assert events.count("shadow_would_suppress") == 1
    cand["r"] = CheckResult(Level.DEGRADED, "anomaly")  # both bad now: agree
    await sup.run_once()
    assert sup.shadow["would_suppress"] == 1
    assert sup.report()["grace"]["mode"] == "shadow"


async def test_shadow_notices_what_the_old_rule_misses() -> None:
    sup, _ = make_sup()
    sup.register(
        Check(
            "sensors",
            lambda: None,
            candidate=lambda: CheckResult(
                Level.DEGRADED, "pm25 -5 is nonsense", urgent=True
            ),
        )
    )
    await sup.run_once()
    assert sup.shadow["would_open"] == 1
    assert "health:sensors" not in sup.incidents.incidents  # nothing opened


async def test_enforce_uses_the_new_rule() -> None:
    sup, _ = make_sup()
    sup.grace_mode = "enforce"
    sup.register(
        Check(
            "sensors",
            lambda: CheckResult(Level.DEGRADED, "cannot read pm25"),
            candidate=lambda: CheckResult(Level.OK),
        )
    )
    rep = await sup.run_once()
    assert rep["status"] == "ok"
    assert "health:sensors" not in sup.incidents.incidents


async def test_off_ignores_the_new_rule() -> None:
    sup, _ = make_sup()
    sup.grace_mode = "off"
    sup.register(
        Check(
            "sensors",
            lambda: CheckResult(Level.DEGRADED, "x"),
            candidate=lambda: CheckResult(Level.OK),
        )
    )
    await sup.run_once()
    assert sup.incidents.incidents["health:sensors"].open
    assert sup.shadow == {"would_suppress": 0, "would_open": 0}


async def test_a_finding_must_repeat_before_it_counts_unless_urgent() -> None:
    sup, _ = make_sup()
    sup.grace_mode = "enforce"
    bad = {"r": CheckResult(Level.DEGRADED, "gone")}
    sup.register(
        Check("s", lambda: None, candidate=lambda: bad["r"], candidate_confirm=3)
    )
    await sup.run_once()
    await sup.run_once()
    assert sup.overall() is Level.OK  # two bad passes: still pending
    await sup.run_once()
    assert sup.overall() is Level.DEGRADED
    bad["r"] = CheckResult(Level.OK)
    await sup.run_once()
    assert sup.overall() is Level.OK
    bad["r"] = CheckResult(Level.DEGRADED, "nonsense", urgent=True)
    await sup.run_once()
    assert sup.overall() is Level.DEGRADED  # no waiting for an anomaly


async def test_a_broken_new_rule_is_a_finding_not_a_crash() -> None:
    sup, _ = make_sup()
    sup.grace_mode = "enforce"

    def boom() -> CheckResult:
        msg = "bug"
        raise RuntimeError(msg)

    sup.register(Check("s", lambda: None, candidate=boom))
    rep = await sup.run_once()
    assert "bug" in rep["components"]["s"]["detail"]
