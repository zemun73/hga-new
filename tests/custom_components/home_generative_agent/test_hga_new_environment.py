# ruff: noqa: S101, TC002, ARG001
"""HGA NEW Environmental Intelligence: policy and engine on a test HA."""

from __future__ import annotations

from typing import Any

import pytest
from homeassistant.core import HomeAssistant, ServiceCall

from custom_components.home_generative_agent.hga_new.environment import (
    AirPolicy,
    EnvEntities,
    EnvironmentEngine,
    PmHistory,
    band_speed,
    category,
    target_speed,
)
from custom_components.home_generative_agent.hga_new.gateway import (
    AuditLog,
    ToolGateway,
    ToolPolicy,
)

P = AirPolicy()


@pytest.mark.parametrize(
    ("pm", "pct"),
    [(5, 0), (10, 33), (24.9, 33), (25, 66), (49, 66), (50, 100), (167, 100)],
)
def test_band_speed(pm: float, pct: int) -> None:
    assert band_speed(pm, P) == pct


def test_hysteresis_on_the_way_down() -> None:
    # At 66 %, 23.5 is within 3 of the 25 edge: stay.
    assert target_speed(23.5, 66, below_off_for_s=0, policy=P) == 66
    # 21.9 is clearly below: step down.
    assert target_speed(21.9, 66, below_off_for_s=0, policy=P) == 33
    # Going up needs no margin.
    assert target_speed(25.0, 33, below_off_for_s=0, policy=P) == 66


def test_off_only_after_ten_minutes_below_ten() -> None:
    assert target_speed(8, 33, below_off_for_s=300, policy=P) == 33
    assert target_speed(8, 33, below_off_for_s=600, policy=P) == 0
    # Never switched on just for a low reading.
    assert target_speed(8, 0, below_off_for_s=0, policy=P) == 0


def test_history_below_and_rise() -> None:
    h = PmHistory()
    h.add(0, 8, P)
    h.add(300, 9, P)
    assert h.below_for(300) == 300
    h.add(360, 12, P)
    assert h.below_for(360) == 0
    h.add(400, 45, P)
    assert h.rise(400) == pytest.approx(45 - 8)


@pytest.mark.parametrize(
    ("pm", "cat"),
    [(5, "good"), (15, "fair"), (30, "poor"), (80, "very_poor"), (167, "hazardous")],
)
def test_category(pm: float, cat: str) -> None:
    assert category(pm) == cat


class Clock:
    """Monotonic stand-in the tests move by hand."""

    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def house(hass: HomeAssistant) -> list[ServiceCall]:
    calls: list[ServiceCall] = []

    async def set_pct(call: ServiceCall) -> None:
        calls.append(call)
        pct = call.data["percentage"]
        real = {33: 33.333, 66: 66.667, 100: 100}[pct]
        for eid in call.data["entity_id"]:
            attrs = dict(hass.states.get(eid).attributes)
            attrs["percentage"] = real
            hass.states.async_set(eid, "on", attrs)

    async def set_preset(call: ServiceCall) -> None:
        calls.append(call)
        for eid in call.data["entity_id"]:
            st = hass.states.get(eid)
            attrs = dict(st.attributes)
            attrs["preset_mode"] = call.data["preset_mode"]
            hass.states.async_set(eid, st.state, attrs)

    async def off(call: ServiceCall) -> None:
        calls.append(call)
        for eid in call.data["entity_id"]:
            hass.states.async_set(eid, "off", dict(hass.states.get(eid).attributes))

    hass.services.async_register("fan", "set_percentage", set_pct)
    hass.services.async_register("fan", "set_preset_mode", set_preset)
    hass.services.async_register("fan", "turn_off", off)
    hass.states.async_set(
        "fan.air_purifier",
        "on",
        {"percentage": 100, "preset_mode": "Auto", "preset_modes": ["Auto", "Manual"]},
    )
    hass.states.async_set("sensor.pm25", "167.0")
    hass.states.async_set("sensor.pm25_out", "93.4")
    hass.states.async_set("sensor.temp", "unavailable")
    hass.states.async_set("input_boolean.owner", "off")
    hass.states.async_set("input_boolean.lease", "off")
    hass.states.async_set("humidifier.h", "off", {"current_humidity": 35})
    return calls


def make(
    hass, clock: Clock | None = None, **ents: Any
) -> tuple[EnvironmentEngine, AuditLog]:
    audit = AuditLog(None)
    gw = ToolGateway(
        hass, ToolPolicy(protected=()), audit, execute=True, verify_timeout_s=0.5
    )
    base = {
        "pm25": "sensor.pm25",
        "outdoor_pm25": "sensor.pm25_out",
        "temperature": "sensor.temp",
        "purifier": "fan.air_purifier",
        "purifier_owner": "input_boolean.owner",
        "purifier_lease": "input_boolean.lease",
        "humidifier": "humidifier.h",
    }
    base.update(ents)
    return EnvironmentEngine(
        hass, EnvEntities(**base), gw, audit, clock=clock or Clock()
    ), audit


async def test_reads_real_shaped_home_and_advises(hass, house) -> None:
    engine, audit = make(hass)
    d = await engine.async_evaluate()
    assert d.pm25 == 167
    assert d.air == "hazardous"
    assert d.humidity == 35  # from the humidifier, no humidity sensor set
    assert d.temperature is None  # unavailable is not a value
    assert d.purifier_pct == 100
    assert d.purifier_target == 100
    assert d.control == "recommend"  # ownership flag is off
    assert d.action == "none"
    assert set(d.advice) >= {
        "humidity_low",
        "keep_windows_closed",
        "purifier_at_max_air_still_hazardous",
    }
    assert house == []
    assert audit.records()[-1]["event"] == "environment"


async def test_recommends_but_does_not_switch_without_ownership(hass, house) -> None:
    hass.states.async_set("sensor.pm25", "30")
    engine, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.purifier_target == 66
    assert d.action == "purifier_66"
    assert d.result == "recommended"
    assert house == []


async def test_controls_with_ownership_sets_manual_then_speed(hass, house) -> None:
    hass.states.async_set("sensor.pm25", "30")
    hass.states.async_set("input_boolean.owner", "on")
    engine, audit = make(hass)
    d = await engine.async_evaluate()
    assert d.control == "control"
    assert d.result == "verified"
    assert [c.service for c in house] == ["set_preset_mode", "set_percentage"]
    st = hass.states.get("fan.air_purifier")
    assert st.attributes["preset_mode"] == "Manual"
    assert st.attributes["percentage"] == pytest.approx(66.667)
    # Next evaluation sees 66.667 as the 66 band: nothing to do.
    d2 = await engine.async_evaluate()
    assert d2.purifier_pct == 66
    assert d2.action == "none"
    assert any(
        r["event"] == "verified" and r["agent"] == "environment"
        for r in audit.records()
    )


async def test_manual_lease_holds_the_purifier(hass, house) -> None:
    hass.states.async_set("sensor.pm25", "30")
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set("input_boolean.lease", "on")
    engine, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.control == "held"
    assert d.result == "recommended"
    assert house == []


async def test_turns_off_after_ten_clean_minutes_and_waits_between_actions(
    hass, house
) -> None:
    clock = Clock()
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set("sensor.pm25", "8")
    hass.states.async_set(
        "fan.air_purifier",
        "on",
        {"percentage": 33.333, "preset_mode": "Manual", "preset_modes": ["Manual"]},
    )
    engine, _ = make(hass, clock)
    assert (await engine.async_evaluate()).action == "none"
    clock.t += 601
    d = await engine.async_evaluate()
    assert d.action == "purifier_off"
    assert d.result == "verified"
    assert hass.states.get("fan.air_purifier").state == "off"
    # PM jumps; the 2-minute gap stops chasing a noisy sensor.
    hass.states.async_set("sensor.pm25", "60")
    clock.t += 30
    d = await engine.async_evaluate()
    assert d.action == "purifier_100"
    assert d.result == "waiting"
    clock.t += 120
    d = await engine.async_evaluate()
    assert d.result == "verified"


async def test_unknown_reading_never_changes_anything(hass, house) -> None:
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set("sensor.pm25", "unavailable")
    engine, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.control == "no_data"
    assert d.action == "none"
    assert house == []


async def test_kill_switch_blocks_environment_actions(hass, house) -> None:
    hass.states.async_set("sensor.pm25", "30")
    hass.states.async_set("input_boolean.owner", "on")
    engine, _ = make(hass)
    engine._gw.set_kill_switch(True)
    d = await engine.async_evaluate()
    assert d.result == "denied"
    assert house == []


async def test_rising_fast_is_flagged(hass, house) -> None:
    clock = Clock()
    hass.states.async_set("sensor.pm25", "20")
    engine, _ = make(hass, clock)
    await engine.async_evaluate()
    clock.t += 300
    hass.states.async_set("sensor.pm25", "55")
    d = await engine.async_evaluate()
    assert "pm25_rising_fast" in d.advice


async def test_timer_and_state_listener_start_and_stop(hass, house) -> None:
    engine, _ = make(hass)
    engine.async_start()
    hass.states.async_set("sensor.pm25", "31")
    await hass.async_block_till_done()
    assert engine.last is not None
    assert engine.last.pm25 == 31
    engine.async_stop()


# --------------------------------------------------------------------------
# Humidifier and climate (central brain controls them under ownership flags)
# --------------------------------------------------------------------------

from custom_components.home_generative_agent.hga_new.environment.policy import (  # noqa: E402
    climate_target,
    humidifier_should_run,
)


@pytest.mark.parametrize(
    ("h", "on", "want"),
    [
        (None, False, None),
        (35, False, True),
        (42, False, False),
        (42, True, True),
        (47, True, False),
    ],
)
def test_humidifier_policy(h, on, want) -> None:
    assert humidifier_should_run(h, on, P) is want


@pytest.mark.parametrize(
    ("t", "mode", "want"),
    [
        (None, "heat", None),
        (21.0, "off", "heat"),
        (21.0, "heat", None),
        (22.5, "heat", None),
        (23.6, "heat", "off"),
        (27.0, "off", "cool"),
        (22.9, "cool", "off"),
        (22.5, "off", None),
    ],
)
def test_climate_policy(t, mode, want) -> None:
    assert climate_target(t, mode, P) == want


@pytest.fixture
def devices(hass: HomeAssistant, house) -> list[ServiceCall]:
    async def hum(call: ServiceCall) -> None:
        house.append(call)
        for eid in call.data["entity_id"]:
            st = hass.states.get(eid)
            attrs = dict(st.attributes)
            new = st.state
            if call.service == "turn_on":
                new = "on"
            elif call.service == "turn_off":
                new = "off"
            elif call.service == "set_humidity":
                attrs["humidity"] = call.data["humidity"]
            hass.states.async_set(eid, new, attrs)

    async def clim(call: ServiceCall) -> None:
        house.append(call)
        for eid in call.data["entity_id"]:
            st = hass.states.get(eid)
            attrs = dict(st.attributes)
            new = st.state
            if call.service == "set_hvac_mode":
                new = call.data["hvac_mode"]
            else:
                attrs["temperature"] = call.data["temperature"]
            hass.states.async_set(eid, new, attrs)

    for svc in ("turn_on", "turn_off", "set_humidity"):
        hass.services.async_register("humidifier", svc, hum)
    for svc in ("set_hvac_mode", "set_temperature"):
        hass.services.async_register("climate", svc, clim)
    hass.states.async_set(
        "humidifier.h",
        "off",
        {
            "current_humidity": 35,
            "humidity": 50,
            "min_humidity": 40,
            "max_humidity": 70,
        },
    )
    hass.states.async_set(
        "climate.ac", "off", {"current_temperature": None, "temperature": 24}
    )
    hass.states.async_set("input_boolean.h_owner", "on")
    hass.states.async_set("input_boolean.c_owner", "on")
    return house


async def test_brain_turns_humidifier_on_with_target(hass, devices) -> None:
    engine, _ = make(
        hass,
        humidifier_owner="input_boolean.h_owner",
        climate="climate.ac",
        climate_owner="input_boolean.c_owner",
    )
    d = await engine.async_evaluate()
    assert d.humidifier.control == "control"
    assert d.humidifier.action == "humidifier_on"
    assert d.humidifier.result == "verified"
    st = hass.states.get("humidifier.h")
    assert st.state == "on"
    assert st.attributes["humidity"] == 45
    # The AC has no temperature anywhere: never touched.
    assert d.climate.control == "no_data"
    assert hass.states.get("climate.ac").state == "off"


async def test_humidifier_only_recommended_without_ownership(hass, devices) -> None:
    hass.states.async_set("input_boolean.h_owner", "off")
    engine, _ = make(hass, humidifier_owner="input_boolean.h_owner")
    d = await engine.async_evaluate()
    assert d.humidifier.control == "recommend"
    assert d.humidifier.result == "recommended"
    assert hass.states.get("humidifier.h").state == "off"


async def test_brain_heats_when_cold_and_stops_when_warm(hass, devices) -> None:
    clock = Clock()
    hass.states.async_set("sensor.temp", "20.5")
    engine, _ = make(
        hass,
        clock,
        climate="climate.ac",
        climate_owner="input_boolean.c_owner",
        humidifier=None,
    )
    d = await engine.async_evaluate()
    assert d.climate.action == "climate_heat"
    assert d.climate.result == "verified"
    st = hass.states.get("climate.ac")
    assert st.state == "heat"
    assert st.attributes["temperature"] == 22
    hass.states.async_set("sensor.temp", "23.8")
    clock.t += 200
    d = await engine.async_evaluate()
    assert d.climate.action == "climate_off"
    assert hass.states.get("climate.ac").state == "off"


async def test_climate_lease_holds(hass, devices) -> None:
    hass.states.async_set("sensor.temp", "20.0")
    hass.states.async_set("input_boolean.c_lease", "on")
    engine, _ = make(
        hass,
        climate="climate.ac",
        climate_owner="input_boolean.c_owner",
        climate_lease="input_boolean.c_lease",
        humidifier=None,
    )
    d = await engine.async_evaluate()
    assert d.climate.control == "held"
    assert hass.states.get("climate.ac").state == "off"
