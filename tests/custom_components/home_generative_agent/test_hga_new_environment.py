# ruff: noqa: TC002, ARG001
"""HGA NEW Environmental Intelligence: house rules and engine on a test HA."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import pytest
from homeassistant.core import HomeAssistant, ServiceCall
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.hga_new.environment import (
    AirPolicy,
    EnvEntities,
    EnvironmentEngine,
    PmHistory,
    band_speed,
    category,
    target_speed,
)
from custom_components.home_generative_agent.hga_new.environment.policy import (
    FAN_MODES,
    climate_plan,
    fan_plan,
    heat_threshold,
    humidifier_plan,
    night_cap,
)
from custom_components.home_generative_agent.hga_new.gateway import (
    AuditLog,
    ToolGateway,
    ToolPolicy,
)

if TYPE_CHECKING:
    from collections.abc import Callable

P = AirPolicy()
GAP = AirPolicy(fan_high_gap=3.0, fan_medium_gap=1.5)

# -- rules taken from the user's automations ------------------------------


@pytest.mark.parametrize(
    ("pm", "pct"),
    [(5, 0), (9.9, 0), (10, 33), (24.9, 33), (25, 50), (49, 50), (50, 75), (167, 75)],
)
def test_purifier_bands_match_the_automation(pm: float, pct: int) -> None:
    assert band_speed(pm, P) == pct


def test_hysteresis_on_the_way_down() -> None:
    assert target_speed(23.5, 50, below_off_for_s=0, policy=P) == 50
    assert target_speed(22.9, 50, below_off_for_s=0, policy=P) == 33
    assert target_speed(25.0, 33, below_off_for_s=0, policy=P) == 50


def test_off_below_ten_like_the_automation() -> None:
    assert target_speed(8, 33, below_off_for_s=0, policy=P) == 0
    assert target_speed(8, 0, below_off_for_s=0, policy=P) == 0


@pytest.mark.parametrize(
    ("h", "on", "want"),
    [
        (None, False, (None, None)),
        (29, False, (True, "Level4")),
        (30, False, (True, "Level3")),
        (35, False, (True, "Level2")),
        (40, True, (True, "Level1")),
        (43, True, (True, None)),  # 42-45: unchanged
        (43, False, (False, None)),
        (45, True, (False, None)),
    ],
)
def test_humidifier_levels_match_the_automation(h, on, want) -> None:
    assert humidifier_plan(h, on, P) == want


@pytest.mark.parametrize(
    ("outdoor", "threshold"),
    [(10, 22.0), (8, 22.5), (3, 22.5), (0, 23.0), (-5, 23.5), (-10, 23.5)],
)
def test_heat_threshold_follows_outdoor(outdoor, threshold) -> None:
    assert heat_threshold(outdoor, P) == threshold


@pytest.mark.parametrize(
    ("indoor", "outdoor", "heating", "away", "want"),
    [
        (None, 5, False, False, None),
        (21, None, False, False, None),  # needs both, like the automation
        (21, 5, False, False, "heat"),
        (22.6, 5, False, False, None),
        (23.9, 5, True, False, None),
        (24, 5, True, False, "off"),
        (21, -6, True, True, "away"),
    ],
)
def test_climate_plan(indoor, outdoor, heating, away, want) -> None:
    assert climate_plan(indoor, outdoor, heating=heating, away=away, policy=P) == want


def test_rules_can_be_changed_and_refuse_unknown_names() -> None:
    p = P.with_values({"humidity_off_at": 47, "bands": [[60, 100], [20, 40]]})
    assert p.humidity_off_at == 47
    assert p.bands == ((60.0, 100), (20.0, 40))
    assert p.to_dict()["heat_setpoint"] == 24
    with pytest.raises(ValueError, match="unknown rule"):
        P.with_values({"nope": 1})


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


# -- engine ----------------------------------------------------------------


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
        real = {33: 33.333}.get(pct, pct)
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

    async def notify(call: ServiceCall) -> None:
        calls.append(call)

    hass.services.async_register("fan", "set_percentage", set_pct)
    hass.services.async_register("fan", "set_preset_mode", set_preset)
    hass.services.async_register("fan", "turn_off", off)
    hass.services.async_register("persistent_notification", "create", notify)
    hass.states.async_set(
        "fan.air_purifier",
        "on",
        {"percentage": 75, "preset_mode": "Manual", "preset_modes": ["Auto", "Manual"]},
    )
    hass.states.async_set("sensor.pm25", "167.0")
    hass.states.async_set("sensor.pm25_out", "93.4")
    hass.states.async_set("sensor.temp", "unavailable")
    hass.states.async_set("input_boolean.owner", "off")
    hass.states.async_set("input_boolean.lease", "off")
    hass.states.async_set("input_boolean.away", "off")
    hass.states.async_set("humidifier.h", "off", {"current_humidity": 35})
    return calls


def wall_at(hour: int) -> Callable[[], float]:
    """Return a wall clock that starts at ``hour``:00 local today and runs."""
    start = dt_util.now().replace(hour=hour, minute=0, second=0, microsecond=0)
    offset = start.timestamp() - time.time()
    return lambda: time.time() + offset


def make(
    hass, clock: Clock | None = None, *, hour: int = 12, **ents: Any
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
        "away": "input_boolean.away",
    }
    base.update(ents)
    return EnvironmentEngine(
        hass,
        EnvEntities(**base),
        gw,
        audit,
        clock=clock or Clock(),
        wall=wall_at(hour),
    ), audit


def services(calls: list[ServiceCall]) -> list[str]:
    return [f"{c.domain}.{c.service}" for c in calls]


async def test_reads_real_shaped_home_advises_and_alerts_once(hass, house) -> None:
    engine, audit = make(hass)
    d = await engine.async_evaluate()
    assert d.pm25 == 167
    assert d.air == "hazardous"
    assert d.humidity == 35  # from the humidifier, no humidity sensor set
    assert d.temperature is None
    assert d.purifier_pct == 75
    assert d.purifier_target == 75
    assert d.control == "recommend"
    assert d.action == "none"
    assert set(d.advice) >= {
        "humidity_low",
        "keep_windows_closed",
        "purifier_at_max_air_still_hazardous",
    }
    assert d.alert == "executed"  # a notification has no state to verify
    assert services(house) == ["persistent_notification.create"]
    d = await engine.async_evaluate()
    assert d.alert is None  # once, until PM2.5 falls below 30
    assert len(house) == 1
    assert any(r["event"] == "environment" for r in audit.records())


async def test_recommends_but_does_not_switch_without_ownership(hass, house) -> None:
    hass.states.async_set("sensor.pm25", "30")
    engine, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.purifier_target == 50
    assert d.action == "purifier_50"
    assert d.result == "recommended"
    assert house == []


async def test_controls_with_ownership_sets_manual_then_speed(hass, house) -> None:
    hass.states.async_set("sensor.pm25", "30")
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set(
        "fan.air_purifier",
        "on",
        {"percentage": 75, "preset_mode": "Auto", "preset_modes": ["Auto", "Manual"]},
    )
    engine, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.control == "control"
    assert d.result == "verified"
    assert services(house) == ["fan.set_preset_mode", "fan.set_percentage"]
    st = hass.states.get("fan.air_purifier")
    assert st.attributes["preset_mode"] == "Manual"
    assert st.attributes["percentage"] == 50
    assert (await engine.async_evaluate()).action == "none"


async def test_manual_lease_holds_the_purifier(hass, house) -> None:
    hass.states.async_set("sensor.pm25", "30")
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set("input_boolean.lease", "on")
    engine, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.control == "held"
    assert d.result == "recommended"
    assert house == []


async def test_away_pauses_purifier(hass, house) -> None:
    hass.states.async_set("sensor.pm25", "30")
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set("input_boolean.away", "on")
    engine, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.control == "away"
    assert d.action == "none"
    assert "fan.set_percentage" not in services(house)


async def test_off_purifier_is_probed_every_half_hour(hass, house) -> None:
    clock = Clock()
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set("sensor.pm25", "8")
    hass.states.async_set(
        "fan.air_purifier",
        "on",
        {"percentage": 33.333, "preset_mode": "Manual", "preset_modes": ["Manual"]},
    )
    engine, _ = make(hass, clock)
    d = await engine.async_evaluate()
    assert d.action == "purifier_off"
    assert hass.states.get("fan.air_purifier").state == "off"
    # Off: its own sensor is stale, so a high old value decides nothing...
    hass.states.async_set("sensor.pm25", "60")
    clock.t += 60
    assert (await engine.async_evaluate()).action == "none"
    # ...until the probe, 30 minutes after it last ran.
    clock.t += 1800
    d = await engine.async_evaluate()
    assert d.action == "purifier_probe"
    assert d.result == "verified"
    assert hass.states.get("fan.air_purifier").attributes["percentage"] == 33.333
    # Running again: the fresh reading decides (after the 2-minute gap).
    clock.t += 130
    d = await engine.async_evaluate()
    assert d.action == "purifier_75"
    assert d.result == "verified"


async def test_releasing_the_holds_probes_an_off_purifier_at_once(hass, house) -> None:
    clock = Clock()
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set("sensor.pm25", "8")
    hass.states.async_set(
        "fan.air_purifier",
        "on",
        {"percentage": 33.333, "preset_mode": "Manual", "preset_modes": ["Manual"]},
    )
    engine, _ = make(hass, clock)
    assert (await engine.async_evaluate()).action == "purifier_off"
    hass.states.async_set("sensor.pm25", "60")
    clock.t += 60
    assert (await engine.async_evaluate()).action == "none"  # stale, not due
    engine.release_holds()  # coming back from away: look now, not in 30 minutes
    clock.t += 5
    d = await engine.async_evaluate()
    assert d.action == "purifier_probe"
    assert hass.states.get("fan.air_purifier").state == "on"


async def test_probe_waits_for_a_fresh_reading_before_turning_off(hass, house) -> None:
    clock = Clock()
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set("sensor.pm25", "5")
    hass.states.async_set("fan.air_purifier", "off", {"preset_modes": ["Manual"]})
    engine, _ = make(hass, clock)
    assert (await engine.async_evaluate()).action == "purifier_probe"
    clock.t += 30
    assert (await engine.async_evaluate()).action == "none"  # still probing
    clock.t += 200
    assert (await engine.async_evaluate()).action == "purifier_off"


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


# -- humidifier and climate -------------------------------------------------


@pytest.fixture
def devices(hass: HomeAssistant, house) -> list[ServiceCall]:
    async def hum(call: ServiceCall) -> None:
        house.append(call)
        for eid in call.data["entity_id"]:
            st = hass.states.get(eid)
            new = "on" if call.service == "turn_on" else "off"
            hass.states.async_set(eid, new, dict(st.attributes))

    async def select(call: ServiceCall) -> None:
        house.append(call)
        for eid in call.data["entity_id"]:
            st = hass.states.get(eid)
            hass.states.async_set(eid, call.data["option"], dict(st.attributes))

    async def clim(call: ServiceCall) -> None:
        house.append(call)
        for eid in call.data["entity_id"]:
            st = hass.states.get(eid)
            attrs = dict(st.attributes)
            new = st.state
            if call.service == "set_hvac_mode":
                new = call.data["hvac_mode"]
            elif call.service == "set_fan_mode":
                attrs["fan_mode"] = call.data["fan_mode"]
            else:
                attrs["temperature"] = call.data["temperature"]
            hass.states.async_set(eid, new, attrs)

    for svc in ("turn_on", "turn_off"):
        hass.services.async_register("humidifier", svc, hum)
    hass.services.async_register("select", "select_option", select)
    for svc in ("set_hvac_mode", "set_temperature", "set_fan_mode"):
        hass.services.async_register("climate", svc, clim)
    hass.states.async_set(
        "humidifier.h", "off", {"current_humidity": 35, "humidity": 50}
    )
    hass.states.async_set(
        "select.level", "Level1", {"options": ["Level1", "Level2", "Level3", "Level4"]}
    )
    hass.states.async_set(
        "climate.ac", "off", {"current_temperature": None, "temperature": 24}
    )
    hass.states.async_set("sensor.out_temp", "5")
    hass.states.async_set("input_boolean.h_owner", "on")
    hass.states.async_set("input_boolean.c_owner", "on")
    return house


def make_devices(
    hass: HomeAssistant, clock: Clock | None = None, **ents: Any
) -> tuple[EnvironmentEngine, AuditLog]:
    base = {
        "humidifier_owner": "input_boolean.h_owner",
        "humidifier_level": "select.level",
        "climate": "climate.ac",
        "climate_owner": "input_boolean.c_owner",
        "outdoor_temperature": "sensor.out_temp",
    }
    base.update(ents)
    return make(hass, clock, **base)


async def test_brain_runs_humidifier_at_the_automation_level(hass, devices) -> None:
    hass.states.async_set("sensor.pm25", "30")  # dust would keep it off
    engine, _ = make_devices(hass)
    d = await engine.async_evaluate()
    assert d.humidifier.control == "control"
    assert d.humidifier.action == "humidifier_on_Level2"  # 34-38 -> Level2
    assert d.humidifier.result == "verified"
    assert hass.states.get("humidifier.h").state == "on"
    assert hass.states.get("select.level").state == "Level2"
    # No indoor temperature anywhere: the AC is never touched.
    assert d.climate.control == "no_data"
    assert hass.states.get("climate.ac").state == "off"


async def test_humidifier_off_at_45(hass, devices) -> None:
    hass.states.async_set("humidifier.h", "on", {"current_humidity": 45})
    engine, _ = make_devices(hass)
    d = await engine.async_evaluate()
    assert d.humidifier.action == "humidifier_off"
    assert hass.states.get("humidifier.h").state == "off"


async def test_humidifier_only_recommended_without_ownership(hass, devices) -> None:
    hass.states.async_set("sensor.pm25", "30")  # dust would keep it off
    hass.states.async_set("input_boolean.h_owner", "off")
    engine, _ = make_devices(hass)
    d = await engine.async_evaluate()
    assert d.humidifier.control == "recommend"
    assert d.humidifier.result == "recommended"
    assert hass.states.get("humidifier.h").state == "off"


async def test_away_pauses_humidifier_and_holds_20_degrees(hass, devices) -> None:
    hass.states.async_set("input_boolean.away", "on")
    hass.states.async_set("sensor.temp", "21")
    engine, _ = make_devices(hass)
    d = await engine.async_evaluate()
    assert d.humidifier.control == "away"
    assert hass.states.get("humidifier.h").state == "off"
    assert d.climate.action == "climate_away"
    assert hass.states.get("climate.ac").attributes["temperature"] == 20


async def test_after_away_the_setpoint_goes_back_to_24(hass, devices) -> None:
    clock = Clock()
    hass.states.async_set("input_boolean.away", "on")
    hass.states.async_set("sensor.temp", "22.2")
    engine, _ = make_devices(hass, clock, humidifier=None)
    await engine.async_evaluate()
    assert hass.states.get("climate.ac").attributes["temperature"] == 20
    # coming back: the unit is still "heat", only the setpoint is the away one
    hass.states.async_set(
        "climate.ac", "heat", hass.states.get("climate.ac").attributes
    )
    hass.states.async_set("input_boolean.away", "off")
    engine.release_holds()
    clock.t += 200
    d = await engine.async_evaluate()
    assert d.climate.action == "climate_heat"
    assert hass.states.get("climate.ac").attributes["temperature"] == 24
    assert engine._away_seen is False  # once is enough


async def test_brain_heats_by_outdoor_threshold_and_stops_at_24(hass, devices) -> None:
    clock = Clock()
    hass.states.async_set("sensor.temp", "22.4")  # outdoor 5 -> threshold 22.5
    engine, _ = make_devices(hass, clock, humidifier=None)
    d = await engine.async_evaluate()
    assert d.climate.action == "climate_heat"
    assert d.climate.result == "verified"
    st = hass.states.get("climate.ac")
    assert st.state == "heat"
    assert st.attributes["temperature"] == 24
    hass.states.async_set("sensor.temp", "24.0")
    clock.t += 200
    d = await engine.async_evaluate()
    assert d.climate.action == "climate_off"
    assert hass.states.get("climate.ac").state == "off"


async def test_climate_needs_outdoor_temperature(hass, devices) -> None:
    hass.states.async_set("sensor.temp", "20")
    hass.states.async_set("sensor.out_temp", "unavailable")
    engine, _ = make_devices(hass, humidifier=None)
    d = await engine.async_evaluate()
    assert d.climate.control == "no_data"
    assert hass.states.get("climate.ac").state == "off"


async def test_climate_lease_holds(hass, devices) -> None:
    hass.states.async_set("sensor.temp", "20.0")
    hass.states.async_set("input_boolean.c_lease", "on")
    engine, _ = make_devices(
        hass, climate_lease="input_boolean.c_lease", humidifier=None
    )
    d = await engine.async_evaluate()
    assert d.climate.control == "held"
    assert hass.states.get("climate.ac").state == "off"


async def test_stepped_purifier_runs_at_its_real_levels(hass, house) -> None:
    # The Xiaomi MB5 has three levels: 75 % runs as 100 %, 50 % as 67 %.
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set(
        "fan.air_purifier",
        "on",
        {
            "percentage": 100,
            "percentage_step": 33.333333333333336,
            "preset_mode": "Manual",
            "preset_modes": ["Manual"],
        },
    )
    hass.states.async_set("sensor.pm25", "30")  # 50 % band
    engine, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.purifier_pct == 75  # 100 % is the 75 % band on this device
    assert d.action == "purifier_50"
    assert d.result == "verified"
    assert house[-1].data["percentage"] == 66  # 67 would run step three
    hass.states.async_set("sensor.pm25", "200")
    engine2, _ = make(hass)
    d = await engine2.async_evaluate()
    assert d.action == "purifier_75"
    sent = [c for c in house if c.service == "set_percentage"]
    assert sent[-1].data["percentage"] == 100


async def test_configured_room_sensor_is_the_only_source(hass, devices) -> None:
    # The IR T&H sensor is configured but down: the humidifier's own reading
    # and the AC's own temperature are not used instead.
    hass.states.async_set("sensor.hum", "unavailable")
    hass.states.async_set("sensor.temp", "unavailable")
    hass.states.async_set(
        "climate.ac", "off", {"current_temperature": 18, "temperature": 24}
    )
    engine, _ = make_devices(hass, humidity="sensor.hum")
    d = await engine.async_evaluate()
    assert d.humidity is None
    assert d.humidifier.control == "no_data"
    assert d.climate.control == "no_data"
    assert hass.states.get("humidifier.h").state == "off"
    assert hass.states.get("climate.ac").state == "off"


async def test_ir_remote_ac_is_checked_by_the_room_sensor(hass, devices) -> None:
    # climate.daljinac_lg is an IR remote: assumed state, no feedback.
    clock = Clock()
    hass.states.async_set(
        "climate.ac",
        "off",
        {"current_temperature": None, "temperature": 24, "assumed_state": True},
    )
    hass.states.async_set("sensor.temp", "21.0")
    engine, _ = make_devices(hass, clock, humidifier=None)
    d = await engine.async_evaluate()
    assert d.climate.action == "climate_heat"
    assert d.climate.result == "executed"  # sent, never "verified"
    sent = len(
        [c for c in devices if c.domain == "climate" and c.service != "set_fan_mode"]
    )
    # 45 minutes and the room has not warmed: send once more.
    clock.t += 2700
    d = await engine.async_evaluate()
    assert "climate_no_effect_resending" in d.advice
    assert d.climate.action == "climate_heat"
    assert (
        len(
            [
                c
                for c in devices
                if c.domain == "climate" and c.service != "set_fan_mode"
            ]
        )
        == sent + 2
    )
    # Still nothing: advise only, no endless resending.
    clock.t += 2700
    d = await engine.async_evaluate()
    assert "climate_no_effect" in d.advice
    assert d.climate.action == "none"
    assert (
        len(
            [
                c
                for c in devices
                if c.domain == "climate" and c.service != "set_fan_mode"
            ]
        )
        == sent + 2
    )


async def test_ir_remote_heating_that_works_is_left_alone(hass, devices) -> None:
    clock = Clock()
    hass.states.async_set(
        "climate.ac", "off", {"temperature": 24, "assumed_state": True}
    )
    hass.states.async_set("sensor.temp", "21.0")
    engine, _ = make_devices(hass, clock, humidifier=None)
    await engine.async_evaluate()
    hass.states.async_set("sensor.temp", "21.6")
    clock.t += 2700
    d = await engine.async_evaluate()
    assert d.climate.action == "none"
    assert not any(a.startswith("climate_no_effect") for a in d.advice)


async def test_outcomes_are_remembered_and_repeated_failures_flagged(
    hass, house
) -> None:
    from custom_components.home_generative_agent.hga_new.memory import (  # noqa: PLC0415
        MemoryStore,
    )

    memory = MemoryStore(None)
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set("sensor.pm25", "30")
    hass.states.async_set(
        "fan.air_purifier",
        "on",
        {"percentage": 100, "preset_mode": "Manual", "preset_modes": ["Manual"]},
    )
    engine, _ = make(hass)
    engine.memory = memory
    d = await engine.async_evaluate()
    assert d.result == "verified"
    eps = memory.recall("purifier_50", kind="episodic")
    assert eps
    assert eps[0].data["result"] == "verified"
    assert eps[0].source == "environment engine"
    # Three earlier failures of the same action: the brain says so.
    for _ in range(3):
        memory.remember(
            "episodic",
            "purifier_75: verification_failed",
            source="environment engine",
            tags=["environment", "action:purifier_75"],
            data={"result": "verification_failed", "ok": False},
        )
    hass.states.async_set("sensor.pm25", "200")
    engine._last_device_action.clear()
    engine._last_action_at = None
    d = await engine.async_evaluate()
    assert "purifier_75_failed_before" in d.advice


async def test_engine_keeps_its_own_hold_on_a_device_the_user_touched(
    hass, house
) -> None:
    """No lease automation is needed: a hand change holds the purifier 30 min."""
    hass.states.async_set("sensor.pm25", "30")
    hass.states.async_set("input_boolean.owner", "on")
    engine, _ = make(hass)
    engine.async_start()
    await hass.async_block_till_done()
    hass.states.async_set(
        "fan.air_purifier",
        "on",
        {"percentage": 20, "preset_mode": "Manual", "preset_modes": ["Auto", "Manual"]},
    )  # the user turns it down by hand
    await hass.async_block_till_done()
    d = await engine.async_evaluate()
    assert d.control == "held"
    assert d.result == "recommended"
    assert [s for s in services(house) if s != "persistent_notification.create"] == []
    engine._manual_at["fan.air_purifier"] -= 1900  # half an hour has passed
    assert (await engine.async_evaluate()).control == "control"
    engine.async_stop()


async def test_our_own_command_and_a_device_coming_back_are_not_the_user(
    hass, house
) -> None:
    hass.states.async_set("sensor.pm25", "30")
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set(
        "fan.air_purifier",
        "on",
        {"percentage": 75, "preset_mode": "Auto", "preset_modes": ["Auto", "Manual"]},
    )
    engine, _ = make(hass)
    engine.async_start()
    await hass.async_block_till_done()
    await engine.async_evaluate()  # the engine itself changes the purifier
    await hass.async_block_till_done()
    assert engine._manual_at == {}
    hass.states.async_set("fan.air_purifier", "unavailable")
    hass.states.async_set("fan.air_purifier", "on", {"percentage": 40})
    await hass.async_block_till_done()
    assert engine._manual_at == {}  # back from unavailable is not a hand
    engine.async_stop()


# -- fan speed while heating (from the user's "LG fan speed" script) ---------


@pytest.mark.parametrize(
    ("indoor", "current", "away", "want"),
    [
        (20.0, "auto", False, "high"),  # 4 below the setpoint
        (22.0, "auto", False, "medium"),  # 2 below
        (23.5, "medium", False, "auto"),  # close
        (23.5, "auto", False, None),  # already auto
        (20.0, "high", False, None),  # already high
        (21.1, "high", False, None),  # 2.9 below: margin keeps high
        (20.0, "high", True, "auto"),  # nobody home: quiet
        (None, "auto", False, None),  # no reading
    ],
)
def test_fan_plan(indoor, current, away, want) -> None:
    assert fan_plan(indoor, 24.0, current, away=away, policy=GAP) == want


def test_fan_plan_only_picks_the_allowed_speeds() -> None:
    for t in (10.0, 18.0, 21.0, 22.8, 24.0, 26.0):
        for cur in ("auto", "low", "medium", "high", None):
            got = fan_plan(t, 24.0, cur, away=False, policy=GAP)
            assert got is None or got in FAN_MODES


def test_default_policy_keeps_the_fan_on_auto_while_heating() -> None:
    # the user's regulation: heating runs on AUTO, high is only for BOOST
    assert fan_plan(15.0, 24.0, "auto", away=False, policy=P) is None
    assert fan_plan(15.0, 24.0, "high", away=False, policy=P) == "auto"


async def test_brain_sets_the_fan_speed_while_heating(hass, devices) -> None:
    clock = Clock()
    hass.states.async_set("climate.ac", "heat", {"temperature": 24, "fan_mode": "auto"})
    hass.states.async_set("sensor.temp", "20.0")
    engine, _ = make_devices(hass, clock, humidifier=None)
    engine.policy = GAP
    d = await engine.async_evaluate()
    assert d.climate.fan == "verified"
    assert hass.states.get("climate.ac").attributes["fan_mode"] == "high"
    fan_calls = [c for c in devices if c.service == "set_fan_mode"]
    assert len(fan_calls) == 1
    # warms up: a new speed is not sent before ten minutes have passed
    hass.states.async_set("sensor.temp", "23.5")
    clock.t += 200
    d = await engine.async_evaluate()
    assert d.climate.fan == "waiting"
    clock.t += 500
    d = await engine.async_evaluate()
    assert d.climate.fan == "verified"
    assert hass.states.get("climate.ac").attributes["fan_mode"] == "auto"


async def test_fan_is_left_alone_when_not_owned_or_not_heating(hass, devices) -> None:
    clock = Clock()
    hass.states.async_set("climate.ac", "off", {"temperature": 24, "fan_mode": "auto"})
    hass.states.async_set("sensor.temp", "20.0")
    engine, _ = make_devices(hass, clock, humidifier=None)
    await engine.async_evaluate()
    assert [c for c in devices if c.service == "set_fan_mode"] == []
    hass.states.async_set("climate.ac", "heat", {"temperature": 24, "fan_mode": "auto"})
    hass.states.async_set("input_boolean.c_owner", "off")
    engine.policy = GAP
    clock.t += 700
    d = await engine.async_evaluate()
    assert "climate_fan_high" in d.advice  # advice only
    assert [c for c in devices if c.service == "set_fan_mode"] == []


@pytest.mark.parametrize(
    ("hour", "want"), [(21, 75), (22, 50), (2, 50), (6, 50), (7, 75)]
)
def test_night_cap_hours(hour: int, want: int) -> None:
    assert night_cap(75, hour, P) == want
    assert night_cap(33, hour, P) == 33  # quieter than the cap stays


async def test_at_night_dirty_air_runs_the_middle_level(hass, house) -> None:
    hass.states.async_set("input_boolean.owner", "on")
    engine, _ = make(hass, hour=23)
    d = await engine.async_evaluate()
    assert d.pm25 == 167  # hazardous, and still not above the night cap
    assert d.purifier_target == 50
    speeds = [c.data["percentage"] for c in house if c.service == "set_percentage"]
    assert speeds == [50]


async def test_24_rule_resends_off_to_a_blind_unit(hass, devices) -> None:
    """An IR unit shown as off but warm at 24 °C gets "off" again, every 15 min."""
    clock = Clock()
    hass.states.async_set("sensor.temp", "22.4")
    engine, _ = make_devices(hass, clock, humidifier=None)
    await engine.async_evaluate()
    attrs = {**hass.states.get("climate.ac").attributes, "assumed_state": True}
    hass.states.async_set("climate.ac", "off", attrs)
    hass.states.async_set("sensor.temp", "24.6")
    clock.t += 200
    d = await engine.async_evaluate()
    assert d.climate.action == "climate_off"
    first = engine._comfort_off_at
    clock.t += 200  # too soon for another one
    d = await engine.async_evaluate()
    assert engine._comfort_off_at == first
    clock.t += 800
    d = await engine.async_evaluate()
    assert d.climate.action == "climate_off"
    assert engine._comfort_off_at != first
