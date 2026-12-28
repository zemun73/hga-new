"""Nano outranks the rules only while switched on and inside its time limit."""

from __future__ import annotations

import math
from typing import Any

import pytest
from homeassistant.core import HomeAssistant  # noqa: TC002

from custom_components.home_generative_agent.hga_new.environment.engine import (
    WATER_SENSORS,
    _snap,
)
from custom_components.home_generative_agent.hga_new.nano.lead import (
    AIR_SWITCH,
    LIGHT_SWITCH,
    UNTIL,
    LeadLog,
    answer,
    leads,
)

from .test_hga_new_environment import devices, house, make, make_devices
from .test_hga_new_lights import make as make_lights
from .test_hga_new_lights import room

__all__ = ["devices", "house", "room"]


def _asks(text: str) -> Any:
    async def ask(_line: str) -> str:
        return text

    return ask


async def test_leads_until_the_time_passes(hass: HomeAssistant) -> None:
    """The switch alone is not enough, and the lead ends by itself."""
    hass.states.async_set(AIR_SWITCH, "on")
    assert not leads(hass, AIR_SWITCH, 100.0)
    hass.states.async_set(UNTIL, "x", {"timestamp": 200.0})
    assert leads(hass, AIR_SWITCH, 100.0)
    assert not leads(hass, AIR_SWITCH, 200.0)
    hass.states.async_set(AIR_SWITCH, "off")
    assert not leads(hass, AIR_SWITCH, 100.0)


async def test_answer_falls_back_to_rules() -> None:
    """Nonsense, a level the device cannot do or a held device: rules decide."""
    fan = {"kind": "fan", "caps": ("onoff", "speed"), "state": "on"}
    assert await answer(_asks("set 75"), fan) == ("set", 75)
    assert await answer(_asks("set 90"), fan) is None
    assert await answer(_asks("banana"), fan) is None
    assert await answer(_asks("off"), {**fan, "hold": True}) is None

    async def down(_line: str) -> str:
        raise OSError

    assert await answer(down, fan) is None


def test_log_keeps_changes_only() -> None:
    """The same decision for the same device is written once."""
    log = LeadLog()
    log.add("fan.a", "set 75", "verified")
    log.add("fan.a", "set 75", "verified")
    log.add("fan.a", "off", "verified")
    assert [e["nano"] for e in log.entries] == ["set 75", "off"]


def _lead(hass: HomeAssistant, *switches: str) -> None:
    for eid in switches:
        hass.states.async_set(eid, "on")
    hass.states.async_set(UNTIL, "x", {"timestamp": 4_000_000_000.0})


def _says(by_kind: dict[str, str]) -> Any:
    async def ask(line: str) -> str:
        return by_kind.get(line.split()[1], "keep")

    return ask


async def test_nano_outranks_the_rules(hass: HomeAssistant, devices) -> None:  # noqa: ARG001
    """The rules want the humidifier on and 75 %; Nano says otherwise."""
    _lead(hass, AIR_SWITCH)
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set("sensor.pm25", "30")
    engine, _ = make_devices(hass)
    engine.nano = _says({"fan": "keep", "humidifier": "keep", "climate": "keep"})
    hass.states.async_set("sensor.temp", "21")
    d = await engine.async_evaluate()
    assert d.action == "none"  # rule: 50 %
    assert d.humidifier.action == "none"  # rule: on
    assert d.climate.action == "none"  # rule: heat
    assert hass.states.get("humidifier.h").state == "off"
    assert hass.states.get("climate.ac").state == "off"
    assert {e["entity"] for e in engine.nano_log.entries} >= {
        "fan.air_purifier",
        "humidifier.h",
    }


@pytest.mark.parametrize(("pm", "speed"), [("40", 33), ("167", 75)])
async def test_nano_cannot_weaken_the_purifier_in_bad_air(
    hass: HomeAssistant,
    house,  # noqa: ARG001
    pm: str,
    speed: int,
) -> None:
    """Above the alert level it keeps running; from 50 it follows the rule."""
    _lead(hass, AIR_SWITCH)
    hass.states.async_set("input_boolean.owner", "on")
    hass.states.async_set("sensor.pm25", pm)
    engine, _ = make(hass)
    engine.nano = _says({"fan": "off"})
    d = await engine.async_evaluate()
    assert d.purifier_target == speed


async def test_silent_nano_leaves_the_rules(hass: HomeAssistant, devices) -> None:  # noqa: ARG001
    """No server, no change in behaviour."""
    hass.states.async_set("sensor.pm25", "30")  # dust would keep it off
    _lead(hass, AIR_SWITCH)

    async def down(_line: str) -> str:
        raise OSError

    engine, _ = make_devices(hass)
    engine.nano = down
    d = await engine.async_evaluate()
    assert d.humidifier.action == "humidifier_on_Level2"


async def test_nano_switches_a_lamp_the_rules_would_leave(
    hass: HomeAssistant, room
) -> None:
    """A bright room: the rules leave the lamps off, Nano turns the owned ones on."""
    _lead(hass, LIGHT_SWITCH)
    hass.states.async_set(room["lux"], "300", {"device_class": "illuminance"})
    engine, _clock, _wall = make_lights(hass)
    engine.nano = _says({"light": "on"})
    d = await engine.async_evaluate()
    assert d.action == "none"
    assert hass.states.get(room["lamp1"]).state == "on"
    assert hass.states.get(room["lamp3"]).state == "off"  # not owned
    assert {e["nano"] for e in engine.nano_log.entries} == {"on"}


async def test_a_lamp_switched_off_by_hand_stays_off(hass: HomeAssistant, room) -> None:
    """The user's hand outranks Nano."""
    _lead(hass, LIGHT_SWITCH)
    engine, _clock, wall = make_lights(hass)
    engine._manual_off.append(wall[0])
    engine.nano = _says({"light": "on"})
    await engine.async_evaluate()
    assert room["calls"] == []


@pytest.mark.parametrize(("pct", "sent"), [(33, 33), (50, 66), (66, 66), (75, 100)])
def test_a_step_is_requested_as_that_step(pct: int, sent: int) -> None:
    """Home Assistant rounds up, so the request must not exceed the step."""
    assert _snap(pct, 100 / 3) == sent
    assert math.ceil(sent / (100 / 3) - 1e-9) == math.ceil(pct / (100 / 3) - 0.01)


async def test_an_empty_humidifier_is_not_switched_on(
    hass: HomeAssistant,
    devices,  # noqa: ARG001
) -> None:
    """Neither the rules nor Nano start it while its water sensor is on."""
    _lead(hass, AIR_SWITCH)
    hass.states.async_set(WATER_SENSORS[0], "on")
    engine, _ = make_devices(hass)
    engine.nano = _says({"humidifier": "on"})
    d = await engine.async_evaluate()
    assert d.humidifier.control == "no_water"
    assert hass.states.get("humidifier.h").state == "off"
    assert "humidifier_no_water" in d.advice


async def test_an_unknown_water_state_waits(hass: HomeAssistant, devices) -> None:  # noqa: ARG001
    """Right after a restart the water sensor has not answered yet."""
    _lead(hass, AIR_SWITCH)
    hass.states.async_set(WATER_SENSORS[0], "unavailable")
    engine, _ = make_devices(hass)
    engine.nano = _says({"humidifier": "on"})
    d = await engine.async_evaluate()
    assert d.humidifier.control == "water_unknown"
    assert hass.states.get("humidifier.h").state == "off"


def test_the_lead_log_keeps_what_nano_saw() -> None:
    log = LeadLog()
    log.add("fan.x", "set 50", "ok", {"kind": "fan", "caps": ["onoff"], "state": "on"})
    assert log.entries[-1]["saw"].startswith("act fan caps=onoff state=on")
