"""Dust keeps the humidifier off, danger is told, and Nano answers for its choices."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from custom_components.home_generative_agent.hga_new.environment.policy import (
    AirPolicy,
    humidifier_air_blocked,
)
from custom_components.home_generative_agent.hga_new.nano.guard import (
    JUDGE_AFTER_S,
    PAUSE_S,
    OutcomeGuard,
)
from custom_components.home_generative_agent.hga_new.nano.lead import (
    AIR_SWITCH,
    LIGHT_SWITCH,
)

from .test_hga_new_environment import Clock, devices, house, make, make_devices
from .test_hga_new_lights import make as make_lights
from .test_hga_new_lights import room
from .test_hga_new_nanolead import _lead, _says

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

__all__ = ["devices", "house", "room"]


@pytest.mark.parametrize(
    ("pm", "blocked", "want"),
    [
        (74, False, False),
        (75, False, True),
        (36, True, True),  # waits until the air is clean, no flapping
        (34, True, False),
        (None, True, True),
        (None, False, False),
    ],
)
def test_dust_block_has_hysteresis(pm, blocked, want) -> None:
    assert humidifier_air_blocked(pm, blocked, AirPolicy()) is want


@pytest.mark.parametrize("nano", [None, "on", "keep"])
async def test_dust_stops_a_running_humidifier(
    hass: HomeAssistant,
    devices,  # noqa: ARG001
    nano: str | None,
) -> None:
    """Dry air, but dusty: off, also when Nano wants it on."""
    engine, _ = make_devices(hass)
    if nano:
        _lead(hass, AIR_SWITCH)
        engine.nano = _says({"humidifier": nano})
    st = hass.states.get("humidifier.h")
    hass.states.async_set("humidifier.h", "on", dict(st.attributes))
    hass.states.async_set("sensor.pm25", "167")
    d = await engine.async_evaluate()
    assert d.humidifier.action == "humidifier_off"
    assert hass.states.get("humidifier.h").state == "off"
    assert "humidifier_waits_for_clean_air" in d.advice


async def test_danger_goes_out_once_after_three_hours(
    hass: HomeAssistant, house
) -> None:
    clock = Clock()
    engine, _ = make(hass, clock)

    def told() -> int:
        return sum(
            c.data.get("notification_id") == "hga_new_pm25_danger" for c in house
        )

    await engine.async_evaluate()
    assert told() == 0
    clock.t += 10800
    await engine.async_evaluate()
    assert told() == 1
    clock.t += 3600
    await engine.async_evaluate()
    assert told() == 1
    clock.t += 43200
    await engine.async_evaluate()
    assert told() == 2


def test_three_bad_outcomes_pause_nano_then_it_starts_clean() -> None:
    g = OutcomeGuard()
    now = 0.0
    for i in range(3):
        g.start("fan.a", now, 20.0)
        now += JUDGE_AFTER_S
        assert g.review(now, 60.0) is (i == 2)
    assert g.paused(now)
    assert not g.paused(now + PAUSE_S)
    g.start("fan.a", now + PAUSE_S, 20.0)
    assert g.review(now + PAUSE_S + JUDGE_AFTER_S, 60.0) is False
    assert g.as_dict(now)["bad"] == 4


def test_good_and_unknown_outcomes_do_not_pause() -> None:
    g = OutcomeGuard()
    g.start("fan.a", 0, 20.0)
    assert not g.review(JUDGE_AFTER_S, None)  # no reading: not judged yet
    assert (g.good, g.bad) == (0, 0)
    g.review(JUDGE_AFTER_S + 60, 25.0)
    assert (g.good, g.bad) == (1, 0)


async def test_a_paused_nano_leaves_the_air_to_the_rules(
    hass: HomeAssistant,
    devices,  # noqa: ARG001
) -> None:
    _lead(hass, AIR_SWITCH)
    hass.states.async_set("sensor.pm25", "8")
    engine, _ = make_devices(hass)
    engine.nano = _says({"humidifier": "keep"})
    engine.nano_guard.paused_until = 1e12
    d = await engine.async_evaluate()
    assert d.humidifier.action == "humidifier_on_Level2"
    assert "nano_leads" not in d.advice


async def test_one_correction_of_the_room_counts_once(
    hass: HomeAssistant, room
) -> None:
    """The user undoes Nano's lamps: one bad outcome, however many lamps."""
    _lead(hass, LIGHT_SWITCH)
    hass.states.async_set(room["lux"], "300", {"device_class": "illuminance"})
    engine, _clock, wall = make_lights(hass)
    engine.async_start()
    engine.nano = _says({"light": "on"})
    await engine.async_evaluate()
    await hass.async_block_till_done()
    engine.nano = _says({"light": "keep"})
    wall[0] += 60
    hass.states.async_set(room["lamp1"], "off")
    await hass.async_block_till_done()
    assert (engine.nano_guard.good, engine.nano_guard.bad) == (0, 1)
    engine.async_stop()
