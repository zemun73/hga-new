# ruff: noqa: S101, ANN, E501
"""The away switch: the lamps the brain owns go off, nothing else."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from custom_components.home_generative_agent.hga_new import away as away_mod
from custom_components.home_generative_agent.hga_new.away import AWAY_SWITCH, LAMPS

from .test_hga_new_integration import opencode as _opencode
from .test_hga_new_night import boot, lights_on
from .test_hga_new_night import house as _house

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

opencode = _opencode
house = _house


async def test_turning_the_away_switch_on_switches_the_brains_lamps_off(
    hass: HomeAssistant, opencode, freezer, house, monkeypatch
) -> None:
    monkeypatch.setattr(away_mod, "DELAY_S", 0.0)
    _, rt, _ = await boot(hass, opencode, freezer)
    try:
        assert rt.away is not None
        for e in LAMPS:
            hass.states.async_set(e, "on")
        hass.states.async_set("light.svetlo_slika", "on")
        hass.states.async_set(AWAY_SWITCH, "off")
        await hass.async_block_till_done()
        house.clear()
        hass.states.async_set(AWAY_SWITCH, "on")
        await hass.async_block_till_done()
        await hass.async_block_till_done()
        assert lights_on(hass, LAMPS) == []
        assert hass.states.get("light.svetlo_slika").state == "on"  # not in the list
        assert rt.away.status()["runs"] == 1
        assert sorted(rt.away.last["off"]) == sorted(LAMPS)
    finally:
        rt.kitchen.async_stop()


@pytest.mark.usefixtures("house")
async def test_a_restore_or_switching_back_does_nothing(
    hass: HomeAssistant,
    opencode,
    freezer,
    monkeypatch,
) -> None:
    monkeypatch.setattr(away_mod, "DELAY_S", 0.0)
    _, rt, _ = await boot(hass, opencode, freezer)
    try:
        for e in LAMPS:
            hass.states.async_set(e, "on")
        # no earlier state: a restore after a restart, not a decision
        hass.states.async_remove(AWAY_SWITCH)
        await hass.async_block_till_done()
        hass.states.async_set(AWAY_SWITCH, "on")
        await hass.async_block_till_done()
        assert rt.away.status()["runs"] == 0
        assert lights_on(hass, LAMPS) == list(LAMPS)
        # turning it off is not an away
        hass.states.async_set(AWAY_SWITCH, "off")
        await hass.async_block_till_done()
        assert rt.away.status()["runs"] == 0
    finally:
        rt.kitchen.async_stop()


async def test_lamps_already_off_cost_no_command(
    hass: HomeAssistant, opencode, freezer, house
) -> None:
    _, rt, _ = await boot(hass, opencode, freezer)
    try:
        for e in LAMPS:
            hass.states.async_set(e, "off")
        house.clear()
        res = await rt.away.run()
        assert res["asked"] == []
        assert not [c for c in house if c.service == "turn_off"]
    finally:
        rt.kitchen.async_stop()


class FakeEngine:
    """An engine that only records that it was asked to decide."""

    def __init__(self, action: str = "none") -> None:
        self.action = action
        self.asked = 0
        self.released = 0

    async def async_evaluate(self) -> SimpleNamespace:
        self.asked += 1
        return SimpleNamespace(action=self.action)

    def release_holds(self) -> None:
        self.released += 1


@pytest.mark.usefixtures("house")
async def test_coming_back_releases_the_holds_and_wakes_every_engine(
    hass: HomeAssistant, opencode, freezer, monkeypatch
) -> None:
    monkeypatch.setattr(away_mod, "DELAY_S", 0.0)
    _, rt, _ = await boot(hass, opencode, freezer)
    try:
        env = FakeEngine("purifier_75")
        rt.environment = env
        rt.lights = FakeEngine()
        rt.hallway = FakeEngine()
        rt.picture_light = None  # an engine that is not set up is skipped
        hass.states.async_set(AWAY_SWITCH, "on")
        await hass.async_block_till_done()
        hass.states.async_set(AWAY_SWITCH, "off")
        await hass.async_block_till_done()
        await hass.async_block_till_done()
        assert rt.away.status()["returns"] == 1
        assert env.released == 1
        assert env.asked == 1
        assert rt.lights.asked == 1
        assert rt.hallway.asked == 1
        assert rt.away.last_back["environment"] == "purifier_75"
        assert "kitchen" in rt.away.last_back
        assert "picture_light" not in rt.away.last_back
    finally:
        rt.kitchen.async_stop()


@pytest.mark.usefixtures("house")
async def test_switching_on_then_off_quickly_only_counts_the_last(
    hass: HomeAssistant, opencode, freezer, monkeypatch
) -> None:
    monkeypatch.setattr(away_mod, "DELAY_S", 0.0)
    _, rt, _ = await boot(hass, opencode, freezer)
    try:
        hass.states.async_set(AWAY_SWITCH, "off")
        await hass.async_block_till_done()
        # a restore (no earlier state) never counts as coming back
        hass.states.async_remove(AWAY_SWITCH)
        await hass.async_block_till_done()
        hass.states.async_set(AWAY_SWITCH, "off")
        await hass.async_block_till_done()
        assert rt.away.status()["returns"] == 0
    finally:
        rt.kitchen.async_stop()
