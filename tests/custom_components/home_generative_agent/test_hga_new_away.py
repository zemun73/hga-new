# ruff: noqa: S101, ANN, E501, ARG001
"""The brain's own away mode: it switches off, remembers and brings things back."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from custom_components.home_generative_agent.hga_new.away import AWAY_SWITCH, LAMPS

from .test_hga_new_integration import opencode as _opencode
from .test_hga_new_night import boot, lights_on
from .test_hga_new_night import house as _house

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, ServiceCall

opencode = _opencode
house = _house
HUM = "humidifier.h"
PUR = "fan.p"
PM = "sensor.pm"


class FakeEngine:
    """An engine that only records that it was asked to decide."""

    def __init__(self, action: str = "none", entities=None) -> None:
        self.action = action
        self.asked = 0
        self.released = 0
        self.entities = entities

    async def async_evaluate(self) -> SimpleNamespace:
        self.asked += 1
        return SimpleNamespace(action=self.action)

    def release_holds(self) -> None:
        self.released += 1


def devices(
    hass: HomeAssistant, rt, *, pm: str
) -> tuple[FakeEngine, list[ServiceCall]]:
    calls: list[ServiceCall] = []
    hass.states.async_set(HUM, "on")
    hass.states.async_set(PUR, "on")
    hass.states.async_set(PM, pm)

    async def handler(call: ServiceCall) -> None:
        calls.append(call)
        for eid in call.data["entity_id"]:
            hass.states.async_set(eid, "on" if call.service == "turn_on" else "off")

    hass.services.async_register("humidifier", "turn_off", handler)
    hass.services.async_register("fan", "turn_off", handler)
    env = FakeEngine(entities=SimpleNamespace(humidifier=HUM, purifier=PUR, pm25=PM))
    rt.environment = env
    return env, calls


async def go_away(hass: HomeAssistant) -> None:
    hass.states.async_set(AWAY_SWITCH, "off")
    await hass.async_block_till_done()
    hass.states.async_set(AWAY_SWITCH, "on")
    await hass.async_block_till_done()
    await hass.async_block_till_done()


@pytest.mark.usefixtures("house")
async def test_leaving_remembers_and_switches_everything_off(
    hass: HomeAssistant, opencode, freezer
) -> None:
    _, rt, _ = await boot(hass, opencode, freezer)
    try:
        env, _ = devices(hass, rt, pm="12")
        hass.states.async_set("light.svetlo_slika", "on")
        hass.states.async_set("light.glavno_svetlo_kuhinja", "on")
        hass.states.async_set(
            "light.dnevna_soba_glavno_svetlo_switch_1",
            "on",
            {"brightness": 120, "color_temp_kelvin": 2700},
        )
        await go_away(hass)
        on = [e.entity_id for e in hass.states.async_all("light") if e.state == "on"]
        assert sorted(on) == ["light.glavno_svetlo_kuhinja", "light.svetlo_slika"]
        assert hass.states.get(HUM).state == "off"
        assert hass.states.get(PUR).state == "off"  # clean air: it may stop
        assert env.asked == 1  # the engine holds the away temperature at once
        snap = rt.away.snapshot
        assert snap["light.dnevna_soba_glavno_svetlo_switch_1"] == {
            "brightness": 120,
            "color_temp_kelvin": 2700,
        }
        assert not set(LAMPS) & set(snap)  # the engines bring those back
        assert rt.away.status()["runs"] == 1
    finally:
        rt.kitchen.async_stop()


@pytest.mark.usefixtures("house")
async def test_bad_air_keeps_the_purifier_running(
    hass: HomeAssistant, opencode, freezer
) -> None:
    _, rt, _ = await boot(hass, opencode, freezer)
    try:
        devices(hass, rt, pm="234")
        await go_away(hass)
        assert hass.states.get(HUM).state == "off"
        assert hass.states.get(PUR).state == "on"
        assert "bad air" in rt.away.last["devices"][PUR]
    finally:
        rt.kitchen.async_stop()


@pytest.mark.usefixtures("house")
async def test_coming_back_restores_lights_and_wakes_every_engine(
    hass: HomeAssistant, opencode, freezer
) -> None:
    _, rt, _ = await boot(hass, opencode, freezer)
    try:
        env, _ = devices(hass, rt, pm="12")
        rt.lights = FakeEngine()
        rt.hallway = FakeEngine()
        rt.picture_light = None  # an engine that is not set up is skipped
        hass.states.async_set(
            "light.dnevna_soba_glavno_svetlo_switch_1",
            "on",
            {"brightness": 120, "color_temp_kelvin": 2700},
        )
        await go_away(hass)
        assert (
            hass.states.get("light.dnevna_soba_glavno_svetlo_switch_1").state == "off"
        )
        hass.states.async_set(AWAY_SWITCH, "off")
        await hass.async_block_till_done()
        await hass.async_block_till_done()
        assert hass.states.get("light.dnevna_soba_glavno_svetlo_switch_1").state == "on"
        assert rt.away.snapshot == {}
        assert rt.away.status()["returns"] == 1
        assert env.released == 1
        assert env.asked == 2  # once leaving, once coming back
        assert rt.lights.asked == 1
        assert rt.hallway.asked == 1
        assert (
            "light.dnevna_soba_glavno_svetlo_switch_1" in rt.away.last_back["restored"]
        )
        assert "kitchen" in rt.away.last_back
        assert "picture_light" not in rt.away.last_back
    finally:
        rt.kitchen.async_stop()


async def test_a_light_that_is_on_already_is_left_alone_on_return(
    hass: HomeAssistant, opencode, freezer, house
) -> None:
    _, rt, _ = await boot(hass, opencode, freezer)
    try:
        devices(hass, rt, pm="12")
        await go_away(hass)
        hass.states.async_set("light.dnevna_soba_glavno_svetlo_switch_1", "on")
        house.clear()
        hass.states.async_set(AWAY_SWITCH, "off")
        await hass.async_block_till_done()
        await hass.async_block_till_done()
        turned_on = [
            e for c in house if c.service == "turn_on" for e in c.data["entity_id"]
        ]
        assert "light.dnevna_soba_glavno_svetlo_switch_1" not in turned_on
    finally:
        rt.kitchen.async_stop()


@pytest.mark.usefixtures("house")
async def test_a_restore_after_a_restart_is_not_a_decision(
    hass: HomeAssistant, opencode, freezer
) -> None:
    _, rt, _ = await boot(hass, opencode, freezer)
    try:
        for e in LAMPS:
            hass.states.async_set(e, "on")
        hass.states.async_remove(AWAY_SWITCH)  # no earlier state
        await hass.async_block_till_done()
        hass.states.async_set(AWAY_SWITCH, "on")
        await hass.async_block_till_done()
        assert rt.away.status()["runs"] == 0
        assert lights_on(hass, LAMPS) == list(LAMPS)
        hass.states.async_remove(AWAY_SWITCH)
        await hass.async_block_till_done()
        hass.states.async_set(AWAY_SWITCH, "off")
        await hass.async_block_till_done()
        assert rt.away.status()["returns"] == 0
    finally:
        rt.kitchen.async_stop()
