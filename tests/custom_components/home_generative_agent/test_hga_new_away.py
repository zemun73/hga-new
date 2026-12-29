"""The brain's own away mode: it switches off, remembers and brings things back."""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from custom_components.home_generative_agent.hga_new.away import AWAY_SWITCH, LAMPS
from custom_components.home_generative_agent.hga_new.environment.picture_light import (
    away_hours,
    decide_away,
)
from custom_components.home_generative_agent.hga_new.insight import ACT
from custom_components.home_generative_agent.hga_new.night import STREAMER_MAIN
from custom_components.home_generative_agent.hga_new.types import ToolCall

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


@pytest.mark.usefixtures("house")
async def test_switched_off_on_the_way_home_it_leaves_the_lights(
    hass: HomeAssistant, opencode, freezer
) -> None:
    _, rt, _ = await boot(hass, opencode, freezer)
    lamp = "light.dnevna_soba_glavno_svetlo_switch_1"
    try:
        env, _ = devices(hass, rt, pm="12")
        hass.states.async_set("person.x", "not_home")
        freezer.tick(400)
        hass.states.async_set(lamp, "on")
        await go_away(hass)
        asked = env.asked
        hass.states.async_set(AWAY_SWITCH, "off")
        await hass.async_block_till_done()
        await hass.async_block_till_done()
        assert hass.states.get(lamp).state == "off"
        assert env.asked == asked + 1  # the heating does come back
    finally:
        rt.kitchen.async_stop()


@pytest.mark.usefixtures("house")
async def test_the_gateway_lets_the_distance_switch_it_on(
    hass: HomeAssistant, opencode, freezer
) -> None:
    _, rt, _ = await boot(hass, opencode, freezer)
    seen: list[str] = []

    async def handler(call: ServiceCall) -> None:
        seen.extend(call.data["entity_id"])
        for eid in call.data["entity_id"]:
            hass.states.async_set(eid, "on")

    hass.services.async_register("input_boolean", "turn_on", handler)
    other = "input_boolean.other"
    try:
        for eid in (AWAY_SWITCH, other):
            hass.states.async_set(eid, "off")
            await rt.gateway.async_execute(
                ACT, ToolCall("input_boolean", "turn_on", [eid], {}, task_id=eid)
            )
        await hass.async_block_till_done()
        assert seen == [AWAY_SWITCH]
        assert rt.travel is not None
    finally:
        rt.kitchen.async_stop()


def test_the_picture_light_burns_in_the_evening_of_an_absence() -> None:
    starts = set()
    for n in range(20):
        day = dt.date(2026, 12, 1) + dt.timedelta(days=n)
        start, end = away_hours(day)
        starts.add(start.time())
        noon = dt.datetime.combine(day, dt.time(12))
        assert abs(start - noon - dt.timedelta(hours=9)) <= dt.timedelta(minutes=12)
        assert abs(end - noon - dt.timedelta(hours=12)) <= dt.timedelta(minutes=12)
        minute = dt.timedelta(minutes=1)
        assert decide_away(noon, "on").action == "off"
        assert decide_away(start - minute, "off").action == "none"
        assert decide_away(start + minute, "off").action == "on"
        assert decide_away(end - minute, "on").action == "none"
        assert decide_away(end + minute, "on").action == "off"
    assert len(starts) > 10  # not the same minute every evening


@pytest.mark.usefixtures("house")
async def test_leaving_switches_the_television_and_the_music_off(
    hass: HomeAssistant, opencode, freezer
) -> None:
    _, rt, _ = await boot(hass, opencode, freezer)
    off: list[str] = []

    async def handler(call: ServiceCall) -> None:
        for eid in call.data["entity_id"]:
            off.append(eid)
            hass.states.async_set(eid, "off")

    hass.services.async_register("media_player", "turn_off", handler)
    try:
        devices(hass, rt, pm="12")
        tv = "media_player.samsung_tv_smart"
        hass.states.async_set(tv, "on", {"device_class": "tv"})
        hass.states.async_set(STREAMER_MAIN, "playing")
        await go_away(hass)
        assert STREAMER_MAIN in off
        assert any("tv" in e for e in off)
        assert rt.away.last["media"]["failed"] == {}
    finally:
        rt.kitchen.async_stop()
