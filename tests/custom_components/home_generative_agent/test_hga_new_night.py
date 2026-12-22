# ruff: noqa: S101, ANN, E501
# ruff: noqa: RUF001
"""Laku noć: the lights go off, the bedside lamp on, the kitchen has a night mode."""

from __future__ import annotations

import datetime as dt
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import pytest
from homeassistant.util import dt as dt_util
from pytest_homeassistant.common import async_fire_time_changed

from custom_components.home_generative_agent.const import DOMAIN
from custom_components.home_generative_agent.hga_new.environment.kitchen import (
    DEFAULT_BULBS,
    KitchenContext,
    KitchenPolicy,
    decide,
)
from custom_components.home_generative_agent.hga_new.night import (
    BEDSIDE_LAMP,
    KITCHEN_LIGHTS,
    LIVING_ROOM_LIGHTS,
    is_goodnight,
    next_end,
    too_early,
)
from custom_components.home_generative_agent.hga_new.runtime import (
    async_setup_hga_new,
)

from .test_hga_new_integration import make_entry
from .test_hga_new_integration import opencode as _opencode

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, ServiceCall

opencode = _opencode  # the fake model server of the integration tests
P = KitchenPolicy()
NIGHT_TIME = dt.time(23, 30)
PRESENCE = "binary_sensor.senzor_prisutnosti_kuhinja_occupancy"
LUX = "sensor.senzor_prisutnosti_kuhinja_illuminance"


def ctx(**kw: Any) -> KitchenContext:
    base: dict[str, Any] = {
        "now": NIGHT_TIME,
        "present": True,
        "lux": 5.0,
        "lights_on": False,
        "brightness_pct": None,
        "available": 4,
        "total": 4,
        "owned": True,
        "night": True,
        "fresh_entry": True,
    }
    base.update(kw)
    return KitchenContext(**base)


# -- the sentence ------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Laku noć",
        "laku noć.",
        "Laku noc!",
        "lako noć",
        "hej HGA laku noć",
        "Laku noć svima",
        "good night",
        "Bona nit.",
        "Buenas noches",
        "Buna noapte!",
        "Gute Nacht",
        "Dobranoc",
        "Лаку ноћ",
        "Лаку ноћ.",
        "Хеј HGA, лаку ноћ",
        "лаку ноћ, идем да спавам",
        "laku nnoc",
        "lahku noc",
        "Alexa, laku noć.",
        "Laka noć",
    ],
)
def test_goodnight_is_recognised(text) -> None:
    assert is_goodnight(text)


@pytest.mark.parametrize(
    "text",
    [
        "pusti pesmu laku noć",
        "pusti laku noc od Dire Straits",
        "laku noć deco, ugasi svetlo",
        "ugasi svetlo",
        "noć",
        "dobro jutro",
        "",
    ],
)
def test_a_song_title_or_a_longer_request_is_not_goodnight(text) -> None:
    assert not is_goodnight(text)


def test_the_mode_ends_at_the_next_0700() -> None:
    tz = dt_util.get_time_zone("Europe/Belgrade")
    late = dt.datetime(2026, 12, 10, 23, 30, tzinfo=tz)
    assert next_end(late) == dt.datetime(2026, 12, 11, 7, 0, tzinfo=tz)
    early = dt.datetime(2026, 12, 11, 5, 0, tzinfo=tz)
    assert next_end(early) == dt.datetime(2026, 12, 11, 7, 0, tzinfo=tz)


# -- the kitchen rules, no Home Assistant -----------------------------------------


def test_somebody_walks_in_and_the_light_goes_on_at_ten_percent() -> None:
    plan = decide(ctx(), P)
    assert plan.action == "on"
    assert plan.look is not None
    assert plan.look.brightness == 10


def test_light_level_and_the_old_time_bands_do_not_matter_at_night() -> None:
    assert decide(ctx(lux=900.0), P).action == "on"  # bright reading: still on
    assert decide(ctx(morning_hold=True), P).action == "on"  # evening hand-off ignored


def test_nobody_for_two_minutes_switches_it_off_not_before() -> None:
    def gone(s: float) -> KitchenContext:
        return ctx(present=False, lights_on=True, brightness_pct=10, absent_for_s=s)

    assert decide(gone(119.0), P).action == "none"
    assert decide(gone(120.0), P).action == "off"


def test_somebody_who_was_already_there_waits_for_a_new_entry() -> None:
    plan = decide(ctx(fresh_entry=False), P)
    assert plan.action == "none"
    assert "novi ulazak" in plan.reasons[0]


def test_a_hand_switch_off_is_not_undone_at_once() -> None:
    assert decide(ctx(since_manual_s=60.0), P).action == "none"
    assert decide(ctx(since_manual_s=400.0), P).action == "on"


def test_the_night_mode_leaves_the_user_brightness_alone() -> None:
    plan = decide(ctx(lights_on=True, brightness_pct=80), P)
    assert plan.action == "none"


def test_absence_and_cinema_guards_still_keep_the_brain_out() -> None:
    assert decide(ctx(guards_on=["input_boolean.rezim_odsustva"]), P).action == "none"


def test_the_normal_rules_are_back_when_the_mode_is_off() -> None:
    normal = ctx(night=False, now=dt.time(12, 0), lux=80.0)
    assert decide(normal, P).look.brightness == 60  # the day look, not 10 %


# -- the whole thing on a real Home Assistant --------------------------------------


@pytest.fixture
def house(hass: HomeAssistant):
    calls: list[ServiceCall] = []
    for eid in DEFAULT_BULBS:
        hass.states.async_set(eid, "on", {"brightness": 255, "color_temp_kelvin": 5600})
        hass.states.async_set(
            f"input_boolean.hga_preuzima_light_{eid.split('.', 1)[1]}", "on"
        )
    hass.states.async_set("light.radno_svetlo_kuhinja", "on")
    for eid in (
        "light.lampa1",
        "light.lampa2",
        "light.dnevna_soba_glavno_svetlo_switch_1",
    ):
        hass.states.async_set(eid, "on")
    for eid in LIVING_ROOM_LIGHTS:
        if hass.states.get(eid) is None and eid != "light.svetlo_slika":
            hass.states.async_set(eid, "off")
    hass.states.async_set(BEDSIDE_LAMP, "off", {"friendly_name": "Lampa pored kreveta"})
    hass.states.async_set(PRESENCE, "off")
    hass.states.async_set(LUX, "5")
    for g in ("rezim_odsustva", "sleep_mode", "input_boolean_bioskop_rezim"):
        hass.states.async_set(f"input_boolean.{g}", "off")

    async def light(call: ServiceCall) -> None:
        calls.append(call)
        for eid in call.data["entity_id"]:
            if call.service == "turn_on":
                pct = call.data.get("brightness_pct", 100)
                hass.states.async_set(
                    eid,
                    "on",
                    {"brightness": round(pct * 2.55), "color_temp_kelvin": 3200},
                )
            else:
                hass.states.async_set(eid, "off")

    async def switch(call: ServiceCall) -> None:
        calls.append(call)
        for eid in call.data["entity_id"]:
            hass.states.async_set(eid, "on" if call.service == "turn_on" else "off")

    hass.services.async_register("light", "turn_on", light)
    hass.services.async_register("light", "turn_off", light)
    hass.services.async_register("switch", "turn_on", switch)
    hass.services.async_register("switch", "turn_off", switch)
    return calls


class Clocks:
    """Controllable monotonic and wall clocks for the kitchen engine."""

    def __init__(self) -> None:
        self.mono = 1000.0
        self.wall = dt_util.utcnow().timestamp()

    def advance(self, s: float) -> None:
        self.mono += s
        self.wall += s


async def boot(hass, opencode, freezer, at="2026-12-10 22:30:00+00:00"):
    await hass.config.async_set_time_zone("Europe/Belgrade")
    freezer.move_to(at)  # 23:30 in Belgrade
    entry = make_entry(hass, opencode["url"])
    rt = await async_setup_hga_new(hass, entry)
    assert rt is not None
    assert rt.night is not None
    assert rt.kitchen is not None
    rt.gateway.set_execute(True)
    clocks = Clocks()
    rt.kitchen._clock = lambda: clocks.mono
    rt.kitchen._wall = lambda: clocks.wall
    return entry, rt, clocks


def lights_on(hass, eids):
    return [
        e for e in eids if (st := hass.states.get(e)) is not None and st.state == "on"
    ]


async def test_goodnight_switches_off_lights_lights_the_lamp_and_starts_the_mode(
    hass, opencode, freezer, house
) -> None:
    _, rt, _ = await boot(hass, opencode, freezer)
    try:
        before_hall = hass.states.get("light.hodnik_svetlo")
        reply = await rt.orchestrator.handle("Laku noć", source="voice")
        assert reply.handled
        assert reply.agent == "night"
        assert reply.ok, reply.text
        # 2. living room and kitchen: everything that was on is off
        assert lights_on(hass, KITCHEN_LIGHTS) == []
        assert lights_on(hass, LIVING_ROOM_LIGHTS) == []
        # 3. the bedside lamp is on
        assert hass.states.get(BEDSIDE_LAMP).state == "on"
        # nothing else was touched and nothing switches the lamp off
        assert hass.states.get("light.hodnik_svetlo") == before_hall
        assert not any(c.domain == "switch" and c.service == "turn_off" for c in house)
        assert rt.night.active
        assert "10%" in reply.text
        assert "light.svetlo_slika" in reply.data["missing"]  # reported, not guessed
        assert rt.night.status()["until"].startswith("2026-12-11T07:00")
    finally:
        rt.kitchen.async_stop()


async def test_night_mode_kitchen_on_ten_percent_off_after_two_minutes_and_cancel(
    hass, opencode, freezer, house
) -> None:
    _, rt, clocks = await boot(hass, opencode, freezer)
    try:
        await rt.orchestrator.handle("laku noć", source="voice")
        house.clear()
        clocks.advance(5)
        # 4. somebody walks in: ten percent
        hass.states.async_set(PRESENCE, "on")
        await hass.async_block_till_done()
        on = [c for c in house if c.service == "turn_on"]
        assert on
        assert on[-1].data["brightness_pct"] == 10
        assert sorted(on[-1].data["entity_id"]) == sorted(DEFAULT_BULBS)
        # 6. back before two minutes: nothing is switched off
        hass.states.async_set(PRESENCE, "off")
        await hass.async_block_till_done()
        clocks.advance(90)
        hass.states.async_set(PRESENCE, "on")
        await hass.async_block_till_done()
        clocks.advance(
            60
        )  # 150 s after the first absence began, but the person is back
        await rt.kitchen.async_evaluate()
        assert not [c for c in house if c.service == "turn_off"]
        assert lights_on(hass, DEFAULT_BULBS) == list(DEFAULT_BULBS)
        # 5. gone for two minutes: off
        hass.states.async_set(PRESENCE, "off")
        await hass.async_block_till_done()
        clocks.advance(100)
        await rt.kitchen.async_evaluate()
        assert lights_on(hass, DEFAULT_BULBS) == list(DEFAULT_BULBS)  # 100 s: still on
        clocks.advance(25)
        async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=130))
        await hass.async_block_till_done()
        assert lights_on(hass, DEFAULT_BULBS) == []
        off = [c for c in house if c.service == "turn_off"]
        assert off
    finally:
        rt.kitchen.async_stop()


async def test_somebody_still_in_the_kitchen_does_not_get_the_light_back(
    hass, opencode, freezer, house
) -> None:
    hass.states.async_set(PRESENCE, "on")  # standing there when saying goodnight
    _, rt, clocks = await boot(hass, opencode, freezer)
    try:
        await rt.orchestrator.handle("Laku noć", source="voice")
        house.clear()
        await rt.kitchen.async_evaluate()
        assert lights_on(hass, DEFAULT_BULBS) == []  # not switched on again at once
        hass.states.async_set(PRESENCE, "off")
        await hass.async_block_till_done()
        clocks.advance(5)
        hass.states.async_set(PRESENCE, "on")  # a new entry
        await hass.async_block_till_done()
        assert [c for c in house if c.service == "turn_on"]
    finally:
        rt.kitchen.async_stop()


async def test_at_0700_the_mode_ends_and_the_normal_kitchen_rules_return(
    hass, opencode, freezer, house
) -> None:
    _, rt, clocks = await boot(hass, opencode, freezer)
    try:
        await rt.orchestrator.handle("Laku noć", source="voice")
        assert rt.night.active
        # a person is in the dark kitchen when the morning comes
        freezer.move_to("2026-12-11 05:59:59+00:00")  # 06:59:59
        async_fire_time_changed(hass)
        await hass.async_block_till_done()
        assert rt.night.active  # not yet
        hass.states.async_set(PRESENCE, "on")
        await hass.async_block_till_done()
        clocks.advance(3 * 3600)
        house.clear()
        freezer.move_to("2026-12-11 06:00:00.5+00:00")  # 07:00 in Belgrade
        async_fire_time_changed(hass)
        await hass.async_block_till_done()
        assert not rt.night.active  # 7. deactivated
        assert rt.night.status()["until"] is None
        assert rt.night.state == {}
        # 8. the ordinary rule: dark and somebody there -> the active look, 60 %
        on = [c for c in house if c.service == "turn_on"]
        assert on
        assert on[-1].data["brightness_pct"] == 60
    finally:
        rt.kitchen.async_stop()


@pytest.mark.usefixtures("house")
async def test_the_mode_survives_a_restart_and_a_stale_one_is_dropped(
    hass, opencode, freezer
) -> None:
    _, rt, _ = await boot(hass, opencode, freezer)
    try:
        await rt.orchestrator.handle("Laku noć", source="voice")
        saved = dict(rt.night.state)
        assert saved
        await rt.night._store.async_save(saved)
        from custom_components.home_generative_agent.hga_new.night import (  # noqa: PLC0415
            NightMode,
        )

        again = NightMode(hass, rt)
        await again.async_load()
        assert again.active  # still 23:30
        freezer.move_to("2026-12-11 07:00:00+00:00")  # 08:00: it has ended
        later = NightMode(hass, rt)
        await later.async_load()
        assert not later.active
        assert later.state == {}
    finally:
        rt.kitchen.async_stop()


@pytest.mark.usefixtures("house")
async def test_nothing_is_claimed_when_the_gateway_does_not_execute(
    hass, opencode, freezer
) -> None:
    _, rt, _ = await boot(hass, opencode, freezer)
    try:
        rt.gateway.set_execute(False)  # observe mode: commands are only planned
        reply = await rt.orchestrator.handle("Laku noć", source="voice")
        assert not reply.ok
        assert "nisam uspeo" in reply.text
        assert not rt.night.active  # no night mode that did not happen
        assert lights_on(hass, KITCHEN_LIGHTS) != []
        assert hass.states.get(BEDSIDE_LAMP).state == "off"
    finally:
        rt.kitchen.async_stop()


@pytest.mark.usefixtures("house")
async def test_the_service_reports_and_ends_the_mode(
    hass, opencode, freezer, hass_admin_user
) -> None:
    from homeassistant.core import Context  # noqa: PLC0415

    _, rt, _ = await boot(hass, opencode, freezer)
    try:
        st = await hass.services.async_call(
            DOMAIN, "hga_night", {}, blocking=True, return_response=True
        )
        assert st["active"] is False
        await rt.orchestrator.handle("Laku noć", source="voice")
        st = await hass.services.async_call(
            DOMAIN,
            "hga_night",
            {"action": "status"},
            blocking=True,
            return_response=True,
        )
        assert st["active"] is True
        assert st["ends_at"] == "07:00 Europe/Belgrade"
        end = await hass.services.async_call(
            DOMAIN,
            "hga_night",
            {"action": "end"},
            blocking=True,
            return_response=True,
            context=Context(user_id=hass_admin_user.id),
        )
        assert end["ended"] is True
        assert not rt.night.active
    finally:
        rt.kitchen.async_stop()


def test_the_entity_ids_are_the_ones_found_in_this_home() -> None:
    assert BEDSIDE_LAMP == "light.spavaca_soba_lampa_krevet_socket"
    assert set(DEFAULT_BULBS) <= set(KITCHEN_LIGHTS)
    assert "light.radno_svetlo_kuhinja" in KITCHEN_LIGHTS
    assert "light.hodnik_svetlo" not in {*KITCHEN_LIGHTS, *LIVING_ROOM_LIGHTS}


def test_a_spoken_goodnight_is_ignored_between_0700_and_2200() -> None:
    tz = dt.timezone(timedelta(hours=1))
    day = dt.datetime(2026, 12, 20, tzinfo=tz)
    assert too_early(day.replace(hour=13, minute=10))
    assert too_early(day.replace(hour=7))
    assert too_early(day.replace(hour=21, minute=59))
    assert not too_early(day.replace(hour=22))
    assert not too_early(day.replace(hour=23, minute=30))
    assert not too_early(day.replace(hour=2))
    assert not too_early(day.replace(hour=6, minute=59))


def test_goodnight_misheard_as_noj() -> None:
    """The Echo wrote "Lako noj." for "Laku noć" (2026-12-23, 00:12)."""
    assert is_goodnight("Lako noj.")
    assert not is_goodnight("Pusti lako noj")
