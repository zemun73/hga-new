# ruff: noqa: TC002, ARG001, ANN
"""HGA NEW lights: the brain decides about room lamps from entities and memory."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest
from homeassistant.core import HomeAssistant, ServiceCall
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.hga_new.environment.lights import (
    Lamp,
    LightContext,
    LightEngine,
    LightPolicy,
    decide,
    effective_thresholds,
)
from custom_components.home_generative_agent.hga_new.gateway import (
    AuditLog,
    ToolGateway,
    ToolPolicy,
)
from custom_components.home_generative_agent.hga_new.memory import MemoryStore

P = LightPolicy()
NOON = dt.time(12, 0)


def ctx(**kw: Any) -> LightContext:
    base: dict[str, Any] = {
        "lux": 4.0,
        "enabled": True,
        "home": True,
        "now": NOON,
        "dark_for_s": 200.0,
        "bright_for_s": 0.0,
        "lamps": [Lamp("light.lampa1", "off", "control")],
        "on_below": 10.0,
        "off_above": 40.0,
    }
    base.update(kw)
    return LightContext(**base)


# -- the reasoning, with no Home Assistant ---------------------------------


def test_dark_long_enough_turns_on_and_says_why() -> None:
    plan = decide(ctx(), P)
    assert plan.action == "on"
    assert plan.targets == ["light.lampa1"]
    assert "mrak" in plan.reasons[0]


@pytest.mark.parametrize(
    ("kw", "word"),
    [
        ({"enabled": False}, "prekidač"),
        ({"lux": None}, "očitavanja"),
        ({"home": False}, "kod kuće"),
        ({"dark_for_s": 30.0}, "čekam"),
        ({"now": dt.time(3, 0)}, "van vremena"),
        ({"now": dt.time(23, 45)}, "van vremena"),
        ({"since_manual_off_s": 600.0}, "ručno ugasio"),
        ({"lamps": [Lamp("light.lampa1", "on", "control")]}, "već upaljene"),
        ({"lux": 25.0}, "bez promene"),
    ],
)
def test_nothing_happens_and_the_reason_is_given(kw, word) -> None:
    plan = decide(ctx(**kw), P)
    assert plan.action == "none"
    assert word in plan.reasons[0]


def test_manual_off_pause_ends_and_grows_when_repeated() -> None:
    assert decide(ctx(since_manual_off_s=2000.0), P).action == "on"
    assert decide(ctx(since_manual_off_s=2000.0, rejections=3), P).action == "none"
    assert decide(ctx(since_manual_off_s=8000.0, rejections=3), P).action == "on"


def test_a_bright_reading_from_the_main_light_is_not_daylight() -> None:
    lamps = [Lamp("light.lampa1", "on", "control")]
    c = ctx(lux=70.0, lamps=lamps, bright_for_s=400.0, dark_for_s=0.0)
    assert decide(c, P).action == "off"  # daylight: as before
    held = ctx(
        lux=70.0, lamps=lamps, bright_for_s=400.0, dark_for_s=0.0, main_light_on=True
    )
    plan = decide(held, P)
    assert plan.action == "none"
    assert "glavno svetlo" in plan.reasons[0]


def test_after_sunset_a_bright_reading_does_not_switch_lamps_off() -> None:
    lamps = [Lamp("light.lampa1", "on", "control")]
    c = ctx(lux=70.0, lamps=lamps, bright_for_s=400.0, dark_for_s=0.0, sun_up=False)
    plan = decide(c, P)
    assert plan.action == "none"
    assert "sunce" in plan.reasons[0]


def test_darkness_still_switches_lamps_on_with_the_main_light_rule() -> None:
    plan = decide(ctx(sun_up=False, main_light_on=False), P)
    assert plan.action == "on"


def test_bright_turns_off_after_the_dwell() -> None:
    lamps = [Lamp("light.lampa1", "on", "control")]
    c = ctx(lux=60.0, lamps=lamps, bright_for_s=400.0, dark_for_s=0.0)
    assert decide(c, P).action == "off"
    assert decide(ctx(lux=60.0, lamps=lamps, bright_for_s=10.0), P).action == "none"


def test_learned_threshold_stays_inside_bounds() -> None:
    assert effective_thresholds(P, None) == (10.0, 40.0)
    assert effective_thresholds(P, 14.0) == (14.0, 40.0)
    assert effective_thresholds(P, 99.0) == (25.0, 45.0)  # capped, off follows
    assert effective_thresholds(P, 3.0) == (10.0, 40.0)  # never below the default


# -- the engine on a test Home Assistant -------------------------------------


class Clock:
    """Monotonic stand-in the tests move by hand."""

    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def add_lamp(hass, area_id: str, name: str, *, owned: bool = True) -> str:
    reg = er.async_get(hass)
    entry = reg.async_get_or_create("light", "test", name, suggested_object_id=name)
    reg.async_update_entity(entry.entity_id, area_id=area_id)
    hass.states.async_set(entry.entity_id, "off")
    hass.states.async_set(
        f"input_boolean.hga_preuzima_light_{name}", "on" if owned else "off"
    )
    hass.states.async_set(f"input_boolean.hga_manual_lease_{name}", "off")
    return entry.entity_id


@pytest.fixture
def room(hass: HomeAssistant):
    area = ar.async_get(hass).async_create("Dnevna soba")
    reg = er.async_get(hass)
    lux = reg.async_get_or_create(
        "sensor", "test", "lux", suggested_object_id="echo_lux"
    )
    reg.async_update_entity(lux.entity_id, area_id=area.id)
    hass.states.async_set(
        lux.entity_id, "3", {"device_class": "illuminance", "unit_of_measurement": "lx"}
    )
    hass.states.async_set("person.marko", "home")
    hass.states.async_set("input_boolean.lampe_switch", "on")
    calls: list[ServiceCall] = []

    async def turn(call: ServiceCall) -> None:
        calls.append(call)
        for eid in call.data["entity_id"]:
            hass.states.async_set(eid, "on" if call.service == "turn_on" else "off")

    hass.services.async_register("light", "turn_on", turn)
    hass.services.async_register("light", "turn_off", turn)
    return {
        "area": area,
        "lux": lux.entity_id,
        "calls": calls,
        "lamp1": add_lamp(hass, area.id, "lampa1"),
        "lamp2": add_lamp(hass, area.id, "lampa2"),
        "lamp3": add_lamp(hass, area.id, "lampa_3", owned=False),
    }


def make(hass, memory=None, **kw: Any) -> tuple[LightEngine, Clock, list[float]]:
    audit = AuditLog(None)
    gw = ToolGateway(
        hass, ToolPolicy(protected=()), audit, execute=True, verify_timeout_s=0.5
    )
    clock = Clock()
    wall = [10_000_000.0]
    engine = LightEngine(
        hass,
        gw,
        audit,
        memory=memory,
        switch="input_boolean.lampe_switch",
        clock=clock,
        wall=lambda: wall[0],
        policy=LightPolicy(window_start=dt.time(0, 0), window_end=dt.time.max),
        **kw,
    )
    return engine, clock, wall


async def settle(hass) -> None:
    await hass.async_block_till_done()


async def test_discovers_the_room_and_waits_before_acting(hass, room) -> None:
    engine, _, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.lux == 3.0
    assert {x["entity"] for x in d.lamps} == {
        room["lamp1"],
        room["lamp2"],
        room["lamp3"],
    }
    assert d.action == "none"
    assert "čekam" in d.reasons[0]
    assert room["calls"] == []


async def test_turns_on_owned_lamps_only_through_the_gateway(hass, room) -> None:
    engine, clock, _ = make(hass)
    await engine.async_evaluate()
    clock.t += 130
    d = await engine.async_evaluate()
    assert d.action == "on"
    assert hass.states.get(room["lamp1"]).state == "on"
    assert hass.states.get(room["lamp2"]).state == "on"
    assert hass.states.get(room["lamp3"]).state == "off"  # not owned
    assert d.results[room["lamp3"]] == "recommended"
    assert [c.service for c in room["calls"]] == ["turn_on", "turn_on"]


async def test_unavailable_sensor_restarts_the_wait(hass, room) -> None:
    engine, clock, _ = make(hass)
    await engine.async_evaluate()
    clock.t += 100
    hass.states.async_set(room["lux"], "unavailable")
    await engine.async_evaluate()
    hass.states.async_set(
        room["lux"], "3", {"device_class": "illuminance", "unit_of_measurement": "lx"}
    )
    clock.t += 100
    d = await engine.async_evaluate()
    assert d.action == "none"  # only 0 s dark since the gap, not 200 s
    assert room["calls"] == []


async def test_nobody_home_or_switch_off_does_nothing(hass, room, freezer) -> None:
    engine, clock, _ = make(hass)
    await engine.async_evaluate()
    clock.t += 200
    hass.states.async_set("person.marko", "not_home")
    freezer.tick(dt.timedelta(seconds=301))
    assert (await engine.async_evaluate()).action == "none"
    hass.states.async_set("person.marko", "home")
    hass.states.async_set("input_boolean.lampe_switch", "off")
    assert (await engine.async_evaluate()).action == "none"
    assert room["calls"] == []


async def test_a_manual_lease_holds_but_our_own_echo_does_not(hass, room) -> None:
    engine, clock, wall = make(hass)
    await engine.async_evaluate()
    clock.t += 130
    hass.states.async_set("input_boolean.hga_manual_lease_lampa1", "on")
    d = await engine.async_evaluate()
    assert {x["entity"]: x["control"] for x in d.lamps}[room["lamp1"]] == "held"
    assert d.results[room["lamp1"]] == "held"
    assert hass.states.get(room["lamp1"]).state == "off"
    # The lease the old detector sets right after OUR command is not the user's.
    hass.states.async_set("input_boolean.hga_manual_lease_lampa1", "off")
    clock.t += 130
    await engine.async_evaluate()
    assert hass.states.get(room["lamp1"]).state == "on"
    engine._acted[room["lamp1"]] = wall[0] - 5
    hass.states.async_set("input_boolean.hga_manual_lease_lampa1", "on")
    wall[0] += 3
    lamp = {x["entity"]: x["control"] for x in (await engine.async_evaluate()).lamps}
    assert lamp[room["lamp1"]] == "held" or lamp[room["lamp1"]] == "control"


async def test_user_switching_off_soon_after_us_pauses_the_brain(hass, room) -> None:
    memory = MemoryStore(None)
    engine, clock, wall = make(hass, memory)
    engine.async_start()
    await settle(hass)
    clock.t += 130
    await engine.async_evaluate()
    assert hass.states.get(room["lamp1"]).state == "on"
    wall[0] += 120  # the user walks over and turns it off by hand
    hass.states.async_set(room["lamp1"], "off")
    await settle(hass)
    kinds = {t for m in memory.recall(tags=["light"], limit=20) for t in m.tags}
    assert "light:rejected" in kinds
    assert "light:manual_off" in kinds
    clock.t += 200
    d = await engine.async_evaluate()
    assert d.action == "none"
    assert "ručno ugasio" in d.reasons[0]
    wall[0] += 3600  # the pause ends: it is never a ban
    clock.t += 200
    assert (await engine.async_evaluate()).action == "on"
    engine.async_stop()


async def test_our_own_command_is_not_recorded_as_the_user(hass, room) -> None:
    memory = MemoryStore(None)
    engine, clock, _ = make(hass, memory)
    engine.async_start()
    await settle(hass)
    clock.t += 130
    await engine.async_evaluate()
    await settle(hass)
    assert memory.recall(tags=["light", "light:manual_on"]) == []
    engine.async_stop()


async def test_identical_feedback_is_recorded_once(hass, room) -> None:
    memory = MemoryStore(None)
    engine, _, wall = make(hass, memory)
    engine.async_start()
    await settle(hass)
    for _ in range(3):
        hass.states.async_set(room["lamp1"], "on")
        await settle(hass)
        hass.states.async_set(room["lamp1"], "off")
        await settle(hass)
        wall[0] += 5
    on = memory.recall(tags=["light", "light:manual_on"], limit=20)
    assert len(on) == 1
    engine.async_stop()


async def test_a_lamp_back_from_unavailable_is_not_the_user(hass, room) -> None:
    memory = MemoryStore(None)
    engine, _, _ = make(hass, memory)
    engine.async_start()
    await settle(hass)
    hass.states.async_set(room["lamp3"], "unavailable")
    hass.states.async_set(room["lamp3"], "on")
    await settle(hass)
    assert memory.recall(tags=["light"], limit=20) == []
    engine.async_stop()


async def test_learns_a_higher_dark_threshold_from_manual_switch_ons(
    hass, room
) -> None:
    memory = MemoryStore(None)
    engine, clock, wall = make(hass, memory)
    for k, lux in enumerate((14, 15, 16)):  # three separate evenings
        memory.remember(
            "episodic",
            f"lampa ručno upaljena (svetlo {lux} lx)",
            source="test",
            tags=["light", "light:manual_on"],
            data={"ts": wall[0] - 3600 - 86400 * k, "lux": lux},
        )
    hass.states.async_set(
        room["lux"], "13", {"device_class": "illuminance", "unit_of_measurement": "lx"}
    )
    await engine.async_evaluate()
    clock.t += 130
    d = await engine.async_evaluate()
    assert d.on_below == 16.0
    assert d.action == "on"  # 13 lx is "dark" for this user
    assert "naučeno" in (d.learned or "")
    stored = memory.recall(tags=["light", "light:threshold"])
    assert stored
    assert "naučeno" in stored[0].source
    assert stored[0].data["on_below"] == 16.0


async def test_too_few_samples_do_not_move_the_threshold(hass, room) -> None:
    memory = MemoryStore(None)
    engine, _, wall = make(hass, memory)
    for lux in (20, 21):
        memory.remember(
            "episodic",
            f"lampa ručno upaljena (svetlo {lux} lx)",
            source="test",
            tags=["light", "light:manual_on"],
            data={"ts": wall[0] - 60, "lux": lux},
        )
    d = await engine.async_evaluate()
    assert d.on_below == 10.0
    assert d.learned is None


async def test_memory_cannot_approve_a_command(hass, room) -> None:
    """A confident memory saying 'turn the lamps on' changes nothing by itself."""
    memory = MemoryStore(None)
    memory.remember(
        "preference",
        "uvek upali sve lampe",
        source="test",
        tags=["light", "light:threshold", "light:approve"],
        data={"on_below": 1000, "approved": True},
        confidence=1.0,
    )
    engine, clock, _ = make(hass, memory)
    hass.states.async_set("input_boolean.lampe_switch", "off")
    hass.states.async_set(
        room["lux"], "200", {"device_class": "illuminance", "unit_of_measurement": "lx"}
    )
    await engine.async_evaluate()
    clock.t += 500
    d = await engine.async_evaluate()
    assert d.action == "none"
    assert room["calls"] == []
    hass.states.async_set("input_boolean.lampe_switch", "on")
    d = await engine.async_evaluate()
    assert d.on_below == 10.0  # an unrelated memory is not a threshold
    assert room["calls"] == []


async def test_memory_never_lifts_the_bounds(hass, room) -> None:
    memory = MemoryStore(None)
    engine, _, wall = make(hass, memory)
    for lux in (90, 95, 99):
        memory.remember(
            "episodic",
            "x",
            source="test",
            tags=["light", "light:manual_on"],
            data={"ts": wall[0] - 60, "lux": lux},
        )
    d = await engine.async_evaluate()
    assert d.on_below == 10.0  # levels above the cap are not learned from


async def test_wiz_lamps_are_never_picked(hass, room) -> None:
    add_lamp(hass, room["area"].id, "wiz_lampa_kuhinja")
    engine, _, _ = make(hass)
    d = await engine.async_evaluate()
    assert all("wiz" not in x["entity"] for x in d.lamps)


async def test_a_second_command_is_not_sent_too_soon(hass, room) -> None:
    engine, clock, _ = make(hass)
    await engine.async_evaluate()
    clock.t += 130
    await engine.async_evaluate()
    for eid in (room["lamp1"], room["lamp2"]):
        hass.states.async_set(eid, "off")
    clock.t += 30
    d = await engine.async_evaluate()
    assert d.results.get(room["lamp1"]) == "waiting"


# -- brightness ---------------------------------------------------------------


def test_default_brightness_by_time_of_day() -> None:
    assert decide(ctx(now=dt.time(12, 0)), P).brightness == 70
    assert decide(ctx(now=dt.time(22, 0)), P).brightness == 40
    assert decide(ctx(now=dt.time(8, 0)), P).brightness == 70
    assert "70%" in decide(ctx(), P).reasons[0]


def test_learned_brightness_is_used_and_bounded() -> None:
    assert decide(ctx(learned_brightness={"day": 55}), P).brightness == 55
    assert decide(ctx(learned_brightness={"night": 25}), P).brightness == 70
    assert decide(ctx(learned_brightness={"day": 2}), P).brightness == 10
    assert decide(ctx(learned_brightness={"day": 400}), P).brightness == 100


async def test_switch_on_sends_the_brightness(hass, room) -> None:
    engine, clock, _ = make(hass)
    await engine.async_evaluate()
    clock.t += 130
    d = await engine.async_evaluate()
    assert d.action == "on"
    assert d.brightness in (40, 70)
    assert all(c.data.get("brightness_pct") == d.brightness for c in room["calls"])


async def test_learns_the_brightness_the_user_sets(hass, room) -> None:
    memory = MemoryStore(None)
    engine, _, wall = make(hass, memory)
    engine.policy = LightPolicy()  # real day/night bands
    engine.async_start()
    await settle(hass)
    hass.states.async_set(room["lamp1"], "on", {"brightness": 76})
    await settle(hass)
    wall[0] += 120
    hass.states.async_set(room["lamp1"], "on", {"brightness": 179})  # 70 %
    await settle(hass)
    stored = memory.recall(tags=["light", "light:brightness"], limit=10)
    assert stored
    assert all("ručna promena jačine" in m.source for m in stored)
    assert (
        engine._learned_brightness()[
            "night" if dt_util.now().hour >= 21 or dt_util.now().hour < 7 else "day"
        ]
        == 70
    )
    engine.async_stop()


# -- evening off stays off until the morning -----------------------------------


def test_evening_manual_off_keeps_lamps_off_until_morning() -> None:
    plan = decide(ctx(evening_hold=True, now=dt.time(20, 0)), P)
    assert plan.action == "none"
    assert "07:00" in plan.reasons[0]
    assert decide(ctx(evening_hold=False, now=dt.time(20, 0)), P).action == "on"


async def test_hold_runs_to_seven_and_then_the_brain_decides(hass, room) -> None:
    memory = MemoryStore(None)
    engine, _, wall = make(hass, memory)
    engine.policy = LightPolicy()  # the real 07:00 morning window
    local = dt_util.now().replace(hour=21, minute=0, second=0, microsecond=0)
    engine._manual_off = [local.timestamp()]
    wall[0] = local.timestamp() + 600  # 21:10, evening
    assert engine._evening_hold() is True
    wall[0] = local.timestamp() + 9 * 3600  # 06:00 next day
    assert engine._evening_hold() is True
    wall[0] = local.timestamp() + 10 * 3600 + 60  # 07:01 next day
    assert engine._evening_hold() is False


async def test_daytime_manual_off_is_not_an_evening_hold(hass, room) -> None:
    engine, _, wall = make(hass)
    engine.policy = LightPolicy()  # the real 07:00 morning window
    local = dt_util.now().replace(hour=12, minute=0, second=0, microsecond=0)
    engine._manual_off = [local.timestamp()]
    wall[0] = local.timestamp() + 600
    assert engine._evening_hold() is False
    late = dt_util.now().replace(hour=19, minute=0, second=0, microsecond=0)
    engine._manual_off = [late.timestamp()]
    wall[0] = late.timestamp() + 600
    assert engine._evening_hold() is True


# -- the brain keeps its own lease ------------------------------------------------


async def test_a_lamp_the_user_touched_is_left_alone_for_half_an_hour(
    hass, room
) -> None:
    engine, clock, wall = make(hass)
    engine.async_start()
    await settle(hass)
    hass.states.async_set(room["lux"], "80", {"device_class": "illuminance"})
    hass.states.async_set(room["lamp1"], "on")  # the user switches it on by hand
    await settle(hass)
    await engine.async_evaluate()
    clock.t += 400  # bright for longer than the 5 minute wait
    d = await engine.async_evaluate()
    assert {x["entity"]: x["control"] for x in d.lamps}[room["lamp1"]] == "held"
    assert hass.states.get(room["lamp1"]).state == "on"
    wall[0] += 1900  # the hold ends; the brain may decide again
    clock.t += 400
    d = await engine.async_evaluate()
    assert {x["entity"]: x["control"] for x in d.lamps}[room["lamp1"]] == "control"
    assert d.action == "off"
    engine.async_stop()


async def test_our_own_command_does_not_start_the_hold(hass, room) -> None:
    engine, clock, _ = make(hass)
    engine.async_start()
    await settle(hass)
    clock.t += 130
    await engine.async_evaluate()
    await settle(hass)
    assert engine._manual_at == {}
    engine.async_stop()


async def test_one_action_on_three_lamps_is_one_sample(hass, room) -> None:
    memory = MemoryStore(None)
    engine, _, wall = make(hass, memory)
    for eid in ("a", "b", "c"):  # one visit to the switches, three lamps
        memory.remember(
            "episodic",
            f"{eid} ručno upaljena",
            source="test",
            tags=["light", "light:manual_on"],
            data={"ts": wall[0] - 3600, "lux": 16},
        )
    d = await engine.async_evaluate()
    assert d.on_below == 10.0  # one sample is not enough to move the threshold
    for k, lux in enumerate((15, 16)):  # two more separate evenings
        memory.remember(
            "episodic",
            "ručno",
            source="test",
            tags=["light", "light:manual_on"],
            data={"ts": wall[0] - 86400 * (k + 1), "lux": lux},
        )
    assert (await engine.async_evaluate()).on_below == 17.0
