# ruff: noqa: ARG001, ANN
"""HGA NEW kitchen: four WiZ bulbs run by the brain as one light."""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import MagicMock

import pytest
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED
from homeassistant.core import CoreState, HomeAssistant, ServiceCall
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.hga_new.environment.kitchen import (
    DEFAULT_BULBS,
    KitchenContext,
    KitchenLightEngine,
    KitchenPolicy,
    Look,
    band,
    decide,
)
from custom_components.home_generative_agent.hga_new.environment.lights import AGENT
from custom_components.home_generative_agent.hga_new.gateway import (
    AuditLog,
    ToolGateway,
    ToolPolicy,
)
from custom_components.home_generative_agent.hga_new.runtime import _start_kitchen
from custom_components.home_generative_agent.hga_new.types import (
    AgentIdentity,
    PermissionLevel,
    ToolCall,
)

P = KitchenPolicy()
NOON = dt.time(12, 0)


def ctx(**kw: Any) -> KitchenContext:
    base: dict[str, Any] = {
        "now": NOON,
        "present": True,
        "lux": 80.0,
        "lights_on": False,
        "brightness_pct": None,
        "available": 4,
        "total": 4,
        "owned": True,
    }
    base.update(kw)
    return KitchenContext(**base)


# -- the reasoning, with no Home Assistant ---------------------------------


def test_television_look_holds_in_and_out_of_the_kitchen() -> None:
    for present in (True, False):
        plan = decide(
            ctx(tv=True, present=present, lights_on=True, brightness_pct=30), P
        )
        assert plan.action == "dim"
        assert plan.look == P.tv
    low = decide(ctx(tv=True, lights_on=True, brightness_pct=10), P)
    assert low.action == "none"
    dark = decide(ctx(tv=True, lights_on=False, lux=20.0), P)
    assert dark.action == "on"
    assert dark.look == P.tv
    gone = decide(ctx(tv=True, present=False, lights_on=False, lux=20.0), P)
    assert gone.action == "none"


def test_dark_with_nobody_switches_on_soft_and_with_somebody_bright() -> None:
    soft = decide(ctx(present=False), P)
    assert soft.action == "on"
    assert soft.look == Look(30, 2700)
    bright = decide(ctx(present=True), P)
    assert bright.action == "on"
    assert bright.look == Look(60, 5600)
    assert "prisustvo" in bright.reasons[0] or "prisustvo" in bright.reasons[0]
    for t in (dt.time(19, 0), dt.time(23, 0), dt.time(3, 0)):  # same at any hour
        assert decide(ctx(now=t), P).look == Look(60, 5600)


def test_bands() -> None:
    assert band(dt.time(5, 59), P) == "night"
    assert band(dt.time(6, 0), P) == "day"
    assert band(dt.time(17, 59), P) == "day"
    assert band(dt.time(18, 0), P) == "evening"
    assert band(dt.time(22, 0), P) == "night"


@pytest.mark.parametrize(
    ("kw", "word"),
    [
        ({"lux": 300.0}, "dovoljno svetlo"),
        ({"lux": None}, "očitavanja"),
        ({"available": 0}, "nedostupne"),
        ({"guards_on": ["input_boolean.sleep_mode"]}, "sleep_mode"),
        ({"since_manual_s": 300.0}, "ručna izmena"),
        ({"lights_on": True, "brightness_pct": 60}, "već gori"),
        ({"morning_hold": True}, "do 06:00"),
    ],
)
def test_nothing_happens_and_the_reason_is_given(kw, word) -> None:
    plan = decide(ctx(**kw), P)
    assert plan.action == "none"
    assert word in plan.reasons[0]


def test_a_single_high_reading_does_not_switch_the_lights_off() -> None:
    plan = decide(ctx(lights_on=True, brightness_pct=60, lux=900.0), P)
    assert plan.action == "none"


def test_somebody_coming_in_brightens_and_leaving_goes_back_but_never_off() -> None:
    soft_on = {"lights_on": True, "brightness_pct": 30}
    up = decide(ctx(**soft_on), P)
    assert up.action == "brighten"
    assert up.look == Look(60, 5600)
    gone = {"present": False, "lights_on": True, "brightness_pct": 60}
    assert decide(ctx(**gone, absent_for_s=60.0), P).action == "none"
    dim = decide(ctx(**gone, absent_for_s=130.0), P)
    assert dim.action == "dim"
    assert dim.look == Look(30, 2700)
    for gap in (950.0, 20000.0):  # however long: it never switches off
        assert decide(ctx(**gone, absent_for_s=gap), P).action == "dim"
    already = decide(
        ctx(present=False, lights_on=True, brightness_pct=30, absent_for_s=9999.0), P
    )
    assert already.action == "none"


def test_a_missing_presence_sensor_means_nobody_but_the_light_still_works() -> None:
    plan = decide(ctx(present=None), P)
    assert plan.action == "on"
    assert plan.look == Look(30, 2700)


def test_manual_hold_is_longer_after_repeated_rejections() -> None:
    assert decide(ctx(since_manual_s=2000.0), P).action == "on"
    assert decide(ctx(since_manual_s=2000.0, rejections=3), P).action == "none"
    assert decide(ctx(since_manual_s=8000.0, rejections=3), P).action == "on"


# -- the engine on a test Home Assistant -------------------------------------


class Clock:
    """Monotonic stand-in the tests move by hand."""

    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def kitchen(hass: HomeAssistant):
    calls: list[ServiceCall] = []
    for eid in DEFAULT_BULBS:
        hass.states.async_set(eid, "off")
        hass.states.async_set(
            f"input_boolean.hga_preuzima_light_{eid.split('.', 1)[1]}", "on"
        )
    hass.states.async_set("binary_sensor.k_presence", "on")
    hass.states.async_set("sensor.k_lux", "80")
    for g in ("rezim_odsustva", "sleep_mode", "input_boolean_bioskop_rezim"):
        hass.states.async_set(f"input_boolean.{g}", "off")

    async def turn(call: ServiceCall) -> None:
        calls.append(call)
        for eid in call.data["entity_id"]:
            attrs = {}
            if call.service == "turn_on":
                attrs = {
                    "brightness": round(call.data.get("brightness_pct", 100) * 2.55),
                    "color_temp_kelvin": call.data.get("color_temp_kelvin", 4000),
                }
            hass.states.async_set(
                eid, "on" if call.service == "turn_on" else "off", attrs
            )

    hass.services.async_register("light", "turn_on", turn)
    hass.services.async_register("light", "turn_off", turn)
    return calls


def make(hass, memory=None, *, exempt=True, protect=True):
    audit = AuditLog(None)
    # The house no longer protects the WiZ bulbs by default; the mechanism of
    # protection and exemption is still tested against a policy that does.
    policy = ToolPolicy(protected=("light.wiz_*",) if protect else ())
    gw = ToolGateway(hass, policy, audit, execute=True, verify_timeout_s=0.5)
    if exempt:
        gw.exempt_protected("lights", list(DEFAULT_BULBS))
    clock = Clock()
    wall = [10_000_000.0]
    engine = KitchenLightEngine(
        hass,
        gw,
        audit,
        memory=memory,
        presence="binary_sensor.k_presence",
        lux="sensor.k_lux",
        clock=clock,
        wall=lambda: wall[0],
    )
    return engine, gw, clock, wall


async def test_presence_in_the_dark_switches_all_four_bulbs_as_one(
    hass, kitchen
) -> None:
    engine, _, _, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.action == "on"
    assert len(kitchen) == 1  # one command for the whole group
    assert set(kitchen[0].data["entity_id"]) == set(DEFAULT_BULBS)
    assert kitchen[0].data["brightness_pct"] == 60
    assert kitchen[0].data["color_temp_kelvin"] == 5600
    assert all(hass.states.get(b).state == "on" for b in DEFAULT_BULBS)


async def test_without_the_exemption_the_gateway_still_protects_wiz(
    hass, kitchen
) -> None:
    engine, _, _, _ = make(hass, exempt=False)
    d = await engine.async_evaluate()
    assert kitchen == []
    assert set(d.results.values()) == {"denied"}


async def test_the_exemption_is_exact_and_for_the_lights_agent_only(
    hass, kitchen
) -> None:
    _, gw, _, _ = make(hass)
    other = "light.wiz_rgbw_tunable_zzzzzz"
    hass.states.async_set(other, "off")
    res = await gw.async_execute(AGENT, ToolCall("light", "turn_on", [other]))
    assert res.outcome.value == "denied"
    assert "protected" in res.detail
    iceman = AgentIdentity("iceman", PermissionLevel.CONTROLLED_EXECUTION)
    res = await gw.async_execute(
        iceman, ToolCall("light", "turn_on", [DEFAULT_BULBS[0]])
    )
    assert res.outcome.value == "denied"
    assert "protected" in res.detail


async def test_not_owned_only_recommends(hass, kitchen) -> None:
    hass.states.async_set(
        "input_boolean.hga_preuzima_light_wiz_rgbw_tunable_fa41fc", "off"
    )
    engine, _, _, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.action == "on"
    assert kitchen == []
    assert set(d.results.values()) == {"recommended"}
    assert d.owned is False


async def test_an_absent_kitchen_goes_soft_and_stays_on(hass, kitchen) -> None:
    engine, _, clock, _ = make(hass)
    await engine.async_evaluate()  # on, bright
    for b in DEFAULT_BULBS:
        hass.states.async_set(b, "on", {"brightness": 255})
    hass.states.async_set("binary_sensor.k_presence", "off")
    await hass.async_block_till_done()
    await engine.async_evaluate()  # first look at the empty kitchen starts the count
    clock.t += 130
    d = await engine.async_evaluate()
    assert d.action == "dim"
    assert kitchen[-1].data["brightness_pct"] == 30
    assert kitchen[-1].data["color_temp_kelvin"] == 2700
    clock.t += 5000
    await engine.async_evaluate()
    assert all(c.service == "turn_on" for c in kitchen)  # never turned off


async def test_a_dark_empty_kitchen_is_lit_soft_and_brightens_when_somebody_enters(
    hass, kitchen
) -> None:
    hass.states.async_set("binary_sensor.k_presence", "off")
    hass.states.async_set("sensor.k_lux", "40")
    engine, _, clock, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.action == "on"
    assert (
        kitchen[-1].data["brightness_pct"],
        kitchen[-1].data["color_temp_kelvin"],
    ) == (30, 2700)
    hass.states.async_set("binary_sensor.k_presence", "on")
    clock.t += 120
    d = await engine.async_evaluate()
    assert d.action == "brighten"
    assert (
        kitchen[-1].data["brightness_pct"],
        kitchen[-1].data["color_temp_kelvin"],
    ) == (60, 5600)


async def test_switched_off_by_hand_for_the_night_stays_off_until_morning(
    hass, kitchen
) -> None:
    engine, _, clock, wall = make(hass)
    engine.async_start()
    await hass.async_block_till_done()
    local_23 = dt_util.now().replace(hour=23, minute=0, second=0, microsecond=0)
    wall[0] = local_23.timestamp()
    for b in DEFAULT_BULBS:
        hass.states.async_set(b, "off")
    await hass.async_block_till_done()
    n = len(kitchen)
    wall[0] += 3 * 3600  # 02:00, long after the 30 minute hold
    clock.t += 3 * 3600
    d = await engine.async_evaluate()
    assert d.action == "none"
    assert "do 06:00" in d.reasons[0]
    assert len(kitchen) == n
    wall[0] += 5 * 3600  # 07:00
    d = await engine.async_evaluate()
    assert d.action == "on"
    engine.async_stop()


async def test_a_change_by_hand_is_respected_and_our_own_is_not_the_user(
    hass, kitchen
) -> None:
    engine, _, clock, wall = make(hass)
    engine.async_start()
    await hass.async_block_till_done()
    assert engine._manual_at is None  # our own command is not the user
    wall[0] += 100
    clock.t += 100
    for b in DEFAULT_BULBS:  # the user switches them off (voice or wall)
        hass.states.async_set(b, "off")
    await hass.async_block_till_done()
    assert engine._manual_at is not None
    n = len(kitchen)
    hass.states.async_set("binary_sensor.k_presence", "off")
    hass.states.async_set("binary_sensor.k_presence", "on")
    clock.t += 200
    d = await engine.async_evaluate()
    assert d.action == "none"
    assert "ručna izmena" in d.reasons[0]
    assert len(kitchen) == n
    engine.async_stop()


async def test_back_from_unavailable_is_not_the_user(hass, kitchen) -> None:
    engine, _, _, _ = make(hass)
    engine.async_start()
    await hass.async_block_till_done()
    hass.states.async_set(DEFAULT_BULBS[0], "unavailable")
    hass.states.async_set(DEFAULT_BULBS[0], "off")
    await hass.async_block_till_done()
    assert engine._manual_at is None
    engine.async_stop()


async def test_guards_keep_the_brain_out(hass, kitchen) -> None:
    hass.states.async_set("input_boolean.sleep_mode", "on")
    engine, _, _, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.action == "none"
    assert kitchen == []


async def test_learns_the_look_the_user_sets_inside_bounds(hass, kitchen) -> None:
    engine, _, _, wall = make(hass)
    engine._manual_looks.append((wall[0] - 10, "day", 5, 9000))
    look = engine._learned()["day"]
    assert look.brightness == 10  # never below the minimum
    assert look.kelvin == 6500  # never above the bulb's range


async def test_starts_after_home_assistant_is_up_when_the_bulbs_load_late(
    hass, kitchen
) -> None:
    for b in DEFAULT_BULBS:
        hass.states.async_remove(b)
    rt = MagicMock()
    rt.kitchen = None
    rt.gateway = make(hass)[1]
    rt.audit = AuditLog(None)
    rt.memory = None
    entry = MagicMock()
    hass.set_state(CoreState.starting)
    _start_kitchen(hass, entry, rt, {})
    assert rt.kitchen is None  # bulbs not there yet, HA still starting
    for b in DEFAULT_BULBS:
        hass.states.async_set(b, "off")
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STARTED)
    await hass.async_block_till_done()
    assert rt.kitchen is not None
    rt.kitchen.async_stop()
    hass.set_state(CoreState.running)


async def test_walking_in_brightens_at_once_without_waiting_for_the_timer(
    hass, kitchen
) -> None:
    hass.states.async_set("binary_sensor.k_presence", "off")
    engine, _, clock, _ = make(hass)
    engine.async_start()
    await hass.async_block_till_done()  # first look: dark and empty -> soft
    assert kitchen[-1].data["brightness_pct"] == 30
    clock.t += 120
    hass.states.async_set("binary_sensor.k_presence", "on")  # somebody walks in
    await hass.async_block_till_done()  # no timer tick in between
    assert kitchen[-1].data["brightness_pct"] == 60
    assert kitchen[-1].data["color_temp_kelvin"] == 5600
    engine.async_stop()


@pytest.mark.parametrize("present", [True, False])
def test_lasting_daylight_switches_the_lights_off(present) -> None:
    lit = {"lights_on": True, "brightness_pct": 30, "present": present, "lux": 400.0}
    assert decide(ctx(**lit, bright_for_s=130.0), P).action == "off"
    assert decide(ctx(**lit, bright_for_s=60.0), P).action != "off"
    for t in (dt.time(6, 30), dt.time(18, 0), dt.time(23, 0)):
        assert decide(ctx(**lit, now=t, bright_for_s=130.0), P).action != "off"
    held = decide(ctx(**lit, bright_for_s=130.0, since_manual_s=60.0), P)
    assert held.action == "none"


async def test_the_engine_waits_out_spikes_and_counts_its_own_light(
    hass, kitchen, monkeypatch
) -> None:
    monkeypatch.setattr(
        dt_util, "now", lambda: dt.datetime(2026, 12, 14, 10, 0, tzinfo=dt.UTC)
    )
    engine, _, clock, _ = make(hass)
    await engine.async_evaluate()  # dark: on at 60 %
    hass.states.async_set("sensor.k_lux", "300")  # mostly the bulbs themselves
    for _ in range(2):
        clock.t += 200.0
        assert (await engine.async_evaluate()).action != "off"
    hass.states.async_set("sensor.k_lux", "500")
    clock.t += 30.0
    assert (await engine.async_evaluate()).action != "off"
    hass.states.async_set("sensor.k_lux", "300")  # it was a spike
    clock.t += 200.0
    assert (await engine.async_evaluate()).action != "off"
    hass.states.async_set("sensor.k_lux", "500")
    await engine.async_evaluate()
    clock.t += 130.0
    d = await engine.async_evaluate()
    assert d.action == "off"
    assert kitchen[-1].service == "turn_off"
    hass.states.async_set("sensor.k_lux", "200")  # daylight alone: stays off
    clock.t += 200.0
    assert (await engine.async_evaluate()).action == "none"


# -- a mood: bright while somebody is in, the mood's scene when nobody is ---


async def test_a_mood_gives_the_bright_look_to_somebody_and_the_scene_back(
    hass, kitchen
) -> None:
    hass.states.async_set("binary_sensor.k_presence", "off")
    engine, _, clock, _ = make(hass)
    engine.hold_scene(21600)
    engine.set_mood_scene(
        {"on": True, "data": {"brightness_pct": 25, "color_temp_kelvin": 2200}}
    )
    await hass.async_block_till_done()
    assert kitchen == []  # the mood has just set it: nothing to repeat
    hass.states.async_set("binary_sensor.k_presence", "on")
    engine._absent_since = None
    d = await engine.async_evaluate()
    assert d.action == "mood_bright"
    assert kitchen[-1].data["brightness_pct"] == 60
    assert kitchen[-1].data["color_temp_kelvin"] == 5600
    clock.t += 120
    await engine.async_evaluate()
    assert len(kitchen) == 1  # still there, nothing new to say
    hass.states.async_set("binary_sensor.k_presence", "off")
    engine._absent_since = clock.t
    clock.t += 30
    assert (await engine.async_evaluate()).action == "none"  # not a minute yet
    clock.t += 60
    d = await engine.async_evaluate()
    assert d.action == "mood_scene"
    assert kitchen[-1].data["brightness_pct"] == 25
    assert kitchen[-1].data["color_temp_kelvin"] == 2200


async def test_a_mood_scene_that_was_off_turns_the_kitchen_off_again(
    hass, kitchen
) -> None:
    hass.states.async_set("binary_sensor.k_presence", "on")
    engine, _, clock, _ = make(hass)
    engine.hold_scene(21600)
    engine.set_mood_scene({"on": False, "data": {}})
    await hass.async_block_till_done()  # somebody is already in: bright at once
    assert kitchen[-1].data["brightness_pct"] == 60
    hass.states.async_set("binary_sensor.k_presence", "off")
    engine._absent_since = clock.t
    clock.t += 100
    d = await engine.async_evaluate()
    assert d.action == "mood_scene"
    assert kitchen[-1].service == "turn_off"


async def test_ending_the_mood_gives_the_kitchen_its_usual_rules(hass, kitchen) -> None:
    engine, *_ = make(hass)
    engine.hold_scene(21600)
    engine.set_mood_scene({"on": True, "data": {}})
    engine.release_scene()
    assert engine._mood_scene is None
    assert engine._mood_shown is None


async def test_a_guard_keeps_the_mood_from_changing_the_kitchen(hass, kitchen) -> None:
    hass.states.async_set("input_boolean.sleep_mode", "on")
    engine, *_ = make(hass)
    engine.hold_scene(21600)
    engine.set_mood_scene({"on": True, "data": {}})
    d = await engine.async_evaluate()
    assert d.action == "none"
    assert kitchen == []
