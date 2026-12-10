# ruff: noqa: S101, ARG001, ANN
"""HGA NEW kitchen: four WiZ bulbs run by the brain as one light."""

from __future__ import annotations

import datetime as dt
from typing import Any
from unittest.mock import MagicMock

import pytest
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED
from homeassistant.core import CoreState, HomeAssistant, ServiceCall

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


def test_presence_and_dark_turn_on_with_the_look_of_the_time_of_day() -> None:
    plan = decide(ctx(), P)
    assert plan.action == "on"
    assert plan.look == Look(60, 5600)
    assert "prisustvo" in plan.reasons[0]
    assert decide(ctx(now=dt.time(19, 0)), P).look == Look(50, 4000)
    assert decide(ctx(now=dt.time(23, 0)), P).look == Look(30, 3200)
    assert decide(ctx(now=dt.time(3, 0)), P).look == Look(30, 3200)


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
        ({"present": None}, "nedostupan"),
        ({"available": 0}, "nedostupne"),
        ({"guards_on": ["input_boolean.sleep_mode"]}, "sleep_mode"),
        ({"since_manual_s": 300.0}, "ručna izmena"),
        ({"lights_on": True, "brightness_pct": 60}, "već gori"),
        ({"present": False}, "ugašeno"),
    ],
)
def test_nothing_happens_and_the_reason_is_given(kw, word) -> None:
    plan = decide(ctx(**kw), P)
    assert plan.action == "none"
    assert word in plan.reasons[0]


def test_lux_never_switches_the_lights_off() -> None:
    # the bulbs raise the reading themselves, so a high lux with presence is no reason
    plan = decide(ctx(lights_on=True, brightness_pct=60, lux=900.0), P)
    assert plan.action == "none"


def test_leaving_dims_then_switches_off() -> None:
    gone = {"present": False, "lights_on": True, "brightness_pct": 60}
    assert decide(ctx(**gone, absent_for_s=60.0), P).action == "none"
    dim = decide(ctx(**gone, absent_for_s=130.0), P)
    assert dim.action == "dim"
    assert dim.look == P.away
    assert decide(ctx(**gone, absent_for_s=950.0), P).action == "off"
    already = decide(
        ctx(present=False, lights_on=True, brightness_pct=30, absent_for_s=300.0), P
    )
    assert already.action == "none"


def test_manual_hold_is_longer_after_repeated_rejections() -> None:
    assert decide(ctx(since_manual_s=2000.0), P).action == "on"
    assert decide(ctx(since_manual_s=2000.0, rejections=3), P).action == "none"
    assert decide(ctx(since_manual_s=8000.0, rejections=3), P).action == "on"


def test_learned_look_replaces_the_default_for_that_band() -> None:
    plan = decide(ctx(learned={"day": Look(80, 4500)}), P)
    assert plan.look == Look(80, 4500)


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
    policy = ToolPolicy() if protect else ToolPolicy(protected=())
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
    assert kitchen[0].data["brightness_pct"] in (60, 50, 30)
    assert kitchen[0].data["color_temp_kelvin"] in (5600, 4000, 3200)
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


async def test_an_absent_kitchen_dims_then_switches_off(hass, kitchen) -> None:
    engine, _, clock, _ = make(hass)
    await engine.async_evaluate()  # on
    for b in DEFAULT_BULBS:  # bright, whatever the time of day the test runs at
        hass.states.async_set(b, "on", {"brightness": 255})
    hass.states.async_set("binary_sensor.k_presence", "off")
    await hass.async_block_till_done()
    await engine.async_evaluate()  # first look at the empty kitchen starts the count
    clock.t += 130
    d = await engine.async_evaluate()
    assert d.action == "dim"
    assert kitchen[-1].data["brightness_pct"] == 30
    clock.t += 900
    d = await engine.async_evaluate()
    assert d.action == "off"
    assert kitchen[-1].service == "turn_off"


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
