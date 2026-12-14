# ruff: noqa: S101, ARG001, ARG005, ANN, E501
"""HGA NEW picture light: on at dusk, off at midnight, run by the brain."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any

import pytest
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.hga_new.environment.picture_light import (
    PictureContext,
    PictureLightEngine,
    PicturePolicy,
    decide,
)
from custom_components.home_generative_agent.hga_new.gateway import (
    AuditLog,
    ToolGateway,
    ToolPolicy,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, ServiceCall

P = PicturePolicy()
LIGHT = "light.svetlo_slika"


def ctx(**kw: Any) -> PictureContext:
    base: dict[str, Any] = {
        "now": dt.time(18, 0),
        "state": "off",
        "home": True,
        "sunset_window": True,
    }
    base.update(kw)
    return PictureContext(**base)


def test_switches_on_from_one_hour_before_sunset_when_home() -> None:
    assert decide(ctx(), P).action == "on"
    assert decide(ctx(sunset_window=False), P).action == "none"
    assert decide(ctx(home=False), P).action == "none"


def test_a_dark_living_room_switches_it_on_before_sunset() -> None:
    dark = ctx(sunset_window=False, lux=8.0, dark_for_s=130.0)
    plan = decide(dark, P)
    assert plan.action == "on"
    assert "mrak" in plan.reasons[0]
    assert (
        decide(ctx(sunset_window=False, lux=8.0, dark_for_s=30.0), P).action == "none"
    )
    assert (
        decide(ctx(sunset_window=False, lux=25.0, dark_for_s=500.0), P).action == "none"
    )


def test_off_after_midnight_and_never_on_at_night() -> None:
    assert decide(ctx(now=dt.time(0, 0), state="on"), P).action == "off"
    assert decide(ctx(now=dt.time(3, 0), state="on"), P).action == "off"
    assert decide(ctx(now=dt.time(3, 0), state="off"), P).action == "none"
    assert decide(ctx(now=dt.time(23, 59), state="on"), P).action == "none"


def test_a_hand_switch_off_in_the_evening_holds_until_morning() -> None:
    plan = decide(ctx(off_for_the_evening=True, since_manual_s=7200.0), P)
    assert plan.action == "none"
    assert "do jutra" in plan.reasons[0]


def test_manual_changes_are_left_alone_for_half_an_hour_or_the_night() -> None:
    assert decide(ctx(since_manual_s=300.0), P).action == "none"
    assert decide(ctx(since_manual_s=4000.0), P).action == "on"
    # lit by hand at 00:30: stays lit until 07:00, the midnight rule does not fight
    plan = decide(
        ctx(now=dt.time(3, 0), state="on", since_manual_s=9000.0, manual_at_night=True),
        P,
    )
    assert plan.action == "none"


def test_guards_and_unavailable_light_keep_the_brain_out() -> None:
    assert decide(ctx(state=None), P).action == "none"
    assert decide(ctx(guards_on=["input_boolean.sleep_mode"]), P).action == "none"


# -- the engine on a test Home Assistant -------------------------------------


@pytest.fixture
def calls(hass: HomeAssistant):
    out: list[ServiceCall] = []
    hass.states.async_set(LIGHT, "off")
    hass.states.async_set("input_boolean.hga_preuzima_light_svetlo_slika", "on")
    hass.states.async_set("sensor.echo_lux", "5")

    async def turn(call: ServiceCall) -> None:
        out.append(call)
        for eid in call.data["entity_id"]:
            hass.states.async_set(eid, "on" if call.service == "turn_on" else "off")

    hass.services.async_register("light", "turn_on", turn)
    hass.services.async_register("light", "turn_off", turn)
    return out


_REAL_NOW = dt_util.now


def at_19(monkeypatch) -> None:
    monkeypatch.setattr(
        "custom_components.home_generative_agent.hga_new.environment.picture_light.dt_util.now",
        lambda *a, **k: _REAL_NOW().replace(hour=19, minute=0),
    )


def make(hass):
    audit = AuditLog(None)
    gw = ToolGateway(hass, ToolPolicy(), audit, execute=True, verify_timeout_s=0.5)
    clock = [1000.0]
    wall = [dt_util.now().replace(hour=19, minute=0, second=0).timestamp()]
    engine = PictureLightEngine(
        hass,
        gw,
        audit,
        lux="sensor.echo_lux",
        clock=lambda: clock[0],
        wall=lambda: wall[0],
    )
    return engine, clock, wall


async def test_dusk_switches_the_picture_light_on_through_the_gateway(
    hass, calls, monkeypatch
) -> None:
    engine, _, _ = make(hass)
    monkeypatch.setattr(engine, "_sunset_window", lambda: True)
    at_19(monkeypatch)
    d = await engine.async_evaluate()
    assert d.action == "on"
    assert calls[-1].service == "turn_on"
    assert calls[-1].data["entity_id"] == [LIGHT]
    assert d.results[LIGHT] in ("verified", "executed")


async def test_without_ownership_it_only_recommends(hass, calls, monkeypatch) -> None:
    hass.states.async_set("input_boolean.hga_preuzima_light_svetlo_slika", "off")
    engine, _, _ = make(hass)
    monkeypatch.setattr(engine, "_sunset_window", lambda: True)
    at_19(monkeypatch)
    d = await engine.async_evaluate()
    assert d.action == "on"
    assert calls == []
    assert d.results[LIGHT] == "recommended"


async def test_a_hand_switch_off_is_remembered_for_the_evening(
    hass, calls, monkeypatch
) -> None:
    engine, _, wall = make(hass)
    monkeypatch.setattr(engine, "_sunset_window", lambda: True)
    engine._manual_off_at = wall[0] - 3 * 3600  # off by hand at 16:00?
    monkeypatch.setattr(engine, "_off_for_the_evening", lambda: True)
    d = await engine.async_evaluate()
    assert d.action == "none"
    assert calls == []


async def test_it_starts_on_a_real_home_assistant_and_sees_a_hand_switch(
    hass, calls
) -> None:
    engine, _, _ = make(hass)
    engine.async_start()  # raised: the event filter must be a callback
    await hass.async_block_till_done()
    engine._acted_at = None  # whatever the clock, a hand is not our own command
    hass.states.async_set(LIGHT, "off")
    await hass.async_block_till_done()
    hass.states.async_set(LIGHT, "on")
    await hass.async_block_till_done()
    assert engine._manual_at is not None
    engine.async_stop()


def test_daylight_switches_it_off_only_before_the_evening() -> None:
    lit = {"state": "on", "now": dt.time(10, 0), "lux": 60.0, "sunset_window": False}
    assert decide(ctx(**lit, bright_for_s=310.0), P).action == "off"
    assert decide(ctx(**lit, bright_for_s=200.0), P).action == "none"
    held = decide(ctx(**lit, bright_for_s=310.0, since_manual_s=60.0), P)
    assert held.action == "none"
    evening = {**lit, "sunset_window": True}
    assert decide(ctx(**evening, bright_for_s=310.0), P).action == "none"


async def test_the_engine_switches_off_after_five_bright_minutes(
    hass, calls, monkeypatch
) -> None:
    hass.states.async_set(LIGHT, "on")
    hass.states.async_set("sensor.echo_lux", "60")
    engine, clock, _ = make(hass)
    monkeypatch.setattr(engine, "_sunset_window", lambda: False)
    at_19(monkeypatch)
    assert (await engine.async_evaluate()).action == "none"
    clock[0] += 200.0
    hass.states.async_set("sensor.echo_lux", "30")  # a cloud: start over
    await engine.async_evaluate()
    hass.states.async_set("sensor.echo_lux", "60")
    await engine.async_evaluate()
    clock[0] += 200.0
    assert (await engine.async_evaluate()).action == "none"
    clock[0] += 101.0
    assert (await engine.async_evaluate()).action == "off"
    assert calls[-1].service == "turn_off"
