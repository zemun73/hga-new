# ruff: noqa: S101, ANN, E501
"""HGA NEW hallway light: on with presence, off two minutes after it."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, Any

import pytest
from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.hga_new.environment.hallway import (
    HallwayContext,
    HallwayLightEngine,
    HallwayPolicy,
    decide,
)
from custom_components.home_generative_agent.hga_new.environment.lights import (
    BUDGET_POOL,
    BUDGET_POOL_LIMIT,
)
from custom_components.home_generative_agent.hga_new.gateway import (
    AuditLog,
    ToolGateway,
    ToolPolicy,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, ServiceCall

P = HallwayPolicy()
LIGHT = "light.hodnik_svetlo"
SENSOR = "binary_sensor.senzor_prisutnosti_occupancy"
OWNER = "input_boolean.hga_preuzima_light_hodnik_svetlo"


def ctx(**kw: Any) -> HallwayContext:
    base: dict[str, Any] = {"state": "off", "presence": "on", "absent_for_s": 0.0}
    base.update(kw)
    return HallwayContext(**base)


def test_presence_switches_the_light_on() -> None:
    plan = decide(ctx(), P)
    assert plan.action == "on"
    assert decide(ctx(present_for_s=300.0), P).action == "none"
    assert decide(ctx(state="on"), P).action == "none"


def test_it_goes_off_only_two_minutes_after_the_presence_is_gone() -> None:
    def gone(seconds: float) -> HallwayContext:
        return ctx(state="on", presence="off", absent_for_s=seconds)

    assert decide(gone(119.0), P).action == "none"
    assert decide(gone(120.0), P).action == "off"
    assert "90 s" in decide(gone(30.0), P).reasons[0]


def test_no_other_condition_matters_and_missing_data_means_hands_off() -> None:
    assert decide(ctx(state=None), P).action == "none"
    assert decide(ctx(presence=None), P).action == "none"
    assert (
        decide(ctx(state="off", presence="off", absent_for_s=999.0), P).action == "none"
    )


@pytest.fixture
def calls(hass: HomeAssistant):
    out: list[ServiceCall] = []
    hass.states.async_set(LIGHT, "off")
    hass.states.async_set(SENSOR, "on")
    hass.states.async_set(OWNER, "on")

    async def turn(call: ServiceCall) -> None:
        out.append(call)
        for eid in call.data["entity_id"]:
            hass.states.async_set(eid, "on" if call.service == "turn_on" else "off")

    hass.services.async_register("light", "turn_on", turn)
    hass.services.async_register("light", "turn_off", turn)
    return out


def make(hass, now=None):
    audit = AuditLog(None)
    gw = ToolGateway(hass, ToolPolicy(), audit, execute=True, verify_timeout_s=0.5)
    clock = {"now": now or dt_util.utcnow()}
    engine = HallwayLightEngine(hass, gw, audit, utcnow=lambda: clock["now"])
    return engine, clock


async def test_presence_switches_it_on_through_the_gateway(hass, calls) -> None:
    engine, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.action == "on"
    assert calls[-1].service == "turn_on"
    assert calls[-1].data["entity_id"] == [LIGHT]
    assert d.results[LIGHT] in ("verified", "executed")


async def test_it_switches_off_after_two_minutes_without_presence(hass, calls) -> None:
    engine, clock = make(hass)
    await engine.async_evaluate()  # on
    hass.states.async_set(SENSOR, "off")
    clock["now"] = dt_util.utcnow() + timedelta(seconds=60)
    d = await engine.async_evaluate()
    assert d.action == "none"
    assert calls[-1].service == "turn_on"
    clock["now"] = dt_util.utcnow() + timedelta(seconds=130)
    d = await engine.async_evaluate()
    assert d.action == "off"
    assert calls[-1].service == "turn_off"


async def test_without_ownership_it_only_recommends(hass, calls) -> None:
    hass.states.async_set(OWNER, "off")
    engine, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.action == "on"
    assert calls == []
    assert d.results[LIGHT] == "recommended"


async def test_the_lease_flag_does_not_hold_the_brain_off(hass, calls) -> None:
    hass.states.async_set("input_boolean.hga_manual_lease_hodnik_svetlo", "on")
    engine, _ = make(hass)
    d = await engine.async_evaluate()
    assert d.action == "on"
    assert calls[-1].service == "turn_on"


async def test_it_can_switch_off_although_its_own_switch_on_set_the_lease(
    hass, calls
) -> None:
    engine, clock = make(hass)
    await engine.async_evaluate()  # on
    hass.states.async_set("input_boolean.hga_manual_lease_hodnik_svetlo", "on")
    hass.states.async_set(SENSOR, "off")
    clock["now"] = dt_util.utcnow() + timedelta(seconds=130)
    d = await engine.async_evaluate()
    assert d.action == "off"
    assert calls[-1].service == "turn_off"


async def test_a_light_switched_off_by_hand_is_not_forced_on_again(hass, calls) -> None:
    engine, clock = make(hass)  # presence has been on for a while
    clock["now"] = dt_util.utcnow() + timedelta(seconds=300)
    d = await engine.async_evaluate()
    assert d.action == "none"
    assert calls == []


async def test_it_starts_on_a_real_home_assistant_and_reacts_to_the_sensor(
    hass, calls
) -> None:
    hass.states.async_set(SENSOR, "off")
    engine, _ = make(hass)
    engine.async_start()
    await hass.async_block_till_done()
    hass.states.async_set(SENSOR, "on")
    await hass.async_block_till_done()
    assert calls
    assert calls[-1].service == "turn_on"
    engine.async_stop()


async def test_a_used_up_shared_budget_does_not_keep_the_hallway_dark(
    hass, calls
) -> None:
    audit = AuditLog(None)
    gw = ToolGateway(
        hass,
        ToolPolicy(),
        audit,
        execute=True,
        verify_timeout_s=0.5,
        max_actions_per_hour=0,
        pool_limits={BUDGET_POOL: BUDGET_POOL_LIMIT},
    )
    engine = HallwayLightEngine(hass, gw, audit)
    d = await engine.async_evaluate()
    assert d.results[LIGHT] in ("verified", "executed")
    assert calls[-1].service == "turn_on"
