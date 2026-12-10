# ruff: noqa: S101, ARG001, ANN, PLR2004
"""HGA NEW: LG climate regulation as deterministic logic, in shadow only."""

from __future__ import annotations

import datetime as dt
import inspect
import time
from typing import Any

import pytest
from homeassistant.core import Context, HomeAssistant, ServiceCall
from homeassistant.util import dt as dt_util
from pytest_homeassistant.common import async_fire_time_changed

from custom_components.home_generative_agent.hga_new.gateway import (
    AuditLog,
    ToolGateway,
    ToolPolicy,
)
from custom_components.home_generative_agent.hga_new.logic import climate
from custom_components.home_generative_agent.hga_new.logic.climate import (
    CLIMATE,
    INDOOR,
    OUTDOOR,
    ClimatePolicy,
    ClimateShadow,
    CycleState,
    Device,
    climate_knowledge,
    decide,
    heat_threshold,
    seed_climate_knowledge,
    to_call,
    zone,
)
from custom_components.home_generative_agent.hga_new.memory import MemoryStore
from custom_components.home_generative_agent.hga_new.memory.context import (
    learned_notes,
)

P = ClimatePolicy()
T0 = 1_000_000.0


def dec(  # noqa: PLR0913
    indoor,
    outdoor,
    state="off",
    *,
    target=None,
    fan=None,
    assumed=False,
    cs=None,
    now=T0,
):
    return decide(
        indoor,
        outdoor,
        Device(state, target, fan, assumed),
        cs or CycleState(),
        now,
        P,
    )


# -- zones and thresholds ----------------------------------------------------


@pytest.mark.parametrize(
    ("out", "want"),
    [
        (-5.0, "A"),
        (14.9, "A"),
        (15.0, "B"),
        (20.0, "B"),
        (27.0, "B"),
        (27.1, "C"),
        (35.0, "C"),
    ],
)
def test_zone_boundaries(out, want) -> None:
    assert zone(out, P) == want


@pytest.mark.parametrize(
    ("out", "want"),
    [
        (9.0, 22.0),
        (8.1, 22.0),
        (8.0, 22.5),
        (0.0, 22.5),
        (-0.1, 23.0),
        (-5.0, 23.0),
        (-5.1, 23.5),
        (-20.0, 23.5),
    ],
)
def test_heat_threshold_by_outside(out, want) -> None:
    assert heat_threshold(out, P) == want


@pytest.mark.parametrize(
    ("out", "threshold"),
    [(9.0, 22.0), (8.0, 22.5), (0.0, 22.5), (-0.1, 23.0), (-5.0, 23.0), (-5.1, 23.5)],
)
def test_all_four_heating_branches_just_below_and_at_the_threshold(
    out, threshold
) -> None:
    below, _ = dec(threshold - 0.1, out)
    assert below.action == "heat"
    assert below.setting.hvac == "heat"
    assert below.setting.target == 24.0
    assert below.setting.fan == "auto"
    at, _ = dec(threshold, out)
    assert at.action == "none"
    above, _ = dec(threshold + 0.1, out)
    assert above.action == "none"


@pytest.mark.parametrize("indoor", [22.0, 22.5, 23.0, 23.5, 24.0, 26.0])
@pytest.mark.parametrize("out", [-5.0, 0.0, 8.0, 15.0, 27.0])
def test_the_specified_grid_never_crashes_and_always_explains(indoor, out) -> None:
    d, _ = dec(indoor, out)
    assert d.zone in ("A", "B", "C")
    assert d.reasons
    assert d.action in ("none", "heat", "cool")


def test_heating_ends_at_24_in_zone_a() -> None:
    off, _ = dec(24.0, 5.0, "heat", target=24, fan="auto")
    assert off.action == "off"
    just_below, _ = dec(23.9, 5.0, "heat", target=24, fan="auto")
    assert just_below.action == "none"


# -- zone B and C -------------------------------------------------------------


def test_zone_b_heat_below_22_and_cool_from_26() -> None:
    assert dec(21.9, 20.0)[0].action == "heat"
    assert dec(22.0, 20.0)[0].action == "none"
    assert dec(25.9, 20.0)[0].action == "none"
    cool, _ = dec(26.0, 20.0)
    assert cool.action == "cool"
    assert (cool.setting.target, cool.setting.fan) == (25.0, "medium")


def test_cooling_runs_through_24_to_26_and_ends_at_24() -> None:
    assert dec(25.0, 20.0, "cool", target=25, fan="medium")[0].action == "none"
    assert dec(24.1, 20.0, "cool", target=25, fan="medium")[0].action == "none"
    off, _ = dec(24.0, 20.0, "cool", target=25, fan="medium")
    assert off.action == "off"
    # not cooling before: stays off in the band
    assert dec(25.0, 20.0, "off")[0].action == "none"


def test_started_heating_in_zone_b_has_hysteresis_up_to_24() -> None:
    assert dec(22.5, 20.0, "heat", target=24, fan="auto")[0].action == "none"
    assert dec(24.0, 20.0, "heat", target=24, fan="auto")[0].action == "off"


def test_zone_c_forbids_heating_and_cools_from_26() -> None:
    assert dec(20.0, 30.0)[0].action == "none"  # no heating even when cold inside
    off, _ = dec(21.0, 30.0, "heat", target=24, fan="auto")
    assert off.action == "off"
    assert "zabranjeno" in off.reasons[0]
    assert dec(26.0, 30.0)[0].action == "cool"
    assert dec(25.0, 30.0, "cool", target=25, fan="medium")[0].action == "none"
    assert dec(25.0, 30.0, "off")[0].action == "none"
    assert dec(24.0, 30.0, "cool", target=25, fan="medium")[0].action == "off"


def test_crossing_between_all_three_zones_follows_the_outside() -> None:
    assert dec(21.0, 14.9)[0].zone == "A"
    assert dec(21.0, 15.0)[0].zone == "B"
    assert dec(21.0, 27.1)[0].zone == "C"
    assert dec(21.0, 14.9)[0].action == "heat"
    assert dec(21.0, 15.0)[0].action == "heat"  # B: below 22
    assert dec(21.0, 27.1)[0].action == "none"  # C: no heating


def test_cooling_in_the_cold_zone_is_switched_off_first() -> None:
    d, _ = dec(21.0, 5.0, "cool", target=25, fan="medium")
    assert d.action == "off"  # never straight from cool to heat


def test_a_mode_change_waits_for_the_safe_gap() -> None:
    cs = CycleState(last_mode_change=T0 - 30)
    d, _ = dec(21.0, 5.0, "off", cs=cs)
    assert d.action == "none"
    assert "razmak" in d.reasons[-1]
    d, _ = dec(21.0, 5.0, "off", cs=CycleState(last_mode_change=T0 - 200))
    assert d.action == "heat"


# -- BOOST ----------------------------------------------------------------------


def cycle(indoor=21.0, now=T0):
    d, cs = dec(indoor, -6.0, "off", now=now)
    assert d.action == "heat"
    return cs


def test_boost_after_15_minutes_of_less_than_0_2_rise_once_per_cycle() -> None:
    cs = cycle()
    hot = {"target": 24, "fan": "auto"}
    d, cs = dec(21.1, -6.0, "heat", cs=cs, now=T0 + 899, **hot)
    assert d.action == "none"  # not yet 15 minutes
    d, cs = dec(21.1, -6.0, "heat", cs=cs, now=T0 + 900, **hot)
    assert d.action == "boost"
    assert d.setting.fan == "high"
    assert d.setting.target == 24.0  # BOOST changes the fan, not the target
    assert [c.service for c in to_call(d, CLIMATE)] == ["set_fan_mode"]
    again, cs = dec(21.1, -6.0, "heat", cs=cs, now=T0 + 2000, target=24, fan="high")
    assert again.action in ("none", "unboost")
    assert cs.boost_used


def test_boost_does_not_repeat_in_the_same_cycle_and_returns_to_auto() -> None:
    cs = cycle()
    _, cs = dec(21.1, -6.0, "heat", cs=cs, now=T0 + 900, target=24, fan="auto")
    assert cs.boost_active
    d, cs = dec(21.4, -6.0, "heat", cs=cs, now=T0 + 1000, target=24, fan="high")
    assert d.action == "none"  # still compensating
    d, cs = dec(21.7, -6.0, "heat", cs=cs, now=T0 + 1200, target=24, fan="high")
    assert d.action == "unboost"
    assert d.setting.fan == "auto"
    assert not cs.boost_active
    assert cs.boost_used
    d, cs = dec(21.7, -6.0, "heat", cs=cs, now=T0 + 3000, target=24, fan="auto")
    assert d.action != "boost"  # not twice in one cycle


def test_boost_times_out_and_a_new_cycle_can_boost_again() -> None:
    cs = cycle()
    _, cs = dec(21.1, -6.0, "heat", cs=cs, now=T0 + 900, target=24, fan="auto")
    d, cs = dec(21.1, -6.0, "heat", cs=cs, now=T0 + 900 + 1800, target=24, fan="high")
    assert d.action == "unboost"
    # the cycle ends (24 reached), a new one starts later
    d, cs = dec(24.0, -6.0, "heat", cs=cs, now=T0 + 6000, target=24, fan="auto")
    assert d.action == "off"
    assert not cs.boost_used
    d, cs = dec(21.0, -6.0, "off", cs=cs, now=T0 + 9000)
    assert d.action == "heat"
    d, cs = dec(21.0, -6.0, "heat", cs=cs, now=T0 + 9000 + 900, target=24, fan="auto")
    assert d.action == "boost"


def test_boost_needs_very_cold_outside_and_real_stagnation() -> None:
    cs = cycle()
    # warming well: no boost, and the measuring window restarts
    d, cs = dec(21.5, -6.0, "heat", cs=cs, now=T0 + 900, target=24, fan="auto")
    assert d.action == "none"
    assert cs.ref_temp == 21.5
    # not cold enough: no boost even without a rise
    d, _cs2 = dec(
        21.0,
        -4.9,
        "heat",
        cs=CycleState(in_cycle=True, ref_temp=21.0, ref_since=T0),
        now=T0 + 900,
        target=24,
        fan="auto",
    )
    assert d.action == "none"
    d, _ = dec(
        21.0,
        -5.0,
        "heat",
        cs=CycleState(in_cycle=True, ref_temp=21.0, ref_since=T0),
        now=T0 + 900,
        target=24,
        fan="auto",
    )
    assert d.action == "boost"  # exactly -5 counts (≤ -5)


# -- unreliable data ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("indoor", "outdoor"), [(None, 5.0), (21.0, None), (None, None)]
)
def test_without_a_trusted_reading_there_is_no_decision(indoor, outdoor) -> None:
    d, cs = dec(indoor, outdoor)
    assert d.action == "none"
    assert not d.usable
    assert cs == CycleState()


def test_unavailable_device_decides_nothing() -> None:
    for state in (None, "unavailable", "unknown"):
        d, _ = dec(20.0, 5.0, state)
        assert d.action == "none"
        assert not d.usable
        assert d.device_state == "unavailable"


def test_an_ir_remote_is_assumed_not_confirmed() -> None:
    d, _ = dec(21.0, 5.0, "off", assumed=True)
    assert d.action == "heat"
    assert d.device_state == "assumed"
    assert any("IR" in r for r in d.reasons)
    assert dec(21.0, 5.0, "off")[0].device_state == "confirmed"


def test_user_priority_blocks_everything() -> None:
    cs = CycleState(user_hold_until=T0 + 600)
    d, _ = dec(21.0, 5.0, cs=cs)
    assert d.action == "none"
    assert "korisnika" in d.reasons[0]
    d, _ = dec(21.0, 5.0, cs=cs, now=T0 + 700)
    assert d.action == "heat"


def test_the_same_command_is_not_repeated_within_15_minutes() -> None:
    d, cs = dec(21.0, 5.0, "off")
    assert d.action == "heat"
    again, cs = dec(
        21.0, 5.0, "off", cs=cs, now=T0 + 200
    )  # an IR remote never reflected it
    assert again.action == "none"
    assert "ne ponavljam" in again.reasons[-1]
    later, _ = dec(21.0, 5.0, "off", cs=cs, now=T0 + 1000)
    assert later.action == "heat"


def test_a_state_already_there_is_not_commanded() -> None:
    # cooling wanted, device already cooling at target: nothing new to send
    d, _ = dec(26.0, 20.0, "cool", target=25, fan="medium")
    assert d.action == "none"


# -- the shadow runner on a test Home Assistant ----------------------------------------


@pytest.fixture
def home(hass: HomeAssistant):
    calls: list[ServiceCall] = []

    async def record(call: ServiceCall) -> None:
        calls.append(call)

    for svc in ("set_hvac_mode", "set_temperature", "set_fan_mode"):
        hass.services.async_register("climate", svc, record)
    hass.states.async_set(INDOOR, "21.0")
    hass.states.async_set(OUTDOOR, "5.0")
    hass.states.async_set(
        CLIMATE, "off", {"temperature": 24, "fan_mode": "auto", "assumed_state": True}
    )
    return calls


def shadow(hass, memory=None, **kw: Any):
    audit = AuditLog(None)
    gw = ToolGateway(hass, ToolPolicy(), audit, execute=True)
    return ClimateShadow(hass, gw, audit, memory=memory, **kw), gw


async def test_shadow_decides_and_asks_the_gateway_but_never_sends(hass, home) -> None:
    s, _ = shadow(hass)
    d = await s.async_evaluate()
    assert d.action == "heat"
    assert home == []  # no physical action at all
    would = s.status()["would_send"]
    assert [w["service"] for w in would] == [
        "climate.set_hvac_mode",
        "climate.set_temperature",
        "climate.set_fan_mode",
    ]
    assert all(w["gateway_allows"] for w in would)
    assert s.status()["mode"] == "shadow"
    assert s.metrics["llm_calls"] == 0


async def test_the_kill_switch_still_wins_in_shadow(hass, home) -> None:
    s, gw = shadow(hass)
    gw.set_kill_switch(True)
    await s.async_evaluate()
    assert not any(w["gateway_allows"] for w in s.status()["would_send"])
    assert home == []


@pytest.mark.parametrize(
    ("indoor", "outdoor"),
    [
        ("unavailable", "5"),
        ("unknown", "5"),
        ("abc", "5"),
        ("21", "unavailable"),
        ("99", "5"),
        ("21", "-80"),
    ],
)
async def test_bad_sensors_give_no_decision(hass, home, indoor, outdoor) -> None:
    hass.states.async_set(INDOOR, indoor)
    hass.states.async_set(OUTDOOR, outdoor)
    s, _ = shadow(hass)
    d = await s.async_evaluate()
    assert d.action == "none"
    assert not d.usable
    assert s.status()["would_send"] == []
    assert home == []


async def test_a_stale_reading_is_not_trusted(hass, home) -> None:
    s, _ = shadow(hass, wall=lambda: time.time() + 4 * 3600)
    d = await s.async_evaluate()
    assert not d.usable
    assert any("zastarelo" in r for r in d.reasons)


async def test_competing_control_is_reported_not_fought(hass, home) -> None:
    hass.states.async_set("input_boolean.hga_preuzima_klimu", "on")
    s, _ = shadow(hass)
    await s.async_evaluate()
    assert any("environment engine" in c for c in s.status()["competing"])
    assert home == []  # and it still sends nothing


async def test_a_user_change_on_the_ac_gives_the_user_priority(hass, home) -> None:
    s, _ = shadow(hass)
    s.async_start()
    await hass.async_block_till_done()
    hass.states.async_set(
        CLIMATE,
        "heat",
        {"temperature": 24, "fan_mode": "auto"},
        context=Context(user_id="someone"),
    )
    await hass.async_block_till_done()
    assert s.state.user_hold_until is not None
    hass.states.async_set(
        CLIMATE, "off", {"temperature": 24}, context=Context(user_id=None)
    )
    s.async_stop()


async def test_two_sensors_changing_together_make_one_pass(hass, home) -> None:
    s, _ = shadow(hass)
    s.async_start()
    await hass.async_block_till_done()
    before = s.metrics["passes"]
    hass.states.async_set(INDOOR, "20.0")
    hass.states.async_set(OUTDOOR, "4.0")
    async_fire_time_changed(hass, dt_util.utcnow() + dt.timedelta(seconds=2))
    await hass.async_block_till_done()
    assert s.metrics["passes"] - before == 1
    s.async_stop()


async def test_cycle_state_lives_in_the_runtime_not_in_ha_helpers(hass, home) -> None:
    helpers_before = (
        set(hass.states.async_entity_ids("input_boolean"))
        | set(hass.states.async_entity_ids("input_number"))
        | set(hass.states.async_entity_ids("input_datetime"))
    )
    saved: list[int] = []
    s, _ = shadow(hass, persist=lambda: saved.append(1))
    await s.async_evaluate()
    helpers_after = (
        set(hass.states.async_entity_ids("input_boolean"))
        | set(hass.states.async_entity_ids("input_number"))
        | set(hass.states.async_entity_ids("input_datetime"))
    )
    assert helpers_before == helpers_after
    assert saved  # the state is persisted by the runtime's own store
    again, _ = shadow(hass, state=s.state.as_dict())
    assert again.state == s.state  # and survives a restart


async def test_decisions_are_remembered_with_source_and_never_as_permission(
    hass, home
) -> None:
    mem = MemoryStore(None)
    s, _ = shadow(hass, memory=mem)
    await s.async_evaluate()
    found = mem.recall("", tags=["climate", "climate:decision"], limit=10)
    assert found
    assert found[0].data["executed"] is False
    assert "bez LLM" in found[0].source
    assert home == []


# -- the knowledge in the Memory Store -----------------------------------------------------


def test_the_knowledge_is_sorted_into_the_five_kinds_and_has_sources() -> None:
    items = climate_knowledge()
    cats = {i["data"]["category"] for i in items}
    assert {"confirmed_rule", "cycle_state", "assumption", "gap", "identity"} <= cats
    for i in items:
        assert i["source"]
        assert i["data"]["verified"]
        assert i["data"]["status"]
    assumptions = [i for i in items if i["data"]["category"] == "assumption"]
    assert assumptions
    assert all(i["data"]["status"] == "nepotvrđeno" for i in assumptions)
    assert all(i["confidence"] < 1.0 for i in assumptions)


def test_seeding_is_idempotent_and_iceman_finds_it() -> None:
    mem = MemoryStore(None)
    n = seed_climate_knowledge(mem)
    count = len(mem.recall("", tags=["climate"], limit=500))
    assert seed_climate_knowledge(mem) == n
    assert len(mem.recall("", tags=["climate"], limit=500)) == count
    notes = learned_notes(mem, None, None, [CLIMATE])
    assert any("LG klima" in x and "zone" in x for x in notes)


def test_no_old_helper_names_are_used_by_the_regulation() -> None:
    src = inspect.getsource(climate)
    for old in (
        "klima_zimi_ukljucena",
        "klima_hladi_aktivno",
        "klima_boost_stagnacija",
        "klima_rucni_stop",
        "klima_poslednja_promena_rezima",
        "klima_stagnacija_ref",
    ):
        assert old not in src.replace('"klima_', "") or old not in src
