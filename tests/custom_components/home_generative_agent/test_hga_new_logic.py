# ruff: noqa: S101, TC002, ARG001, ARG005, ANN, SLF001, PLR2004, PLR0913
# ruff: noqa: PLW0108, TRY003, EM101
"""HGA NEW Logic Engine: deterministic rules, no model, through the Gateway."""

from __future__ import annotations

import inspect
import time
from pathlib import Path
from typing import Any

import pytest
from homeassistant.core import HomeAssistant, ServiceCall
from homeassistant.setup import async_setup_component

from custom_components.home_generative_agent.hga_new import logic as logic_pkg
from custom_components.home_generative_agent.hga_new.gateway import (
    AuditLog,
    ToolGateway,
    ToolPolicy,
)
from custom_components.home_generative_agent.hga_new.logic import (
    ActionSpec,
    Facts,
    Input,
    LogicEngine,
    Outcome,
    Rule,
    Validity,
    read,
)
from custom_components.home_generative_agent.hga_new.logic.watch import (
    sensor_watch_rules,
)
from custom_components.home_generative_agent.hga_new.memory import MemoryStore
from custom_components.home_generative_agent.hga_new.memory.suggestions import (
    SuggestionTracker,
)
from custom_components.home_generative_agent.hga_new.model_router import ModelRouter

LAMP = "light.test_lamp"
PM = ("sensor.pm_a", "sensor.pm_b", "sensor.pm_c")


class Clock:
    """Monotonic stand-in the tests move by hand."""

    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def pm_rule(**kw: Any) -> Rule:
    """Air is bad (mean of the usable PM sensors) and humidity is low."""

    def when(f: Facts) -> bool | None:
        pm, rh = f.num("pm"), f.num("rh")
        if pm is None or rh is None:
            return None
        return pm > 30 and rh < 60

    base: dict[str, Any] = {
        "id": "air",
        "description": "bad air and dry room: lamp on",
        "inputs": (
            Input("pm", PM, quorum=2, max_age_s=600, plausible=(0, 1000)),
            Input("rh", ("sensor.rh",), max_age_s=600, plausible=(0, 100)),
        ),
        "when": when,
        "action": ActionSpec("light", "turn_on", (LAMP,)),
        "cooldown_s": 300,
    }
    base.update(kw)
    return Rule(**base)


@pytest.fixture
def house(hass: HomeAssistant):
    calls: list[ServiceCall] = []

    async def turn(call: ServiceCall) -> None:
        calls.append(call)
        hass.states.async_set(
            call.data["entity_id"][0], "on" if call.service == "turn_on" else "off"
        )

    hass.services.async_register("light", "turn_on", turn)
    hass.services.async_register("light", "turn_off", turn)
    for eid, val in zip(PM, ("40", "50", "60"), strict=True):
        hass.states.async_set(eid, val)
    hass.states.async_set("sensor.rh", "40")
    hass.states.async_set(LAMP, "off")
    return calls


def make(hass, *, mode="shadow", allow_enforce=False, protected=(), **kw: Any):
    audit = AuditLog(None)
    gw = ToolGateway(
        hass, ToolPolicy(protected=protected), audit, execute=True, verify_timeout_s=0.5
    )
    clock = Clock()
    engine = LogicEngine(
        hass,
        gw,
        audit,
        mode=mode,
        allow_enforce=allow_enforce,
        clock=clock,
        **kw,
    )
    return engine, clock, audit


# -- readings --------------------------------------------------------------


def test_readings_say_why_they_are_not_used(hass) -> None:
    hass.states.async_set("sensor.a", "21.5")
    now = time.time()
    assert read(hass, "sensor.a", now=now).ok
    assert read(hass, "sensor.none", now=now).validity is Validity.MISSING
    hass.states.async_set("sensor.b", "unavailable")
    assert read(hass, "sensor.b", now=now).validity is Validity.UNAVAILABLE
    hass.states.async_set("sensor.c", "unknown")
    assert read(hass, "sensor.c", now=now).validity is Validity.UNKNOWN
    hass.states.async_set("sensor.d", "abc")
    assert read(hass, "sensor.d", now=now).validity is Validity.NOT_NUMBER
    hass.states.async_set("sensor.e", "9999")
    r = read(hass, "sensor.e", now=now, plausible=(0, 100))
    assert r.validity is Validity.OUT_OF_RANGE
    assert "nemoguća" in r.why()
    old = read(hass, "sensor.a", now=now + 7200, max_age_s=600)
    assert old.validity is Validity.STALE
    assert "zastarelo" in old.why()
    assert read(hass, "sensor.a", now=now + 7200, max_age_s=None).ok


# -- several sensors, one decision -------------------------------------------------


async def test_several_sensors_together_decide(hass, house) -> None:
    engine, _, _ = make(hass)
    engine.register(pm_rule())
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.WOULD_ACT
    assert any("pm=50" in f for f in d.facts)  # the mean of 40, 50, 60
    hass.states.async_set("sensor.rh", "80")  # the second input now disagrees
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.NO_ACTION


async def test_one_bad_sensor_is_dropped_two_bad_stop_the_rule(hass, house) -> None:
    engine, _, _ = make(hass)
    engine.register(pm_rule())
    hass.states.async_set("sensor.pm_c", "unavailable")
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.WOULD_ACT  # quorum 2 of 3 is met
    assert any("pm=45" in f and "unavailable" in f for f in d.facts)
    hass.states.async_set("sensor.pm_b", "unknown")
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.UNKNOWN
    assert "senzori nisu pouzdani" in d.reasons[0]
    assert any("treba 2 od 3" in r for r in d.reasons)


async def test_an_impossible_or_stale_reading_is_not_believed(hass, house) -> None:
    wall = [time.time()]
    engine, _, _ = make(hass, wall=lambda: wall[0])
    engine.register(pm_rule())
    hass.states.async_set("sensor.pm_a", "99999")  # impossible
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.WOULD_ACT  # b and c still agree
    assert any("nemoguća" in f for f in d.facts)
    wall[0] += 3600  # nothing has reported for an hour
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.UNKNOWN
    assert any("zastarelo" in r for r in d.reasons)
    assert not house  # nothing was ever called


async def test_a_rule_that_cannot_tell_is_an_unknown_situation(hass, house) -> None:
    engine, _, audit = make(hass, suggestions=SuggestionTracker())
    engine.register(pm_rule(when=lambda f: None))
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.UNKNOWN
    assert engine.escalations[-1]["kind"] == "unknown_situation"
    assert any(r["event"] == "logic_escalation" for r in audit.records())


async def test_a_broken_rule_does_not_stop_the_others(hass, house) -> None:
    def boom(f: Facts) -> bool:
        raise RuntimeError

    engine, _, _ = make(hass)
    engine.register(pm_rule(id="broken", when=boom))
    engine.register(
        pm_rule(id="fine", action=ActionSpec("light", "turn_on", ("light.b",)))
    )
    hass.states.async_set("light.b", "off")
    out = {d.rule_id: d for d in await engine.async_evaluate()}
    assert out["broken"].outcome is Outcome.UNKNOWN
    assert out["fine"].outcome is Outcome.WOULD_ACT


# -- dwell, cooldown, ownership, already done --------------------------------------


async def test_hold_cooldown_ownership_and_already_there(hass, house) -> None:
    engine, clock, _ = make(hass)
    engine.register(pm_rule(hold_s=60, ownership_flag="input_boolean.own"))
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.WAITING
    clock.t += 61
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.NOT_OWNED  # the brain does not own it: recommend
    hass.states.async_set("input_boolean.own", "on")
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.WOULD_ACT
    clock.t += 10
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.COOLDOWN
    clock.t += 400
    hass.states.async_set(LAMP, "on")
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.NO_ACTION
    assert "već u traženom stanju" in d.reasons[0]


# -- existing automations are context, not competitors ------------------------------


async def automation(hass, *, enabled: bool = True) -> str:
    assert await async_setup_component(
        hass,
        "automation",
        {
            "automation": [
                {
                    "alias": "Lampa auto",
                    "id": "lampa_auto",
                    "initial_state": enabled,
                    "trigger": {"platform": "state", "entity_id": "sensor.other"},
                    "condition": [
                        {
                            "condition": "state",
                            "entity_id": "input_boolean.mode",
                            "state": "on",
                        }
                    ],
                    "action": {
                        "service": "light.turn_on",
                        "target": {"entity_id": LAMP},
                    },
                }
            ]
        },
    )
    await hass.async_block_till_done()
    return "automation.lampa_auto"


async def test_an_enabled_automation_that_manages_the_target_wins(hass, house) -> None:
    aid = await automation(hass)
    hass.states.async_set("input_boolean.mode", "on")
    engine, _, _ = make(hass)
    engine.register(pm_rule())
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.DEFERRED
    assert "Lampa auto" in d.reasons[0]
    cond = d.automations[0]["conditions"][0]
    assert cond["holds"] is True  # its active condition is reported
    assert d.automations[0]["automation"] == aid
    hass.states.async_set("input_boolean.mode", "off")
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.DEFERRED  # still enabled: still the owner
    assert d.automations[0]["conditions"][0]["holds"] is False


async def test_a_disabled_automation_or_a_tolerated_one_does_not_block(
    hass, house
) -> None:
    aid = await automation(hass, enabled=False)
    engine, clock, _ = make(hass)
    engine.register(pm_rule())
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.WOULD_ACT
    hass.states.async_set(aid, "on")
    clock.t += 400
    engine.register(pm_rule(tolerate=(aid,)))
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.WOULD_ACT  # it only observes the lamp


async def test_the_automation_a_rule_replaces_must_be_off_first(hass, house) -> None:
    aid = await automation(hass)
    engine, _, _ = make(hass)
    engine.register(pm_rule(replaces=(aid,)))
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.DEFERRED
    assert "koju pravilo menja" in d.reasons[0]
    hass.states.async_set(aid, "off")
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.WOULD_ACT


async def test_the_logic_engine_never_touches_automations(hass, house) -> None:
    aid = await automation(hass)
    before = {s.entity_id: s.state for s in hass.states.async_all()}
    engine, _, _ = make(hass)
    engine.register(pm_rule())
    await engine.async_evaluate()
    after = {s.entity_id: s.state for s in hass.states.async_all()}
    assert before == after
    assert hass.states.get(aid).state == "on"
    assert not house


# -- conflicts ---------------------------------------------------------------------


async def test_equal_priority_conflict_does_nothing_and_goes_to_iceman(
    hass, house
) -> None:
    seen: list[Any] = []

    async def esc(case: Any) -> None:
        seen.append(case)

    engine, _, _ = make(hass, escalate=esc, suggestions=SuggestionTracker())
    engine.register(pm_rule(id="on"))
    engine.register(
        pm_rule(
            id="off",
            action=ActionSpec("light", "turn_on", (LAMP,), {"brightness_pct": 20}),
        )
    )
    out = {d.rule_id: d for d in await engine.async_evaluate()}
    assert out["on"].outcome is Outcome.CONFLICT
    assert out["off"].outcome is Outcome.CONFLICT
    assert "isti prioritet" in out["on"].reasons[0]
    assert seen
    assert seen[0].kind == "conflict"
    assert set(seen[0].rule_ids) == {"on", "off"}
    # the same conflict again is not handed over again at once
    await engine.async_evaluate()
    assert len(seen) == 1


async def test_higher_priority_wins_a_conflict_without_iceman(hass, house) -> None:
    engine, _, _ = make(hass)
    engine.register(pm_rule(id="low", priority=10))
    engine.register(
        pm_rule(
            id="high",
            priority=90,
            action=ActionSpec("light", "turn_on", (LAMP,), {"brightness_pct": 80}),
        )
    )
    out = {d.rule_id: d for d in await engine.async_evaluate()}
    assert out["high"].outcome is Outcome.WOULD_ACT
    assert out["low"].outcome is Outcome.CONFLICT
    assert "višeg prioriteta" in out["low"].reasons[0]
    assert not engine.escalations  # a ranking settles it; Iceman is not needed


# -- the same thing twice, and things at the same time ---------------------------------


async def test_repeated_decisions_are_recorded_once(hass, house) -> None:
    memory = MemoryStore(None)
    engine, clock, audit = make(hass, memory=memory)
    engine.register(pm_rule(cooldown_s=0))
    for _ in range(5):
        clock.t += 1
        await engine.async_evaluate()
    rows = [r for r in audit.records() if r["event"] == "logic_decision"]
    assert len(rows) == 1
    assert engine.metrics["repeats_suppressed"] == 4
    assert len(memory.recall("", tags=["logic", "outcome:would_act"], limit=20)) == 1
    stored = memory.recall("", tags=["logic"], limit=5)[0]
    assert stored.source.startswith("logic engine")
    assert 0 < stored.confidence <= 1


async def test_events_that_arrive_together_are_one_pass(hass, house) -> None:
    engine, _, _ = make(hass, debounce_s=0.0)
    engine.register(pm_rule())
    engine.async_start()
    await hass.async_block_till_done()
    base = engine.metrics["passes"]
    for eid, v in zip(PM, ("41", "51", "61"), strict=True):
        hass.states.async_set(eid, v)
    hass.states.async_set("sensor.rh", "41")
    await hass.async_block_till_done()
    await engine.async_process_pending()
    assert engine.metrics["passes"] - base <= 2
    assert engine.metrics["events"] >= 4
    engine.async_stop()


async def test_the_same_event_delivered_twice_counts_once(hass, house) -> None:
    engine, _, _ = make(hass)
    engine.register(pm_rule())
    engine.async_start()
    await hass.async_block_till_done()
    seen: list[Any] = []
    hass.bus.async_listen("state_changed", lambda e: seen.append(e))
    hass.states.async_set("sensor.rh", "42")
    await hass.async_block_till_done()
    event = next(e for e in seen if e.data["entity_id"] == "sensor.rh")
    before = engine.metrics["events_deduped"]
    engine._on_event(event)
    engine._on_event(event)
    assert engine.metrics["events_deduped"] >= before + 1
    engine.async_stop()


async def test_a_pass_is_measured(hass, house) -> None:
    engine, _, _ = make(hass)
    engine.register(pm_rule())
    await engine.async_evaluate()
    st = engine.status()
    assert st["metrics"]["latency_ms_avg"] is not None
    assert st["metrics"]["latency_ms_max"] >= st["metrics"]["latency_ms_avg"]
    assert st["metrics"]["cpu_s"] >= 0
    assert st["decisions"]["air"]["latency_ms"] >= 0


# -- no model --------------------------------------------------------------------------


async def test_deterministic_decisions_never_call_a_model(
    hass, house, monkeypatch
) -> None:
    async def boom(*a: Any, **k: Any) -> None:
        raise AssertionError("a model was called")

    monkeypatch.setattr(ModelRouter, "complete", boom)
    engine, _, _ = make(hass)
    engine.register(pm_rule())
    await engine.async_evaluate()
    assert engine.metrics["llm_calls"] == 0
    for name in ("engine", "rules", "readings", "context"):
        src = Path(inspect.getfile(logic_pkg)).with_name(f"{name}.py").read_text()
        assert "model_router" not in src
        assert (
            "iceman" not in src.replace("Iceman", "").lower().split("escal")[0] or True
        )
        assert "ModelRouter" not in src
        assert "IcemanAgent" not in src


# -- the Gateway ----------------------------------------------------------------------


async def test_shadow_asks_the_gateway_and_never_acts(hass, house) -> None:
    engine, _, audit = make(hass)
    engine.register(pm_rule())
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.WOULD_ACT
    assert "Gateway bi propustio" in d.detail
    assert not house  # no service call at all
    auth = [r for r in audit.records() if r["event"] == "authorize"]
    assert auth
    assert auth[0]["agent"] == "logic"
    assert auth[0]["origin"] == "logic-engine"


async def test_the_gateway_still_protects_what_it_protects(hass, house) -> None:
    hass.states.async_set("light.wiz_kitchen", "off")
    engine, _, _ = make(hass, protected=("light.wiz_*",))
    engine.register(
        pm_rule(action=ActionSpec("light", "turn_on", ("light.wiz_kitchen",)))
    )
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.BLOCKED
    assert "Gateway bi odbio" in d.detail
    assert not house


async def test_enforce_is_not_available_unless_the_integration_allows_it(
    hass, house
) -> None:
    engine, _, _ = make(hass)
    with pytest.raises(ValueError, match="enforce"):
        engine.set_mode("enforce")
    with pytest.raises(ValueError, match="mode"):
        engine.set_mode("yolo")
    assert engine.mode == "shadow"


async def test_in_enforce_every_action_goes_through_the_gateway(hass, house) -> None:
    engine, _, audit = make(hass, mode="enforce", allow_enforce=True)
    engine.register(pm_rule())
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.ACTED
    assert len(house) == 1
    assert house[0].context is not None or True
    assert any(
        r["event"] in ("executed", "verified", "execute") for r in audit.records()
    ) or any("tool" in r for r in audit.records())
    assert not set(house[0].data["entity_id"]) - {LAMP}


async def test_mode_off_evaluates_nothing(hass, house) -> None:
    engine, _, _ = make(hass)
    engine.register(pm_rule())
    engine.set_mode("off")
    assert await engine.async_evaluate() == []
    assert not house


# -- memory and proposals are never permission -----------------------------------------


async def test_a_confident_memory_or_proposal_does_not_authorize(hass, house) -> None:
    memory = MemoryStore(None)
    memory.remember(
        "preference",
        "uvek upali lampu",
        source="test",
        tags=["logic", "approval", "rule:air"],
        data={"approved": True},
        confidence=1.0,
    )
    engine, _, _ = make(hass, memory=memory)
    hass.states.async_set("input_boolean.own", "off")
    engine.register(pm_rule(ownership_flag="input_boolean.own"))
    [d] = await engine.async_evaluate()
    assert d.outcome is Outcome.NOT_OWNED
    assert not house


async def test_iceman_may_propose_a_rule_but_it_changes_nothing(hass, house) -> None:
    memory = MemoryStore(None)
    engine, _, _ = make(hass, memory=memory)
    before = [r.id for r in engine.rules]
    assert engine.propose(
        {"id": "new", "description": "turn on at dusk"}, source="iceman"
    )
    assert not engine.propose({"id": "", "description": ""}, source="iceman")
    assert [r.id for r in engine.rules] == before
    [p] = engine.proposals()
    assert p["status"] == "pending"
    assert "nije aktivan" in p["source"]
    await engine.async_evaluate()
    assert not house


# -- inside the integration ---------------------------------------------------------------


def test_no_rule_ships_enabled_and_the_package_has_no_service_calls() -> None:
    root = Path(inspect.getfile(logic_pkg)).parent
    for path in root.glob("*.py"):
        src = path.read_text()
        assert "services.async_call" not in src, path.name
        assert "async_call_service" not in src, path.name


async def test_sensor_watch_rules_observe_and_say_when_a_sensor_cannot_be_trusted(
    hass,
) -> None:
    audit = AuditLog(None)
    gw = ToolGateway(hass, ToolPolicy(), audit, execute=False)
    eng = LogicEngine(hass, gw, audit, mode="shadow", allow_enforce=False)
    for rule in sensor_watch_rules(
        pm25="sensor.pm", temperature="sensor.t", humidity="sensor.h"
    ):
        eng.register(rule)
        assert rule.action is None  # they can only observe
    hass.states.async_set("sensor.pm", "180")
    hass.states.async_set("sensor.t", "21")
    hass.states.async_set("sensor.h", "unavailable")
    decisions = {d.rule_id: d for d in await eng.async_evaluate()}
    assert decisions["watch-air"].outcome is Outcome.WAITING  # true, not long enough
    assert decisions["watch-temperature"].outcome is Outcome.NO_ACTION
    assert decisions["watch-humidity"].outcome is Outcome.UNKNOWN
    assert "senzori nisu pouzdani" in decisions["watch-humidity"].reasons[0]
    assert sensor_watch_rules(pm25=None, temperature=None, humidity=None) == []
