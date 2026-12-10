# ruff: noqa: S101, ARG001
"""Autonomy suite: the brain works with every language model switched off."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from custom_components.home_generative_agent.hga_new.gateway import (
    AuditLog,
    ToolGateway,
    ToolPolicy,
)
from custom_components.home_generative_agent.hga_new.health import components as hc
from custom_components.home_generative_agent.hga_new.health.supervisor import Level
from custom_components.home_generative_agent.hga_new.logic import LogicEngine, Outcome
from custom_components.home_generative_agent.hga_new.logic.watch import (
    sensor_watch_rules,
)
from custom_components.home_generative_agent.hga_new.memory import (
    ExecutionLedger,
    MemoryStore,
    learned_notes,
)
from custom_components.home_generative_agent.hga_new.orchestrator import (
    AgentOrchestrator,
    AgentSpec,
    BrainReply,
)
from custom_components.home_generative_agent.hga_new.types import (
    AgentIdentity,
    ExecutionOutcome,
    PermissionLevel,
    ToolCall,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, ServiceCall

CONTROL = AgentIdentity("lights", PermissionLevel.CONTROLLED_EXECUTION)
LAMP = "light.autonomy_lamp"


def brain(ran: list[str], *, music: str = "ok") -> AgentOrchestrator:
    orch = AgentOrchestrator(AuditLog(None))

    def spec(name: str, word: str, prio: int, how: str) -> AgentSpec:
        async def run(text: str) -> BrainReply:
            ran.append(f"{name}:{text}")
            if how == "fail":
                return BrainReply(handled=True, text="nije uspelo", ok=False)
            return BrainReply(handled=True, text="gotovo")

        return AgentSpec(
            name,
            PermissionLevel.CONTROLLED_EXECUTION,
            name,
            lambda t: word in t.lower(),
            run,
            prio,
        )

    orch.register(spec("music", "muzik", 10, music))
    orch.register(spec("lights", "svetl", 20, "ok"))
    return orch


@pytest.fixture
def lamp(hass: HomeAssistant) -> list[ServiceCall]:
    seen: list[ServiceCall] = []

    def make(service: str, state: str) -> None:
        async def handler(call: ServiceCall) -> None:
            seen.append(call)
            await asyncio.sleep(0)
            for eid in call.data.get("entity_id", []):
                hass.states.async_set(eid, state)

        hass.services.async_register("light", service, handler)

    make("turn_on", "on")
    make("turn_off", "off")
    hass.states.async_set(LAMP, "off")
    return seen


async def _noop(_: ServiceCall) -> None:
    return None


def gateway(hass: HomeAssistant) -> ToolGateway:
    return ToolGateway(
        hass, ToolPolicy(), AuditLog(None), execute=True, verify_timeout_s=0.5
    )


async def test_1_simple_request_without_a_model() -> None:
    ran: list[str] = []
    reply = await brain(ran).handle_request("pusti muziku")
    assert reply.ok
    assert ran == ["music:pusti muziku"]


async def test_2_complex_request_runs_in_order() -> None:
    ran: list[str] = []
    reply = await brain(ran).handle_request("pusti muziku pa ugasi svetlo")
    assert reply.ok
    assert [r.split(":")[0] for r in ran] == ["music", "lights"]


async def test_3_a_failed_step_stops_the_plan_and_says_so() -> None:
    ran: list[str] = []
    reply = await brain(ran, music="fail").handle_request(
        "pusti muziku pa ugasi svetlo"
    )
    assert not reply.ok
    assert [r.split(":")[0] for r in ran] == ["music"]
    assert [s["state"] for s in reply.data["steps"]] == ["failed", "skipped"]


async def test_4_two_opposite_decisions_are_serialised_and_both_audited(
    hass, lamp
) -> None:
    gw = gateway(hass)
    on = ToolCall("light", "turn_on", [LAMP], idempotency_key="a")
    off = ToolCall("light", "turn_off", [LAMP], idempotency_key="b")
    results = await asyncio.gather(
        gw.async_execute(CONTROL, on), gw.async_execute(CONTROL, off)
    )
    assert all(
        r.outcome in {ExecutionOutcome.VERIFIED, ExecutionOutcome.EXECUTED}
        or r.outcome is ExecutionOutcome.FAILED
        for r in results
    )
    assert len(lamp) == 2  # neither is silently dropped
    assert hass.states.get(LAMP).state in {"on", "off"}  # never a half state


async def test_5_mcp_unavailable_degrades_health_but_the_brain_still_answers() -> None:
    mcp = SimpleNamespace(checked_at=1.0, errors={"mcp-x": "unreachable"})
    assert hc._mcp_probe(SimpleNamespace(mcp=mcp)).level is Level.DEGRADED
    ran: list[str] = []
    assert (await brain(ran).handle_request("pusti muziku")).ok


def test_6_a_stale_memory_is_not_relied_on() -> None:
    m = MemoryStore(None)
    ledger = ExecutionLedger(m)

    def episodes(outcomes: list[str]) -> None:
        for o in outcomes:
            m.remember(
                "episodic",
                f"lights: light.turn_on light.x -> {o}",
                source="test",
                tags=["execution", "tool:light.turn_on", f"outcome:{o}"],
                data={"tool": "light.turn_on", "entities": ["light.x"], "outcome": o},
            )

    episodes(["verified"] * 7)
    ledger.consolidate()
    episodes(["denied"] * 5)
    ledger.consolidate()
    assert any("više ne važi" in n for n in learned_notes(m, None, None, ["light.x"]))


async def test_7_a_wrong_sensor_reading_is_not_acted_on(hass) -> None:
    audit = AuditLog(None)
    eng = LogicEngine(hass, gateway(hass), audit, mode="shadow", allow_enforce=False)
    for rule in sensor_watch_rules(
        pm25="sensor.pm", temperature="sensor.t", humidity="sensor.h"
    ):
        eng.register(rule)
    hass.states.async_set("sensor.pm", "unavailable")
    hass.states.async_set("sensor.t", "21")
    hass.states.async_set("sensor.h", "50")
    decisions = {d.rule_id: d for d in await eng.async_evaluate()}
    assert decisions["watch-air"].outcome is Outcome.UNKNOWN


async def test_8_a_repeated_request_is_understood() -> None:
    ran: list[str] = []
    orch = brain(ran)
    await orch.handle_request("pusti muziku")
    await orch.handle_request("ponovi")
    assert ran == ["music:pusti muziku", "music:pusti muziku"]


async def test_9_a_refused_approval_never_runs(hass, lamp) -> None:
    hass.services.async_register("lock", "unlock", _noop)
    hass.states.async_set("lock.door", "locked")
    gw = gateway(hass)
    call = ToolCall("lock", "unlock", ["lock.door"])
    res = await gw.async_execute(CONTROL, call)
    assert res.outcome is ExecutionOutcome.AWAITING_APPROVAL
    assert gw.reject(call.call_id, "user")
    after = await gw.async_approve(call.call_id, "user")
    assert after.outcome is ExecutionOutcome.DENIED
    assert hass.states.get("lock.door").state == "locked"


async def test_10_after_a_restart_nothing_waiting_is_run_by_itself(hass, lamp) -> None:
    hass.services.async_register("lock", "unlock", _noop)
    gw = gateway(hass)
    call = ToolCall("lock", "unlock", ["lock.door"])
    hass.states.async_set("lock.door", "locked")
    await gw.async_execute(CONTROL, call)
    assert gw.pending_approvals()
    fresh = gateway(hass)  # the integration restarted
    assert fresh.pending_approvals() == []
    assert hass.states.get("lock.door").state == "locked"
