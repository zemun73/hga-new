"""A request with several parts runs as an ordered, checked plan."""

# ruff: noqa: S101
from __future__ import annotations

from typing import Any

from custom_components.home_generative_agent.hga_new.gateway.audit import AuditLog
from custom_components.home_generative_agent.hga_new.memory import WorkingMemory
from custom_components.home_generative_agent.hga_new.orchestrator import (
    AgentOrchestrator,
    AgentSpec,
    BrainReply,
)
from custom_components.home_generative_agent.hga_new.types import PermissionLevel


def make(ran: list[str], **fail: Any) -> AgentOrchestrator:
    orch = AgentOrchestrator(AuditLog(None))

    def agent(name: str, word: str, priority: int) -> AgentSpec:
        async def run(text: str) -> BrainReply:
            ran.append(f"{name}:{text}")
            if fail.get(name) == "fail":
                return BrainReply(handled=True, text=f"{name} nije uspeo", ok=False)
            if fail.get(name) == "ask":
                return BrainReply(handled=True, text="koju?", asked=True)
            return BrainReply(handled=True, text=f"{name} gotovo")

        return AgentSpec(
            name,
            PermissionLevel.CONTROLLED_EXECUTION,
            name,
            lambda t: word in t.lower(),
            run,
            priority,
        )

    orch.register(agent("music", "muzik", 10))
    orch.register(agent("lights", "svetl", 20))
    return orch


async def test_two_agents_run_in_order() -> None:
    ran: list[str] = []
    orch = make(ran)
    reply = await orch.handle_request("pusti muziku pa ugasi svetlo")
    assert reply.ok
    assert ran == ["music:pusti muziku", "lights:ugasi svetlo"]
    assert [s["state"] for s in reply.data["steps"]] == ["done", "done"]


async def test_one_agent_is_not_split() -> None:
    ran: list[str] = []
    orch = make(ran)
    reply = await orch.handle_request("pusti muziku i jos muzike")
    assert ran == ["music:pusti muziku i jos muzike"]
    assert reply.agent == "music"


async def test_a_part_nobody_owns_keeps_the_request_whole() -> None:
    ran: list[str] = []
    orch = make(ran)
    assert orch.plan_for("pusti muziku pa napravi kafu") is None


async def test_a_failed_step_stops_the_plan() -> None:
    ran: list[str] = []
    orch = make(ran, music="fail")
    reply = await orch.handle_request("pusti muziku pa ugasi svetlo")
    assert not reply.ok
    assert ran == ["music:pusti muziku"]  # the light was not touched on a guess
    assert [s["state"] for s in reply.data["steps"]] == ["failed", "skipped"]


async def test_a_question_stops_the_plan_and_is_passed_on() -> None:
    ran: list[str] = []
    orch = make(ran, music="ask")
    reply = await orch.handle_request("pusti muziku pa ugasi svetlo")
    assert reply.asked
    assert [s["state"] for s in reply.data["steps"]] == ["asked", "skipped"]


async def test_repeat_means_the_last_request_and_is_kept_in_short_term_memory() -> None:
    ran: list[str] = []
    orch = make(ran)
    orch._working = WorkingMemory()
    await orch.handle("pusti muziku")
    reply = await orch.handle("ponovi")
    assert ran == ["music:pusti muziku", "music:pusti muziku"]
    assert reply.agent == "music"
    assert any("pusti muziku" in n.text for n in orch._working.recent())


async def test_repeat_with_nothing_before_is_not_guessed() -> None:
    ran: list[str] = []
    orch = make(ran)
    reply = await orch.handle("ponovi")
    assert not reply.handled
    assert ran == []
