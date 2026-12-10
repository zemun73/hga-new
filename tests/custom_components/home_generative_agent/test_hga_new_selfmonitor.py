"""Self-monitoring: repeated agent failures, MCP errors, the Gateway canary."""

# ruff: noqa: S101
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from custom_components.home_generative_agent.hga_new import runtime as rtm
from custom_components.home_generative_agent.hga_new.gateway.audit import AuditLog
from custom_components.home_generative_agent.hga_new.health import components as hc
from custom_components.home_generative_agent.hga_new.health.supervisor import Level
from custom_components.home_generative_agent.hga_new.orchestrator import (
    AgentOrchestrator,
    AgentSpec,
    BrainReply,
)
from custom_components.home_generative_agent.hga_new.types import PermissionLevel


def orch_with(ok: list[bool]) -> AgentOrchestrator:
    orch = AgentOrchestrator(AuditLog(None))
    answers = iter(ok)

    async def run(_: str) -> BrainReply:
        return BrainReply(handled=True, text="x", ok=next(answers))

    orch.register(
        AgentSpec(
            "music", PermissionLevel.CONTROLLED_EXECUTION, "m", lambda _t: True, run, 1
        )
    )
    return orch


async def test_three_failures_in_a_row_are_a_finding() -> None:
    orch = orch_with([False, False, False])
    for _ in range(3):
        await orch.handle("pusti")
    assert orch.failing_agents() == {"music": 6 // 2}
    rt = SimpleNamespace(orchestrator=orch)
    res = hc._agents_probe(rt)
    assert res.level is Level.DEGRADED
    assert "music" in res.detail


async def test_one_success_clears_it() -> None:
    orch = orch_with([False, False, True])
    for _ in range(3):
        await orch.handle("pusti")
    assert orch.failing_agents() == {}
    assert hc._agents_probe(SimpleNamespace(orchestrator=orch)).level is Level.OK


def test_mcp_errors_degrade_and_unlisted_is_fine() -> None:
    mcp = SimpleNamespace(checked_at=0.0, errors={})
    assert hc._mcp_probe(SimpleNamespace(mcp=mcp)).level is Level.OK
    mcp.checked_at = 1.0
    mcp.errors = {"mcp-x": "boom"}
    res = hc._mcp_probe(SimpleNamespace(mcp=mcp))
    assert res.level is Level.DEGRADED
    assert "boom" in res.detail


async def test_canary_passes_when_gateway_refuses_and_fails_when_it_lets_through() -> (
    None
):
    class Gw:
        def __init__(self, *, allowed: bool) -> None:
            self.allowed = allowed

        async def async_authorize(self, *_: Any, **__: Any) -> Any:
            return SimpleNamespace(allowed=self.allowed)

    rt = SimpleNamespace(gateway=Gw(allowed=False), canary={}, mcp=None)
    await rtm._self_tests(rt)
    assert rt.canary["ok"] is True
    assert hc._gateway_probe(rt).level is Level.OK

    rt = SimpleNamespace(gateway=Gw(allowed=True), canary={}, mcp=None)
    await rtm._self_tests(rt)
    assert hc._gateway_probe(rt).level is Level.FAILING
    assert hc._gateway_probe(rt).urgent


async def test_a_raising_gateway_is_a_failed_canary() -> None:
    class Gw:
        async def async_authorize(self, *_: Any, **__: Any) -> Any:
            msg = "down"
            raise RuntimeError(msg)

    rt = SimpleNamespace(gateway=Gw(), canary={}, mcp=None)
    await rtm._self_tests(rt)
    assert rt.canary["ok"] is False


async def test_the_canary_runs_at_most_every_ten_minutes() -> None:
    calls: list[int] = []

    class Gw:
        async def async_authorize(self, *_: Any, **__: Any) -> Any:
            calls.append(1)
            return SimpleNamespace(allowed=False)

    rt = SimpleNamespace(gateway=Gw(), canary={}, mcp=None)
    await rtm._self_tests(rt)
    await rtm._self_tests(rt)
    assert len(calls) == 1
