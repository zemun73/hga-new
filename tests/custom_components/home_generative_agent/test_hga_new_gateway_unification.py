# ruff: noqa: ARG001
"""Phase 0 of the unification: authorize, envelope, registry, idempotency, context."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from homeassistant.core import Context, HomeAssistant, ServiceCall

from custom_components.home_generative_agent.hga_new.gateway import (
    AgentRegistry,
    AuditLog,
    ToolGateway,
    ToolPolicy,
)
from custom_components.home_generative_agent.hga_new.types import (
    AgentIdentity,
    ExecutionOutcome,
    PermissionLevel,
    ToolCall,
)

CONTROL = AgentIdentity("llm-conversation", PermissionLevel.CONTROLLED_EXECUTION)
LOW = AgentIdentity("notifier", PermissionLevel.RECOMMENDATION)


@pytest.fixture
def calls(hass: HomeAssistant) -> list[ServiceCall]:
    seen: list[ServiceCall] = []

    def make(domain: str, service: str, state: str) -> None:
        async def handler(call: ServiceCall) -> None:
            seen.append(call)
            for eid in call.data.get("entity_id", []):
                hass.states.async_set(eid, state)

        hass.services.async_register(domain, service, handler)

    make("light", "turn_on", "on")
    make("light", "turn_off", "off")
    make("lock", "unlock", "unlocked")
    make("alarm_control_panel", "alarm_disarm", "disarmed")
    make("alarm_control_panel", "alarm_arm_home", "armed_home")

    async def slow(call: ServiceCall) -> None:
        seen.append(call)
        await asyncio.sleep(0.3)
        hass.states.async_set("light.slow", "on")

    hass.services.async_register("light", "toggle", slow)
    for eid, st in {
        "light.kitchen": "off",
        "light.wiz_one": "off",
        "light.slow": "off",
        "lock.front": "locked",
        "alarm_control_panel.home": "armed_away",
    }.items():
        hass.states.async_set(eid, st)
    return seen


def gw(hass: HomeAssistant, **kw: Any) -> tuple[ToolGateway, AuditLog]:
    audit = AuditLog(None)
    kw.setdefault("execute", True)
    kw.setdefault("verify_timeout_s", 0.3)
    kw.setdefault("call_timeout_s", 0.1)
    return ToolGateway(hass, ToolPolicy(protected=("light.wiz_*",)), audit, **kw), audit


def on(eid: str = "light.kitchen", **kw: Any) -> ToolCall:
    return ToolCall("light", "turn_on", [eid], **kw)


# -- authorize: a verdict and nothing else ------------------------------------------


async def test_authorize_says_what_would_happen_and_calls_nothing(hass, calls) -> None:
    g, audit = gw(hass)
    ok = await g.async_authorize(CONTROL, on(origin="llm"))
    assert ok.allowed
    assert not calls  # nothing ran
    assert audit.records()[-1]["event"] == "authorize"
    assert audit.records()[-1]["origin"] == "llm"

    protected = await g.async_authorize(CONTROL, on("light.wiz_one"))
    assert not protected.allowed
    assert protected.outcome is ExecutionOutcome.DENIED
    assert "protected" in protected.reason

    lock = await g.async_authorize(CONTROL, ToolCall("lock", "unlock", ["lock.front"]))
    assert lock.outcome is ExecutionOutcome.AWAITING_APPROVAL
    assert not g.pending_approvals()  # authorize leaves nothing waiting

    weak = await g.async_authorize(LOW, on())
    assert weak.outcome is ExecutionOutcome.DENIED
    assert "denied" not in {r["event"] for r in audit.records()}  # not a refusal


async def test_authorize_follows_the_kill_switch_and_the_budget(hass, calls) -> None:
    g, _ = gw(hass, max_actions_per_hour=1)
    await g.async_execute(CONTROL, on())
    assert (await g.async_authorize(CONTROL, on())).reason.startswith("budget")
    g.set_kill_switch(True)
    assert (await g.async_authorize(CONTROL, on())).reason == "kill switch is on"


# -- envelope: the caller's own call, under the gateway's checks ----------------------


async def test_envelope_runs_the_runner_after_the_checks(hass, calls) -> None:
    g, audit = gw(hass)
    ran: list[int] = []

    async def runner() -> str:
        ran.append(1)
        hass.states.async_set("light.kitchen", "on")
        return "tool-output"

    res = await g.async_run_envelope(CONTROL, on(origin="llm"), runner)
    assert res.ok
    assert res.value == "tool-output"
    assert ran == [1]
    assert audit.records()[-1]["origin"] == "llm"


async def test_envelope_never_runs_a_refused_call(hass, calls) -> None:
    g, _ = gw(hass)
    ran: list[int] = []

    async def runner() -> None:
        ran.append(1)

    assert (
        await g.async_run_envelope(CONTROL, on("light.wiz_one"), runner)
    ).outcome is (ExecutionOutcome.DENIED)
    g.set_kill_switch(True)
    assert (await g.async_run_envelope(CONTROL, on(), runner)).outcome is (
        ExecutionOutcome.DENIED
    )
    unlock = ToolCall("lock", "unlock", ["lock.front"])
    g.set_kill_switch(False)
    assert (await g.async_run_envelope(CONTROL, unlock, runner)).outcome is (
        ExecutionOutcome.AWAITING_APPROVAL
    )
    assert ran == []


async def test_envelope_in_observe_mode_is_a_dry_run(hass, calls) -> None:
    g, _ = gw(hass, execute=False)
    ran: list[int] = []

    async def runner() -> None:
        ran.append(1)

    assert (await g.async_run_envelope(CONTROL, on(), runner)).outcome is (
        ExecutionOutcome.DRY_RUN
    )
    assert ran == []


async def test_envelope_reports_a_failing_runner(hass, calls) -> None:
    g, audit = gw(hass)

    async def runner() -> None:
        msg = "boom"
        raise ValueError(msg)

    res = await g.async_run_envelope(CONTROL, on(), runner)
    assert res.outcome is ExecutionOutcome.FAILED
    assert "boom" in res.detail
    assert audit.records()[-1]["event"] == "failed"


# -- identity registry ---------------------------------------------------------------


async def test_registry_reports_then_enforces(hass, calls) -> None:
    reg = AgentRegistry()
    reg.register(
        "llm-conversation", PermissionLevel.CONTROLLED_EXECUTION, domains={"light"}
    )
    g, audit = gw(hass, registry=reg)
    stranger = AgentIdentity("made-up", PermissionLevel.CONTROLLED_EXECUTION)
    assert (await g.async_execute(stranger, on())).ok  # not strict: only reported
    await g.async_execute(stranger, on())
    assert [r["event"] for r in audit.records()].count("identity_unregistered") == 1

    g.strict_identities = True
    assert (await g.async_execute(stranger, on())).outcome is ExecutionOutcome.DENIED
    assert (await g.async_execute(CONTROL, on())).ok
    too_high = AgentIdentity("llm-conversation", PermissionLevel.ADMINISTRATIVE)
    assert (await g.async_execute(too_high, on())).outcome is ExecutionOutcome.DENIED
    other_domain = ToolCall("lock", "unlock", ["lock.front"])
    res = await g.async_execute(CONTROL, other_domain, approved_by="me")
    assert res.outcome is ExecutionOutcome.DENIED
    assert "may not use lock" in res.detail


def test_registry_issues_identities_below_the_ceiling() -> None:
    reg = AgentRegistry()
    reg.register("a", PermissionLevel.CONTROLLED_EXECUTION)
    assert reg.issue("a", PermissionLevel.ADMINISTRATIVE).granted is (
        PermissionLevel.CONTROLLED_EXECUTION
    )
    assert reg.issue("a", PermissionLevel.ANALYSIS).granted is PermissionLevel.ANALYSIS
    with pytest.raises(KeyError):
        reg.issue("nope", PermissionLevel.ANALYSIS)


# -- idempotency, timeout, context ------------------------------------------------------


async def test_the_same_key_runs_once(hass, calls) -> None:
    g, audit = gw(hass)
    first = await g.async_execute(CONTROL, on(idempotency_key="finding-7"))
    second = await g.async_execute(CONTROL, on(idempotency_key="finding-7"))
    other = await g.async_execute(CONTROL, on(idempotency_key="finding-8"))
    assert first.ok
    assert second.outcome is ExecutionOutcome.DUPLICATE
    assert other.ok
    assert len(calls) == 2
    assert "duplicate" in {r["event"] for r in audit.records()}


async def test_a_call_without_a_key_is_never_a_duplicate(hass, calls) -> None:
    g, _ = gw(hass)
    await g.async_execute(CONTROL, on())
    assert (await g.async_execute(CONTROL, on())).ok
    assert len(calls) == 2


async def test_the_key_expires(hass, calls) -> None:
    now = [0.0]
    g, _ = gw(hass, clock=lambda: now[0])
    await g.async_execute(CONTROL, on(idempotency_key="k"))
    now[0] += 1000
    assert (await g.async_execute(CONTROL, on(idempotency_key="k"))).ok


async def test_a_slow_call_is_cut_by_default(hass, calls) -> None:
    g, _ = gw(hass)  # call timeout 0.1 s, the light takes 0.3 s
    res = await g.async_execute(CONTROL, ToolCall("light", "toggle", ["light.slow"]))
    assert res.outcome is ExecutionOutcome.FAILED
    assert "TimeoutError" in res.detail


async def test_a_slow_call_can_be_waited_for_not_cut(hass, calls) -> None:
    g, _ = gw(hass)
    call = ToolCall("light", "toggle", ["light.slow"], cancel_on_timeout=False)
    res = await g.async_execute(CONTROL, call)
    assert res.outcome is ExecutionOutcome.FAILED  # the gateway stopped waiting ...
    await asyncio.sleep(0.4)
    assert hass.states.get("light.slow").state == "on"  # ... the device still finished


async def test_a_longer_timeout_per_call(hass, calls) -> None:
    g, _ = gw(hass)
    call = ToolCall("light", "toggle", ["light.slow"], timeout_s=2.0)
    assert (await g.async_execute(CONTROL, call)).ok


async def test_the_users_context_reaches_home_assistant(hass, calls) -> None:
    g, _ = gw(hass)
    ctx = Context(user_id="user-1")
    await g.async_execute(CONTROL, on(context=ctx))
    assert calls[-1].context.user_id == "user-1"


# -- alarm policy -----------------------------------------------------------------------


async def test_arming_is_high_risk_and_disarming_is_critical_both_need_approval(
    hass, calls
) -> None:
    g, audit = gw(hass)
    arm = ToolCall(
        "alarm_control_panel", "alarm_arm_home", ["alarm_control_panel.home"]
    )
    disarm = ToolCall(
        "alarm_control_panel",
        "alarm_disarm",
        ["alarm_control_panel.home"],
        data={"code": "4821"},
    )
    assert (await g.async_authorize(CONTROL, arm)).risk == "high"
    verdict = await g.async_authorize(CONTROL, disarm)
    assert verdict.risk == "critical"
    assert verdict.outcome is ExecutionOutcome.AWAITING_APPROVAL
    assert not calls
    res = await g.async_execute(CONTROL, disarm, approved_by="pin:Marko")
    assert res.ok
    assert "4821" not in str(audit.records())


async def test_a_group_with_a_protected_member_is_protected(
    hass: HomeAssistant, calls: list[ServiceCall]
) -> None:
    """Calling the group reaches the WiZ bulb, so the group is refused too."""
    audit = AuditLog(None)
    gw = ToolGateway(hass, ToolPolicy(protected=("light.wiz_*",)), audit, execute=True)
    hass.states.async_set("light.wiz_a", "off")
    hass.states.async_set("light.kitchen", "off")
    hass.states.async_set("light.plain", "off")
    hass.states.async_set(
        "light.group_wiz", "off", {"entity_id": ["light.kitchen", "light.wiz_a"]}
    )
    hass.states.async_set(
        "light.group_outer", "off", {"entity_id": ["light.group_wiz"]}
    )
    hass.states.async_set(
        "light.group_plain", "off", {"entity_id": ["light.kitchen", "light.plain"]}
    )
    for target, protected in (
        ("light.group_wiz", True),
        ("light.group_outer", True),
        ("light.group_plain", False),
    ):
        verdict = await gw.async_authorize(
            CONTROL, ToolCall("light", "turn_on", [target])
        )
        assert verdict.allowed is (not protected), target
        if protected:
            assert "protected" in verdict.reason


async def test_a_snapshot_is_not_held_for_approval_but_other_camera_calls_are(
    hass: HomeAssistant, calls: list[ServiceCall]
) -> None:
    gw = ToolGateway(
        hass, ToolPolicy(protected=("light.wiz_*",)), AuditLog(None), execute=True
    )
    hass.states.async_set("camera.door", "idle")
    for svc in ("snapshot", "turn_on"):
        hass.services.async_register("camera", svc, lambda _c: None)
    snap = await gw.async_authorize(
        CONTROL, ToolCall("camera", "snapshot", ["camera.door"])
    )
    other = await gw.async_authorize(
        CONTROL, ToolCall("camera", "turn_on", ["camera.door"])
    )
    assert snap.allowed
    assert other.outcome == ExecutionOutcome.AWAITING_APPROVAL
