# ruff: noqa: ARG001, S105, S106, ANN202, TC002
"""HGA NEW Tool Gateway against a real Home Assistant core (test instance)."""

from __future__ import annotations

from typing import Any

import pytest
from homeassistant.core import HomeAssistant, ServiceCall

from custom_components.home_generative_agent.hga_new.gateway import (
    AuditLog,
    ToolGateway,
    ToolPolicy,
    redact,
)
from custom_components.home_generative_agent.hga_new.types import (
    AgentIdentity,
    ExecutionOutcome,
    PermissionLevel,
    ToolCall,
)

CONTROL = AgentIdentity("iceman", PermissionLevel.CONTROLLED_EXECUTION)
READER = AgentIdentity("analyst", PermissionLevel.ANALYSIS)
ADMIN = AgentIdentity("opencode", PermissionLevel.ADMINISTRATIVE)


@pytest.fixture
def calls(hass: HomeAssistant) -> list[ServiceCall]:
    """Register services that behave like real ones (they change state)."""
    seen: list[ServiceCall] = []

    def make(domain: str, service: str, new_state: str | None, *, obey: bool = True):
        async def handler(call: ServiceCall) -> None:
            seen.append(call)
            if not obey:
                return
            for eid in call.data.get("entity_id", []):
                old = hass.states.get(eid)
                attrs = dict(old.attributes) if old else {}
                attrs.update({k: v for k, v in call.data.items() if k != "entity_id"})
                hass.states.async_set(
                    eid, new_state or (old.state if old else "on"), attrs
                )

        hass.services.async_register(domain, service, handler)

    make("light", "turn_on", "on")
    make("light", "turn_off", "off")
    make("fan", "set_percentage", "on")
    make("lock", "unlock", "unlocked")
    make("automation", "turn_off", "off")
    make("switch", "turn_on", "on", obey=False)  # a device that ignores commands

    async def broken(call: ServiceCall) -> None:
        seen.append(call)
        msg = "device offline"
        raise ValueError(msg)

    hass.services.async_register("climate", "set_temperature", broken)

    for eid, state in {
        "light.lampa_3": "on",
        "light.wiz_rgbw_tunable_fa41fc": "on",
        "fan.air_purifier": "on",
        "lock.front_door": "locked",
        "automation.x": "on",
        "switch.bojler": "off",
        "climate.living_room_ac": "cool",
    }.items():
        hass.states.async_set(eid, state)
    return seen


def make_gateway(hass: HomeAssistant, **kw: Any) -> tuple[ToolGateway, AuditLog]:
    audit = AuditLog(None)
    kw.setdefault("execute", True)
    kw.setdefault("verify_timeout_s", 0.5)
    return ToolGateway(hass, ToolPolicy(protected=("light.wiz_*",)), audit, **kw), audit


async def test_observe_mode_only_records(hass, calls) -> None:
    gw, audit = make_gateway(hass, execute=False)
    res = await gw.async_execute(
        CONTROL, ToolCall("light", "turn_off", ["light.lampa_3"])
    )
    assert res.outcome is ExecutionOutcome.DRY_RUN
    assert calls == []
    assert hass.states.get("light.lampa_3").state == "on"
    assert audit.records()[-1]["event"] == "dry_run"


async def test_execute_and_verify(hass, calls) -> None:
    gw, audit = make_gateway(hass)
    call = ToolCall("light", "turn_off", ["light.lampa_3"], reason="test")
    res = await gw.async_execute(CONTROL, call)
    assert res.outcome is ExecutionOutcome.VERIFIED, res.detail
    assert res.states == {"light.lampa_3": "off"}
    rec = audit.records(task_id=call.task_id)[-1]
    assert rec["event"] == "verified"
    assert rec["agent"] == "iceman"
    assert rec["tool"] == "light.turn_off"


async def test_attribute_verification(hass, calls) -> None:
    gw, _ = make_gateway(hass)
    res = await gw.async_execute(
        CONTROL,
        ToolCall(
            "fan",
            "set_percentage",
            ["fan.air_purifier"],
            {"percentage": 66},
        ),
    )
    assert res.outcome is ExecutionOutcome.VERIFIED


async def test_device_that_ignores_command_fails_verification(hass, calls) -> None:
    gw, _ = make_gateway(hass)
    res = await gw.async_execute(
        CONTROL, ToolCall("switch", "turn_on", ["switch.bojler"])
    )
    assert res.outcome is ExecutionOutcome.VERIFICATION_FAILED
    assert "switch.bojler" in res.detail


async def test_service_error_is_failed_not_raised(hass, calls) -> None:
    gw, audit = make_gateway(hass)
    res = await gw.async_execute(
        CONTROL,
        ToolCall(
            "climate",
            "set_temperature",
            ["climate.living_room_ac"],
            {"temperature": 22},
        ),
    )
    assert res.outcome is ExecutionOutcome.FAILED
    assert "device offline" in res.detail
    assert audit.records()[-1]["event"] == "failed"


async def test_protected_wiz_light_is_denied(hass, calls) -> None:
    gw, _ = make_gateway(hass)
    res = await gw.async_execute(
        ADMIN, ToolCall("light", "turn_off", ["light.wiz_rgbw_tunable_fa41fc"])
    )
    assert res.outcome is ExecutionOutcome.DENIED
    assert "protected" in res.detail
    assert calls == []


async def test_insufficient_grant_is_denied(hass, calls) -> None:
    gw, _ = make_gateway(hass)
    res = await gw.async_execute(
        READER, ToolCall("light", "turn_off", ["light.lampa_3"])
    )
    assert res.outcome is ExecutionOutcome.DENIED
    assert "CONTROLLED_EXECUTION" in res.detail


async def test_lock_waits_for_approval_then_runs(hass, calls) -> None:
    gw, audit = make_gateway(hass)
    call = ToolCall("lock", "unlock", ["lock.front_door"])
    res = await gw.async_execute(CONTROL, call)
    assert res.outcome is ExecutionOutcome.AWAITING_APPROVAL
    assert calls == []
    assert gw.pending_approvals()[0]["call_id"] == call.call_id
    res2 = await gw.async_approve(call.call_id, "user")
    assert res2.outcome is ExecutionOutcome.EXECUTED
    assert hass.states.get("lock.front_door").state == "unlocked"
    assert audit.records()[-1]["approved_by"] == "user"
    assert gw.pending_approvals() == []


async def test_reject_drops_pending(hass, calls) -> None:
    gw, _ = make_gateway(hass)
    call = ToolCall("lock", "unlock", ["lock.front_door"])
    await gw.async_execute(CONTROL, call)
    assert gw.reject(call.call_id, "user") is True
    res = await gw.async_approve(call.call_id, "user")
    assert res.outcome is ExecutionOutcome.DENIED


async def test_admin_tool_needs_admin_grant_and_approval(hass, calls) -> None:
    gw, _ = make_gateway(hass)
    call = ToolCall("automation", "turn_off", ["automation.x"])
    assert (await gw.async_execute(CONTROL, call)).outcome is ExecutionOutcome.DENIED
    res = await gw.async_execute(ADMIN, call)
    assert res.outcome is ExecutionOutcome.AWAITING_APPROVAL


async def test_kill_switch_stops_everything(hass, calls) -> None:
    gw, audit = make_gateway(hass)
    call = ToolCall("lock", "unlock", ["lock.front_door"])
    await gw.async_execute(CONTROL, call)
    gw.set_kill_switch(True)
    assert gw.pending_approvals() == []
    res = await gw.async_execute(
        ADMIN, ToolCall("light", "turn_off", ["light.lampa_3"])
    )
    assert res.outcome is ExecutionOutcome.DENIED
    assert "kill switch" in res.detail
    gw.set_kill_switch(False)
    res = await gw.async_execute(
        CONTROL, ToolCall("light", "turn_off", ["light.lampa_3"])
    )
    assert res.outcome is ExecutionOutcome.VERIFIED
    assert any(r["event"] == "kill_switch" for r in audit.records())


async def test_hourly_budget(hass, calls) -> None:
    gw, _ = make_gateway(hass, max_actions_per_hour=2)
    for _ in range(2):
        res = await gw.async_execute(
            CONTROL, ToolCall("light", "turn_on", ["light.lampa_3"])
        )
        assert res.ok
    res = await gw.async_execute(
        CONTROL, ToolCall("light", "turn_on", ["light.lampa_3"])
    )
    assert res.outcome is ExecutionOutcome.DENIED
    assert "budget" in res.detail


async def test_a_budget_pool_does_not_use_up_the_shared_budget(hass, calls) -> None:
    gw, _ = make_gateway(hass, max_actions_per_hour=2, pool_limits={"quiet": 3})
    for _ in range(3):
        res = await gw.async_execute(
            CONTROL,
            ToolCall("light", "turn_on", ["light.lampa_3"], budget_pool="quiet"),
        )
        assert res.ok
    # the pool is full ...
    res = await gw.async_execute(
        CONTROL, ToolCall("light", "turn_on", ["light.lampa_3"], budget_pool="quiet")
    )
    assert res.outcome is ExecutionOutcome.DENIED
    assert "3/h" in res.detail  # the pool's limit, not the shared one
    # ... and the shared budget of 2 was never touched
    for _ in range(2):
        res = await gw.async_execute(
            CONTROL, ToolCall("light", "turn_on", ["light.lampa_3"])
        )
        assert res.ok
    res = await gw.async_execute(
        CONTROL, ToolCall("light", "turn_on", ["light.lampa_3"])
    )
    assert res.outcome is ExecutionOutcome.DENIED


async def test_an_unknown_pool_falls_back_to_the_shared_budget(hass, calls) -> None:
    gw, _ = make_gateway(hass, max_actions_per_hour=1)
    res = await gw.async_execute(
        CONTROL, ToolCall("light", "turn_on", ["light.lampa_3"], budget_pool="nope")
    )
    assert res.ok
    res = await gw.async_execute(
        CONTROL, ToolCall("light", "turn_on", ["light.lampa_3"], budget_pool="nope")
    )
    assert res.outcome is ExecutionOutcome.DENIED


@pytest.mark.parametrize(
    ("call", "why"),
    [
        (ToolCall("light", "explode", ["light.lampa_3"]), "unknown service"),
        (ToolCall("light", "turn_off", ["light.ne_postoji"]), "unknown entity"),
        (ToolCall("light", "turn_off", ["lock.front_door"]), "is not a light entity"),
        (
            ToolCall("light", "turn_on", ["light.lampa_3"], {"entity_id": "lock.x"}),
            "target field",
        ),
        (
            ToolCall("light", "turn_on", ["light.lampa_3"], {"x": {"nested": 1}}),
            "nested",
        ),
    ],
)
async def test_invalid_calls_are_denied(hass, calls, call: ToolCall, why: str) -> None:
    gw, _ = make_gateway(hass)
    res = await gw.async_execute(ADMIN, call)
    assert res.outcome is ExecutionOutcome.DENIED
    assert why in res.detail
    assert calls == []


async def test_unknown_domain_needs_approval(hass, calls) -> None:
    async def noop(_: ServiceCall) -> None:
        return

    hass.services.async_register("garage_thing", "open", noop)
    hass.states.async_set("garage_thing.door", "closed")
    gw, _ = make_gateway(hass)
    res = await gw.async_execute(
        CONTROL, ToolCall("garage_thing", "open", ["garage_thing.door"])
    )
    assert res.outcome is ExecutionOutcome.AWAITING_APPROVAL


def test_redact_hides_secrets() -> None:
    out = redact(
        {
            "api_key": "sk-123",
            "nested": {"lan_password": "abc", "ok": 1},
            "text": "Authorization: Bearer abcdefghijklmnop",
            "list": [{"token": "t"}],
        }
    )
    assert out["api_key"] == "**redacted**"
    assert out["nested"] == {"lan_password": "**redacted**", "ok": 1}
    assert "abcdefghijklmnop" not in out["text"]
    assert out["list"][0]["token"] == "**redacted**"


async def test_audit_persists_in_ha_storage(hass) -> None:
    audit = AuditLog(hass)
    audit.record("x", task_id="t1", password="secret")
    await hass.async_block_till_done()
    assert audit.records(task_id="t1")[0]["password"] == "**redacted**"


async def test_wiz_lights_are_not_protected_by_default(hass, calls) -> None:
    """The user's decision (2026-12-18): WiZ bulbs are ordinary lights."""
    gw = ToolGateway(hass, ToolPolicy(), AuditLog(None), execute=True)
    res = await gw.async_execute(
        ADMIN, ToolCall("light", "turn_off", ["light.wiz_rgbw_tunable_fa41fc"])
    )
    assert res.outcome is not ExecutionOutcome.DENIED


async def test_a_blocked_bot_is_a_failed_call_and_is_remembered(hass) -> None:
    """A library's own error must not escape, and health has to hear of it."""

    class ForbiddenError(Exception):
        pass

    blocked = True

    async def send(_call: ServiceCall) -> None:
        if blocked:
            msg = "bot was blocked by the user"
            raise ForbiddenError(msg)

    hass.services.async_register("notify", "send_message", send)
    hass.states.async_set("notify.me", "unknown")
    gateway, _ = make_gateway(hass)
    call = ToolCall("notify", "send_message", ["notify.me"], {"message": "x"})

    result = await gateway.async_execute(CONTROL, call)

    assert not result.ok
    assert "Forbidden" in result.detail
    assert list(gateway.undelivered) == ["notify.send_message notify.me"]

    blocked = False
    again = ToolCall("notify", "send_message", ["notify.me"], {"message": "x"})
    assert (await gateway.async_execute(CONTROL, again)).ok
    assert not gateway.undelivered


def test_a_message_carries_no_markdown() -> None:
    from custom_components.home_generative_agent.hga_new.gateway.gateway import (  # noqa: PLC0415
        _plain_message,
    )

    call = ToolCall(
        "notify",
        "send_message",
        ["notify.x"],
        {"message": "a_b *c* [d] https://x.rs/a_b", "inline_keyboard": ["Da:/y_n"]},
    )
    out = _plain_message(call)
    assert out.data["message"] == "a b c (d) https://x.rs/a%5Fb"
    assert out.data["inline_keyboard"] == ["Da:/y_n"]
    assert out.call_id == call.call_id
    other = ToolCall("script", "turn_on", ["script.a_b"], {"message": "a_b"})
    assert _plain_message(other) is other
