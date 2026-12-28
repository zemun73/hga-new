"""Phase 1: old paths ask the gateway what it would do and nothing is blocked."""

from __future__ import annotations

from typing import TYPE_CHECKING

from custom_components.home_generative_agent.hga_new import shadow as sh
from custom_components.home_generative_agent.hga_new.gateway import (
    AuditLog,
    ToolGateway,
    ToolPolicy,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, ServiceCall


def make(hass: HomeAssistant) -> tuple[sh.Shadow, AuditLog]:
    audit = AuditLog(None)
    gw = ToolGateway(hass, ToolPolicy(protected=("light.wiz_*",)), audit, execute=True)
    shadow = sh.Shadow(gw)
    sh.install(hass, shadow)
    return shadow, audit


async def test_allowed_and_would_block_are_counted_and_nothing_runs(
    hass: HomeAssistant,
) -> None:
    ran: list[ServiceCall] = []

    async def handler(call: ServiceCall) -> None:
        ran.append(call)

    hass.services.async_register("light", "turn_on", handler)
    shadow, _ = make(hass)
    hass.states.async_set("light.kitchen", "off")
    hass.states.async_set("light.wiz_bedroom", "off")

    await sh.observe(hass, "sentinel", "light", "turn_on", ["light.kitchen"])
    await sh.observe(hass, "sentinel", "light", "turn_on", ["light.wiz_bedroom"])

    out = shadow.summary()
    assert out["counts"]["sentinel"] == {"allow": 1, "would_block": 1}
    assert out["would_block"][0]["entities"] == ["light.wiz_bedroom"]
    assert ran == []  # a shadow check never calls the service


async def test_alarm_is_judged_without_its_code(hass: HomeAssistant) -> None:
    shadow, audit = make(hass)
    hass.states.async_set("alarm_control_panel.home", "armed_home")
    await sh.observe(
        hass, "alarm", "alarm_control_panel", "alarm_disarm", "alarm_control_panel.home"
    )
    summary = shadow.summary()
    assert summary["counts"]["alarm"]  # judged
    assert "1234" not in repr(summary) + repr(audit.records(limit=20))


async def test_off_mode_does_nothing_and_unknown_origin_is_off(
    hass: HomeAssistant,
) -> None:
    shadow, _ = make(hass)
    shadow.set_mode("undo", "off")
    await sh.observe(hass, "undo", "light", "turn_off", ["light.a"])
    await sh.observe(hass, "nowhere", "light", "turn_off", ["light.a"])
    assert shadow.summary()["counts"] == {}


async def test_failure_is_swallowed(hass: HomeAssistant) -> None:
    shadow, _ = make(hass)

    async def boom(*_a: object, **_k: object) -> None:
        msg = "gateway broke"
        raise RuntimeError(msg)

    shadow.gateway.async_authorize = boom  # type: ignore[method-assign]
    await sh.observe(hass, "sentinel", "light", "turn_on", ["light.a"])
    assert shadow.summary()["counts"]["sentinel"] == {"error": 1}


async def test_no_shadow_installed_is_a_noop(hass: HomeAssistant) -> None:
    sh.install(hass, None)
    await sh.observe(hass, "sentinel", "light", "turn_on", ["light.a"])
    await sh.observe_tool(hass, "llm-conversation", "HassTurnOn", {"name": "x"})


async def test_llm_intent_is_resolved_to_the_entity_it_will_touch(
    hass: HomeAssistant,
) -> None:
    shadow, _ = make(hass)
    hass.states.async_set("light.wiz_hall", "off", {"friendly_name": "Hall"})
    await sh.observe_tool(hass, "llm-conversation", "HassTurnOn", {"name": "Hall"})
    counts = shadow.summary()["counts"]["llm-conversation"]
    assert counts.get("would_block", 0) + counts.get("unresolved", 0) >= 1


async def test_modes_are_validated(hass: HomeAssistant) -> None:
    shadow, _ = make(hass)
    for bad in (("sentinel", "strict"), ("nowhere", "off")):
        try:
            shadow.set_mode(*bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    shadow.set_mode("*", "off")
    assert set(shadow.modes.values()) == {"off"}


async def test_enforce_blocks_what_the_gateway_denies(hass: HomeAssistant) -> None:
    shadow, _ = make(hass)

    async def handler(_call: ServiceCall) -> None:
        return

    hass.services.async_register("light", "turn_on", handler)
    hass.states.async_set("light.kitchen", "off")
    hass.states.async_set("light.wiz_bedroom", "off")
    args = ("light", "turn_on")
    assert await sh.observe(hass, "sentinel", *args, "light.wiz_bedroom") is None
    shadow.set_mode("sentinel", "enforce")
    assert await sh.observe(hass, "sentinel", *args, "light.kitchen") is None
    assert await sh.observe(hass, "sentinel", *args, "light.wiz_bedroom")
    assert await sh.observe(hass, "undo", *args, "light.wiz_bedroom") is None
    assert shadow.summary()["counts"]["sentinel"]["blocked"] == 1


async def test_enforce_refuses_what_it_cannot_judge(hass: HomeAssistant) -> None:
    shadow, _ = make(hass)
    shadow.set_mode("sentinel", "enforce")

    async def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError

    shadow.gateway.async_authorize = boom  # type: ignore[method-assign]
    assert await sh.observe(hass, "sentinel", "light", "turn_on", "light.a")


async def test_enforce_leaves_approvals_to_the_old_path(hass: HomeAssistant) -> None:
    """The alarm has its own PIN: "needs approval" is no refusal."""
    shadow, _ = make(hass)
    shadow.set_mode("alarm", "enforce")
    panel = "alarm_control_panel.home"
    hass.states.async_set(panel, "armed_home")
    why = await sh.observe(hass, "alarm", "alarm_control_panel", "alarm_disarm", panel)
    would = shadow.summary()["would_block"]
    assert (why is None) == (not would or would[-1]["would"] == "awaiting_approval")


async def test_a_missing_grant_stops_agents_not_the_user(hass: HomeAssistant) -> None:
    """A script the user asks for runs; the same call from Sentinel does not."""
    shadow, _ = make(hass)

    async def handler(_call: ServiceCall) -> None:
        return

    hass.services.async_register("script", "turn_on", handler)
    hass.states.async_set("script.good_night", "off")
    shadow.set_mode("*", "enforce")
    call = ("script", "turn_on", "script.good_night")
    assert await sh.observe(hass, "llm-conversation", *call) is None
    assert await sh.observe(hass, "sentinel", *call)


async def test_tools_are_told_apart(hass: HomeAssistant) -> None:
    """Questions, commands without a target and unknown tools are not one heap."""
    shadow, _ = make(hass)
    shadow.set_mode("*", "enforce")

    async def tool(tool_name: str, **args: object) -> str | None:
        return await sh.observe_tool(hass, "llm-conversation", tool_name, args)

    async def handler(_call: ServiceCall) -> None:
        return

    hass.services.async_register("media_player", "volume_set", handler)
    hass.states.async_set("media_player.tv", "on", {"friendly_name": "TV"})
    assert await tool("HassGetState", name="TV") is None
    assert await tool("HassTurnOn", name="nema ga") is None
    assert await tool("HassSetVolume", name="TV", volume_level=20) is None
    assert await tool("my_server__do_it") is None
    counts = shadow.summary()["counts"]["llm-conversation"]
    assert counts == {"read": 1, "no_target": 1, "allow": 1, "other": 1}
    assert shadow.summary()["other_tools"] == {"my_server__do_it": 1}


async def test_a_command_that_cannot_be_read_is_not_run(hass: HomeAssistant) -> None:
    shadow, _ = make(hass)
    args = ("llm-conversation", "HassTurnOn", {"name": {"bad": ["slot"]}})
    assert await sh.observe_tool(hass, *args) is None  # shadow only counts
    shadow.set_mode("llm-conversation", "enforce")
    assert await sh.observe_tool(hass, *args)
    assert shadow.summary()["counts"]["llm-conversation"]["blocked"] == 1
