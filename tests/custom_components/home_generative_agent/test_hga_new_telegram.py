# ruff: noqa: S101, ANN, E501, D101
"""Two-way Telegram chat: only the one allowed chat, same agents, replies via the Gateway."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import Event
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant.common import MockConfigEntry

from custom_components.home_generative_agent.hga_new.telegram import TelegramChat
from custom_components.home_generative_agent.hga_new.types import ExecutionOutcome

from .test_hga_new_report import FakeAudit, FakeGateway

CHAT = 8612460208


def add_bot(hass, chats=(CHAT,), entity="notify.dusan") -> None:
    entry = MockConfigEntry(
        domain="telegram_bot",
        subentries_data=[
            ConfigSubentryData(
                data={"chat_id": c},
                subentry_type="allowed_chat_ids",
                title=str(c),
                unique_id=str(c),
            )
            for c in chats
        ],
    )
    entry.add_to_hass(hass)
    er.async_get(hass).async_get_or_create(
        "notify",
        "telegram_bot",
        "u1",
        suggested_object_id=entity.split(".")[1],
        config_entry=entry,
    )


class FakeOrchestrator:
    """Records what it was asked."""

    def __init__(self, text="Pustio sam Dire Straits.", *, handled=True) -> None:
        self.asked: list[tuple[str, str]] = []
        self.reply = SimpleNamespace(handled=handled, text=text, ok=True)

    async def handle_request(self, text, *, source="user"):
        self.asked.append((text, source))
        return self.reply


def make(hass, gateway=None, orch=None):
    rt = SimpleNamespace(
        gateway=gateway or FakeGateway(),
        audit=FakeAudit(),
        orchestrator=orch or FakeOrchestrator(),
        health=None,
        night=None,
        reporter=None,
        notify=lambda: None,
    )
    return TelegramChat(hass, rt), rt  # type: ignore[arg-type]


def ev(text="pusti Dire Straits", chat=CHAT, mid=1, **extra: Any) -> Event:
    return Event(
        "telegram_text", {"text": text, "chat_id": chat, "message_id": mid, **extra}
    )


async def test_a_sentence_from_the_allowed_chat_reaches_the_agents_and_is_answered(
    hass,
) -> None:
    add_bot(hass)
    chat, rt = make(hass)
    await chat.on_event(ev())
    assert rt.orchestrator.asked == [("pusti Dire Straits", "telegram")]
    (ident, call), *_ = rt.gateway.calls
    assert ident.agent_id == "telegram"
    assert call.domain == "notify"
    assert call.service == "send_message"
    assert call.entity_ids == ["notify.dusan"]
    assert call.data["message"] == "Pustio sam Dire Straits."
    assert chat.handled == 1


async def test_another_chat_is_ignored_completely(hass) -> None:
    add_bot(hass)
    chat, rt = make(hass)
    await chat.on_event(ev(chat=999))
    assert rt.orchestrator.asked == []
    assert rt.gateway.calls == []
    assert chat.refused == 1


async def test_it_listens_to_nobody_when_the_allowed_chat_is_not_exactly_one(
    hass,
) -> None:
    add_bot(hass, chats=(CHAT, 5))
    chat, rt = make(hass)
    await chat.on_event(ev())
    assert rt.orchestrator.asked == []
    assert "više dozvoljenih" in chat.status()["why_not"]
    assert chat.status()["listening"] is False


async def test_it_does_not_listen_without_a_bot(hass) -> None:
    chat, rt = make(hass)
    await chat.on_event(ev())
    assert rt.gateway.calls == []
    assert chat.status()["listening"] is False


async def test_the_same_message_twice_is_answered_once(hass) -> None:
    add_bot(hass)
    chat, rt = make(hass)
    await chat.on_event(ev(mid=7))
    await chat.on_event(ev(mid=7))
    assert len(rt.orchestrator.asked) == 1


async def test_a_flood_is_cut_off(hass) -> None:
    add_bot(hass)
    chat, rt = make(hass)
    for i in range(14):
        await chat.on_event(ev(mid=100 + i))
    assert len(rt.orchestrator.asked) == 10
    assert any(r["event"] == "telegram_rate_limited" for r in rt.audit.rows)


async def test_a_sentence_nobody_understands_gets_an_honest_answer(hass) -> None:
    add_bot(hass)
    chat, rt = make(hass, orch=FakeOrchestrator(handled=False))
    await chat.on_event(ev("blablabla"))
    assert rt.gateway.calls[0][1].data["message"].startswith("Nisam razumeo")


async def test_commands_are_answered_without_the_agents(hass) -> None:
    add_bot(hass)
    chat, rt = make(hass)
    rt.health = SimpleNamespace(
        report=lambda: {"components": {"music": "ok", "mcp": "degraded"}}
    )
    rt.gateway.execute_enabled = True
    cmd = Event(
        "telegram_command",
        {"command": "/status", "args": [], "chat_id": CHAT, "message_id": 3},
    )
    await chat.on_event(cmd)
    assert rt.orchestrator.asked == []
    assert "Van reda: mcp" in rt.gateway.calls[0][1].data["message"]
    await chat.on_event(ev("veze", mid=4))
    assert "veze" not in rt.orchestrator.asked
    assert rt.gateway.calls[1][1].data["message"]


async def test_a_long_answer_is_cut_to_what_the_gateway_accepts(hass) -> None:
    add_bot(hass)
    chat, rt = make(hass, orch=FakeOrchestrator(text="x" * 900))
    await chat.on_event(ev())
    assert len(rt.gateway.calls[0][1].data["message"]) <= 480


async def test_a_failed_send_is_recorded_not_claimed(hass) -> None:
    add_bot(hass)
    gw = FakeGateway(ExecutionOutcome.FAILED, "telegram nedostupan")
    chat, rt = make(hass, gateway=gw)
    await chat.on_event(ev())
    assert chat.handled == 0
    assert "telegram nedostupan" in chat.status()["last_error"]
    assert any(r["event"] == "telegram_failed" for r in rt.audit.rows)


async def test_control_characters_and_secrets_do_not_get_through(hass) -> None:
    add_bot(hass)
    chat, rt = make(hass)
    await chat.on_event(ev("pusti\x00 pesmu\x07", mid=9))
    assert rt.orchestrator.asked[0][0] == "pusti  pesmu"
    long: Any = ev("a" * 1000, mid=10)
    await chat.on_event(long)
    assert len(rt.orchestrator.asked[1][0]) == 300
