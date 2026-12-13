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


async def test_a_sentence_nobody_owns_without_a_model_gets_an_honest_answer(
    hass,
) -> None:
    add_bot(hass)
    chat, rt = make(hass, orch=FakeOrchestrator(handled=False))
    await chat.on_event(ev("blablabla"))
    assert "ne mogu da razgovaram" in rt.gateway.calls[0][1].data["message"]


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


class FakeRouter:
    """A model router that answers with a fixed text or fails."""

    def __init__(self, text="", *, boom=False) -> None:
        self.text, self.boom = text, boom
        self.seen: list[Any] = []

    async def complete(self, profile, messages, **_: Any):
        self.seen.append((profile, messages))
        if self.boom:
            msg = "no model"
            raise RuntimeError(msg)
        return SimpleNamespace(result=SimpleNamespace(text=self.text))


async def test_the_answer_is_said_like_a_person_when_a_model_is_there(hass) -> None:
    add_bot(hass)
    chat, rt = make(hass, orch=FakeOrchestrator(text="Pustio sam Dire Straits."))
    rt.router = FakeRouter("Evo, pustio sam ti Dire Straits. Uživaj!")
    await chat.on_event(ev())
    assert rt.gateway.calls[0][1].data["message"].startswith("Evo, pustio sam ti")
    assert chat.status()["humanized"] == 1
    # what the model gets: the question and the plain answer, nothing else
    assert "Dire Straits" in rt.router.seen[0][1][1]["content"]


async def test_a_rewrite_that_changes_a_number_is_thrown_away(hass) -> None:
    add_bot(hass)
    chat, rt = make(hass, orch=FakeOrchestrator(text="Glasnoća je 30."))
    rt.router = FakeRouter("Glasnoća je sada 40, taman.")
    await chat.on_event(ev("glasnoća na 30"))
    assert rt.gateway.calls[0][1].data["message"] == "Glasnoća je 30."
    assert chat.status()["humanized"] == 0


async def test_without_a_model_or_when_it_fails_the_plain_answer_goes_out(
    hass,
) -> None:
    add_bot(hass)
    chat, rt = make(hass)
    rt.router = FakeRouter(boom=True)
    await chat.on_event(ev())
    assert rt.gateway.calls[0][1].data["message"] == "Pustio sam Dire Straits."
    chat2, rt2 = make(hass)
    await chat2.on_event(ev(mid=5))
    assert rt2.gateway.calls[0][1].data["message"] == "Pustio sam Dire Straits."


async def test_an_empty_or_far_too_long_rewrite_is_not_used(hass) -> None:
    add_bot(hass)
    for bad in ("", "x" * 900):
        chat, rt = make(hass)
        rt.router = FakeRouter(bad)
        await chat.on_event(ev(mid=hash(bad) % 1000))
        assert rt.gateway.calls[0][1].data["message"] == "Pustio sam Dire Straits."


def _talk(hass, answer, *, status=None, boom=False) -> tuple[Any, Any]:
    add_bot(hass)
    chat, rt = make(hass, orch=FakeOrchestrator(handled=False))
    rt.router = FakeRouter(answer, boom=boom)
    rt.status = lambda: (
        status
        or {
            "environment": {
                "pm25": 148,
                "outdoor_pm25": 41.2,
                "temperature": 22.5,
                "humidity": 40,
                "air": "hazardous",
                "outdoor_temperature": 7.8,
                "purifier_pct": 75,
                "advice": ["keep_windows_closed"],
            },
            "kitchen": {"lights_on": True, "brightness_pct": 30, "present": False},
            "night": {"active": False},
            "health": {"components": {"music": "ok", "mcp": "degraded"}},
        }
    )
    rt.memory = SimpleNamespace(
        recall=lambda *_, **__: [SimpleNamespace(text="Voli Pink Floyd uvece")]
    )
    return chat, rt


async def test_a_free_question_is_answered_from_the_brains_facts(hass) -> None:
    chat, rt = _talk(hass, "Vazduh je loš, PM2.5 je 148, drži prozore zatvorene.")
    await chat.on_event(ev("kako je vazduh kod nas", mid=21))
    sent = rt.gateway.calls[0][1].data["message"]
    assert sent.startswith("Vazduh je loš")
    system = rt.router.seen[0][1][0]["content"]
    assert "PM2.5 unutra 148" in system
    assert "Temperatura napolju je 7.8" in system
    assert "van reda: mcp" in system
    assert "Pink Floyd" in system  # a matching memory
    assert chat.status()["chat_answered"] == 1
    # said by the model already: it is not rewritten a second time
    assert len(rt.router.seen) == 1


async def test_a_made_up_number_is_not_sent(hass) -> None:
    chat, rt = _talk(hass, "PM2.5 je 999, užas.")
    await chat.on_event(ev("kako je vazduh", mid=22))
    assert rt.gateway.calls[0][1].data["message"].startswith("Tu nisam siguran")
    assert chat.status()["chat_rejected"] == 1


async def test_the_chat_never_claims_to_have_done_something(hass) -> None:
    chat, rt = _talk(hass, "Naravno, ugasio sam svetlo u kuhinji.")
    await chat.on_event(ev("ugasi mi svetlo", mid=23))
    assert "ugasio sam" not in rt.gateway.calls[0][1].data["message"]
    assert rt.gateway.calls[0][1].data["message"].startswith("Tu nisam siguran")


async def test_the_chat_remembers_the_last_turns(hass) -> None:
    chat, rt = _talk(hass, "Ćao! Sve je u redu.")
    await chat.on_event(ev("ćao", mid=24))
    await chat.on_event(ev("kako si", mid=25))
    roles = [m["role"] for m in rt.router.seen[1][1]]
    assert roles == ["system", "user", "assistant", "user"]


async def test_a_broken_status_does_not_break_the_chat(hass) -> None:
    add_bot(hass)
    chat, rt = make(hass, orch=FakeOrchestrator(handled=False))
    rt.router = FakeRouter("Ćao!")

    def boom() -> dict:
        msg = "no status"
        raise RuntimeError(msg)

    rt.status = boom
    await chat.on_event(ev("ćao", mid=26))
    assert rt.gateway.calls[0][1].data["message"].startswith("Tu nisam siguran")


PROPOSAL = {
    "agent": "situation",
    "domain": "light",
    "service": "turn_off",
    "entity_ids": ["light.a"],
    "data": {},
    "summary": "lampa je ugašena",
}


def press(data: str, mid: int = 50) -> Event:
    return Event("telegram_callback", {"data": data, "chat_id": CHAT, "id": str(mid)})


async def test_a_proposal_goes_out_with_da_ne_buttons(hass) -> None:
    add_bot(hass)
    orch = FakeOrchestrator("Jako je svetlo.")
    orch.reply.data = {"proposal": dict(PROPOSAL)}
    chat, rt = make(hass, orch=orch)
    await chat.on_event(ev())
    (_, call), *_ = rt.gateway.calls
    assert (call.domain, call.service) == ("telegram_bot", "send_message")
    assert call.data["inline_keyboard"] == ["Da:/hga_da", "Ne:/hga_ne"]
    assert call.data["message"].endswith("Odgovori da ili ne.")
    assert "target" not in call.data


async def test_when_buttons_fail_the_plain_message_still_goes_out(hass) -> None:
    add_bot(hass)
    orch = FakeOrchestrator("Jako je svetlo.")
    orch.reply.data = {"proposal": dict(PROPOSAL)}
    gw = FakeGateway()
    chat, _rt = make(hass, gateway=gw, orch=orch)
    real = gw.async_execute

    async def flaky(ident: Any, call: Any, **kw: Any) -> Any:
        res = await real(ident, call, **kw)
        if call.domain == "telegram_bot":
            res.ok = False
            res.detail = "refused"
        return res

    gw.async_execute = flaky  # type: ignore[method-assign]
    await chat.on_event(ev())
    assert [c.domain for _, c in gw.calls] == ["telegram_bot", "notify"]


async def test_the_da_button_runs_the_step_and_the_ne_button_drops_it(hass) -> None:
    add_bot(hass)
    chat, rt = make(hass)
    chat.confirm.add(dict(PROPOSAL))
    await chat.on_event(press("/hga_da"))
    domains = [(c.domain, c.service) for _, c in rt.gateway.calls]
    assert domains[0] == ("light", "turn_off")
    chat.confirm.add(dict(PROPOSAL))
    before = len(rt.gateway.calls)
    await chat.on_event(press("/hga_ne", mid=51))
    assert [c.domain for _, c in rt.gateway.calls[before:]] == ["notify"]


async def test_a_button_with_nothing_waiting_says_it_expired(hass) -> None:
    add_bot(hass)
    chat, rt = make(hass)
    await chat.on_event(press("/hga_da"))
    (_, call), *_ = rt.gateway.calls
    assert "istekao" in call.data["message"]
    assert [c.domain for _, c in rt.gateway.calls] == ["notify"]


async def test_a_button_from_another_chat_is_ignored(hass) -> None:
    add_bot(hass)
    chat, rt = make(hass)
    chat.confirm.add(dict(PROPOSAL))
    await chat.on_event(
        Event("telegram_callback", {"data": "/hga_da", "chat_id": 999, "id": "1"})
    )
    assert rt.gateway.calls == []
    assert chat.confirm.waiting()
