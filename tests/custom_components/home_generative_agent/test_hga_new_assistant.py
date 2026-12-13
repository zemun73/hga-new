"""The assistant understands free sentences; it only talks, reads and proposes."""

# ruff: noqa: S101, ANN, E501, SLF001
from __future__ import annotations

import json
from types import SimpleNamespace

from custom_components.home_generative_agent.hga_new.assistant import Assistant, parse


class Router:
    """A scripted model."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    async def complete(self, _profile, messages, **_kw: object):
        self.seen.append(list(messages))
        text = self.replies.pop(0) if self.replies else ""
        return SimpleNamespace(result=SimpleNamespace(text=text))


def reply(say="", tool=None, propose=None) -> str:
    return json.dumps({"say": say, "tool": tool, "propose": propose})


def make(hass, *replies: str, away: bool = True):
    router = Router(*replies)
    rt = SimpleNamespace(
        router=router,
        memory=None,
        audit=SimpleNamespace(records=lambda **_: [], record=lambda *_a, **_k: None),
        insight=SimpleNamespace(distance_km=68.1),
        watch=SimpleNamespace(status=lambda: {"reported_down": {}}),
        status=lambda: {
            "environment": {"away": away, "pm25": 7.0, "temperature": 21.0}
        },
    )
    return Assistant(rt, hass), router


def test_parse_handles_fences_and_noise() -> None:
    assert parse('```json\n{"say": "a"}\n```') == {"say": "a"}
    assert parse('evo: {"say": "b"} gotovo') == {"say": "b"}
    assert parse("nema json") is None
    assert parse("[1]") is None


async def test_the_snapshot_reaches_the_model_with_away_and_distance(hass) -> None:
    a, router = make(hass, reply("Odsustvo je uključeno, a udaljen si 68.1 km."))
    say, prop = await a.reply("gde sam i da li je odsustvo uključeno")
    assert "68.1" in say
    assert prop is None
    system = router.seen[0][0]["content"]
    assert "Režim odsustva je uključen" in system
    assert "68.1 km" in system


async def test_a_tool_round_then_an_answer(hass) -> None:
    hass.states.async_set(
        "sensor.balkon_temperatura", "4.5", {"friendly_name": "Balkon temperatura"}
    )
    a, router = make(
        hass,
        reply(tool={"name": "search", "args": {"query": "balkon temperatura"}}),
        reply("Na balkonu je 4.5 stepeni."),
    )
    say, _ = await a.reply("koliko je na balkonu")
    assert "4.5" in say
    assert a.tool_calls == 1
    assert "sensor.balkon_temperatura" in router.seen[1][-1]["content"]


async def test_an_invented_number_or_a_claim_is_thrown_away(hass) -> None:
    a, router = make(hass, reply("Napolju je 17 stepeni."))
    say, _prop = await a.reply("kolika je temperatura napolju")
    assert say.startswith("Tu nisam siguran")
    assert a.rejected == 1
    assert len(router.seen) == 1  # no second model call
    a2, _ = make(hass, reply("Upalio sam lampu."))
    assert (await a2.reply("upali lampu"))[0].startswith("Tu nisam siguran")


async def _coro(value: str) -> str:
    return value


async def test_a_good_proposal_is_checked_and_returned(hass) -> None:
    hass.states.async_set("light.lampa2", "off")
    prop = {
        "domain": "light",
        "service": "turn_on",
        "entity_ids": ["light.lampa2"],
        "data": {"brightness_pct": 40, "rm_rf": 1},
        "summary": "lampa 2 je upaljena",
    }
    a, _ = make(hass, reply("Mogu da upalim lampu 2.", propose=prop))
    _say, got = await a.reply("upali lampu 2")
    assert got["agent"] == "assistant"
    assert got["data"] == {"brightness_pct": 40}
    assert got["entity_ids"] == ["light.lampa2"]


async def test_unsafe_proposals_are_dropped(hass) -> None:
    hass.states.async_set("input_boolean.rezim_odsustva", "on")
    hass.states.async_set("light.lampa2", "off")
    hass.states.async_set("climate.ac", "off")
    a, _ = make(hass)
    ok = {"domain": "light", "service": "turn_on", "entity_ids": ["light.lampa2"]}
    assert a.check_proposal(ok) is not None
    bad = [
        {
            "domain": "input_boolean",
            "service": "turn_off",
            "entity_ids": ["input_boolean.rezim_odsustva"],
        },
        {"domain": "climate", "service": "turn_on", "entity_ids": ["climate.ac"]},
        {"domain": "light", "service": "toggle", "entity_ids": ["light.lampa2"]},
        {"domain": "light", "service": "turn_on", "entity_ids": ["light.nepostoji"]},
        {"domain": "light", "service": "turn_on", "entity_ids": ["fan.x"]},
        {"domain": "light", "service": "turn_on", "entity_ids": []},
        {"domain": "light", "service": "turn_on", "entity_ids": ["light.lampa2"] * 5},
        "text",
    ]
    for p in bad:
        assert a.check_proposal(p) is None, p


async def test_a_reply_without_json_is_taken_as_plain_text(hass) -> None:
    a, _ = make(hass, "Odsustvo je uključeno.")
    assert (await a.reply("bilo šta"))[0] == "Odsustvo je uključeno."
    a2, _ = make(hass, "Napolju je 17 stepeni.")
    assert (await a2.reply("bilo šta"))[0].startswith("Tu nisam siguran")


async def test_tools_are_read_only_and_redacted(hass) -> None:
    a, _ = make(hass)
    assert "Nepoznat" in a.run_tool("turn_on", {})
    assert "ne postoji" in a.run_tool("state", {"entity_id": "light.x"})
