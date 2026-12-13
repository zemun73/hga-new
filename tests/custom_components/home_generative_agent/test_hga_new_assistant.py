"""The assistant understands free sentences; it only talks, reads and proposes."""

# ruff: noqa: S101, ANN002, ANN003, ANN202, PLC0415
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
    assert "Nepoznat" in await a.run_tool("turn_on", {})
    assert "ne postoji" in await a.run_tool("state", {"entity_id": "light.x"})


async def test_history_tool_summarises_numbers_and_states(hass) -> None:
    hass.states.async_set("sensor.t", "21", {})
    hass.states.async_set("light.x", "on", {})
    a, _ = make(hass)

    async def fetch(entity_id, _hours):
        if entity_id == "sensor.t":
            return [("10:00", "19"), ("11:00", "23.5")]
        return [("10:00", "off"), ("11:00", "on")]

    a._fetch_history = fetch
    nums = await a.run_tool("history", {"entity_id": "sensor.t", "hours": 6})
    assert "min 19" in nums
    assert "max 23.5" in nums
    states = await a.run_tool("history", {"entity_id": "light.x"})
    assert "11:00 on" in states
    assert "ne postoji" in await a.run_tool("history", {"entity_id": "light.no"})

    async def boom(*_a):
        raise RuntimeError

    a._fetch_history = boom
    assert "nije dostupna" in await a.run_tool("history", {"entity_id": "sensor.t"})


async def test_rooms_and_rules_tools(hass) -> None:
    a, _ = make(hass)
    assert await a.run_tool("rooms", {}) == "Sobe: nema."
    assert "ne postoji" in await a.run_tool("rooms", {"query": "kuhinja"})
    calls = []

    def describe(domain, service, ids, agent):
        calls.append((domain, service, ids, agent))
        bad = ["light.wiz_x"] if "light.wiz_x" in ids else []
        return {"level": "CONTROLLED_EXECUTION", "risk": "LOW", "protected": bad}

    a._rt.gateway = SimpleNamespace(describe_rule=describe)
    ok = await a.run_tool("rules", {"domain": "light", "service": "turn_on"})
    assert "CONTROLLED_EXECUTION" in ok
    no = await a.run_tool(
        "rules", {"domain": "light", "service": "turn_on", "entity_id": "light.wiz_x"}
    )
    assert "Zaštićeno" in no
    assert calls[-1][3] == "situation"


async def test_a_proposal_the_gateway_would_refuse_is_dropped(hass) -> None:
    hass.states.async_set("light.wiz_x", "off", {})
    hass.states.async_set("light.ok", "off", {})
    a, _ = make(hass)
    a._rt.gateway = SimpleNamespace(
        describe_rule=lambda _d, _s, ids, _a: {
            "protected": [i for i in ids if "wiz" in i]
        }
    )
    base = {"domain": "light", "service": "turn_on", "summary": "x"}
    assert a.check_proposal({**base, "entity_ids": ["light.wiz_x"]}) is None
    assert a.check_proposal({**base, "entity_ids": ["light.ok"]}) is not None


async def test_analysis_questions_use_the_reasoning_model_with_a_daily_cap(
    hass,
) -> None:
    profiles = []

    class R(Router):
        async def complete(self, profile, messages, **kw):
            profiles.append(str(profile))
            return await super().complete(profile, messages, **kw)

    a, _ = make(hass)
    a._rt.router = R(*[reply("U redu.")] * 30)
    await a.reply("zasto je hladno")
    await a.reply("koliko je sati")
    assert profiles == ["reasoning", "fast"]
    assert a.status()["heavy_used"] == 1
    a.heavy_used = 20
    await a.reply("zasto je hladno")
    assert profiles[-1] == "fast"


async def test_a_missing_reasoning_model_falls_back_to_fast(hass) -> None:
    class R(Router):
        async def complete(self, profile, messages, **kw):
            if str(profile) == "reasoning":
                raise RuntimeError
            return await super().complete(profile, messages, **kw)

    a, _ = make(hass)
    a._rt.router = R(reply("Dobro."))
    assert (await a.reply("analiziraj trend"))[0] == "Dobro."


def test_questions_about_the_past_are_not_the_air_agents() -> None:
    from custom_components.home_generative_agent.hga_new.orchestrator import (
        is_air_question,
    )

    assert is_air_question("kolika je temperatura u sobi")
    assert not is_air_question("kolika je bila najviša temperatura u dnevnoj sobi")
    assert not is_air_question("kakva je bila vlažnost sinoć")
    assert not is_air_question("koja je prosečna temperatura u poslednjih 6 sati")


async def test_the_snapshot_names_the_room_sensors(hass) -> None:
    a, router = make(hass, reply("Ok."))
    await a.reply("kolika je bila najviša temperatura")
    system = router.seen[0][0]["content"]
    assert "sensor.smart_ir_with_t_h_sensor_temperature" in system
    assert "sensor.t_h_sensor_temperature" in system


async def test_search_finds_by_any_word_and_alias(hass) -> None:
    hass.states.async_set(
        "sensor.smart_ir_with_t_h_sensor_temperature",
        "21.3",
        {"friendly_name": "Smart IR Temperature"},
    )
    a, _ = make(hass)
    out = await a.run_tool("search", {"query": "dnevna soba temperatura"})
    assert "sensor.smart_ir_with_t_h_sensor_temperature" in out


async def test_after_three_tool_rounds_the_model_is_told_to_answer(hass) -> None:
    hass.states.async_set("sensor.t", "21.3", {})
    tool = {"name": "state", "args": {"entity_id": "sensor.t"}}
    a, router = make(
        hass,
        reply(tool=tool),
        reply(tool=tool),
        reply(tool=tool),
        reply("Sada je 21.3 stepena."),
    )
    say, _ = await a.reply("koliko je u sobi")
    assert "21.3" in say
    assert "Alata više nema" in router.seen[3][-1]["content"]
