"""Grounding in memory, learning from da/ne, intent guess, house summary."""

# ruff: noqa: S101, ANN, D101, E501
from __future__ import annotations

from types import SimpleNamespace

from custom_components.home_generative_agent.hga_new.confirm import Confirmations
from custom_components.home_generative_agent.hga_new.grounding import Grounding
from custom_components.home_generative_agent.hga_new.intent import IntentGuess
from custom_components.home_generative_agent.hga_new.memory import MemoryStore
from custom_components.home_generative_agent.hga_new.orchestrator import BrainReply
from custom_components.home_generative_agent.hga_new.overview import OverviewAgent
from custom_components.home_generative_agent.hga_new.situation import SituationAgent

from .test_hga_new_insight import make as make_insight


def hand(mem: MemoryStore, action: str, hour: int, n: int = 5) -> None:
    for i in range(n):
        mem.remember(
            "episodic",
            f"light.a: ručno {action} u {hour}:05",
            source="light engine",
            tags=["light", f"light:manual_{action}"],
            data={"hour": str(hour), "i": i},
        )


def test_a_known_habit_becomes_a_sourced_note() -> None:
    mem = MemoryStore(None)
    g = Grounding(mem)
    assert g.note("dark") is None
    hand(mem, "on", 17, 4)
    assert g.note("dark") is None  # too few to call it a habit
    hand(mem, "on", 17, 1)
    assert "17h" in (g.note("dark") or "")
    assert g.note("cold") is None


def test_two_refusals_stop_the_proposal_and_a_yes_resets_the_balance() -> None:
    g = Grounding(MemoryStore(None))
    g.tally("lampa je upaljena", yes=False)
    assert not g.declined("lampa je upaljena")
    g.tally("lampa je upaljena", yes=False)
    assert g.declined("lampa je upaljena")
    g.tally("lampa je upaljena", yes=True)
    g.tally("lampa je upaljena", yes=True)
    assert not g.declined("lampa je upaljena")
    assert len(g.answered()) == 1


async def test_situation_uses_the_habit_and_skips_a_refused_step() -> None:
    mem = MemoryStore(None)
    hand(mem, "on", 17)
    g = Grounding(mem)
    d = SimpleNamespace(lux=2.0, lamps=[{"entity": "light.a", "state": "off"}])
    hass = SimpleNamespace(
        states=SimpleNamespace(async_all=lambda _d: [], get=lambda _e: None)
    )
    env = SimpleNamespace(away=False, temperature=21.0, humidity=45.0, pm25=5.0)
    ag = SituationAgent(hass, lambda: env, lambda: d, g)  # type: ignore[arg-type]
    r = await ag.run("mrak je")
    assert "17h" in r.text
    assert "proposal" in r.data
    g.tally("lampa je upaljena", yes=False)
    g.tally("lampa je upaljena", yes=False)
    r = await ag.run("mrak je")
    assert "proposal" not in r.data
    assert "već odbio" in r.text


async def test_the_answer_to_a_proposal_is_remembered() -> None:
    mem = MemoryStore(None)
    calls: list[str] = []

    async def execute(_i, call) -> SimpleNamespace:
        calls.append(call.service)
        return SimpleNamespace(
            ok=True, outcome=SimpleNamespace(value="done"), detail=""
        )

    rt = SimpleNamespace(
        gateway=SimpleNamespace(async_execute=execute),
        audit=SimpleNamespace(record=lambda *_a, **_k: None),
        memory=mem,
    )
    conf = Confirmations(rt)
    prop = {
        "agent": "situation",
        "domain": "light",
        "service": "turn_off",
        "entity_ids": ["light.a"],
        "data": {},
        "summary": "lampa je ugašena",
    }
    conf.add(dict(prop))
    await conf.decide("no")
    conf.add(dict(prop))
    await conf.decide("no")
    assert conf.grounding.declined("lampa je ugašena")
    assert calls == []


def test_a_close_sentence_is_guessed_and_a_far_one_is_not() -> None:
    g = IntentGuess()
    assert g.best("jao baš mi je hladno večeras") == "hladno mi je"
    assert g.best("koliko je sati") is None
    assert g.best("pusti neku muziku") is None


async def test_the_yes_to_a_guess_answers_the_known_sentence() -> None:
    asked: list[str] = []

    async def handle_request(text, **_kw: object) -> BrainReply:
        asked.append(text)
        return BrainReply(handled=True, text="Odgovor.", data={})

    rt = SimpleNamespace(
        orchestrator=SimpleNamespace(handle_request=handle_request),
        audit=SimpleNamespace(record=lambda *_a, **_k: None),
    )
    conf = Confirmations(rt)
    reply = await IntentGuess().run("baš mi je hladno")
    assert reply.asked
    conf.add(reply.data["proposal"])
    assert await conf.decide("yes") == "Odgovor."
    assert asked == ["hladno mi je"]


async def test_the_house_summary_is_read_only_and_names_faults() -> None:
    lamp = SimpleNamespace(
        state="on", entity_id="light.a", attributes={"friendly_name": "Lampa A"}
    )
    hass = SimpleNamespace(states=SimpleNamespace(async_all=lambda _d: [lamp]))
    env = SimpleNamespace(
        away=True, temperature=21.0, humidity=35.0, pm25=7.0, outdoor_temperature=7.8
    )
    ag = OverviewAgent(
        hass,  # type: ignore[arg-type]
        lambda: env,
        lambda: SimpleNamespace(lux=90.0),
        lambda: {
            "distance_km": 68.1,
            "faults": ["Waveshare Voice"],
            "energy": ["od prošlog izveštaja: 1.00 kWh"],
        },
    )
    assert ag.wants("Kako je kuća?")
    assert not ag.wants("kako si")
    r = await ag.run("kako je kuća")
    assert "21 °C" in r.text
    assert "Napolju 7.8 °C" in r.text
    assert "Lampa A" in r.text
    assert "68.1 km" in r.text
    assert "Waveshare Voice" in r.text
    assert "Odsustvo je uključeno" in r.text
    assert "Od prošlog izveštaja: 1.00 kWh. Nisam" in r.text
    assert r.data["acted"] is False


async def test_the_review_lists_unheard_sentences_and_refusals(hass) -> None:
    ins, _ = make_insight(hass)
    mem = MemoryStore(None)
    ins._rt.memory = mem
    ins._rt.audit.records = lambda **_: [
        {"event": "orchestrator_unrouted", "text": "pusti neku muziku"}
    ]
    g = Grounding(mem)
    g.tally("lampa je upaljena", yes=False)
    lines = ins.review_lines()
    assert "pusti neku muziku" in lines[0]
    assert "odbio si" in lines[1]
