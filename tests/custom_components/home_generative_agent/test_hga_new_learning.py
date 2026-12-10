# ruff: noqa: S101
"""HGA NEW memory and learning: semantic recall, short-term, house, ledger, feedback."""

from __future__ import annotations

from typing import TYPE_CHECKING

from custom_components.home_generative_agent.hga_new.gateway import (
    AuditLog,
    ToolGateway,
    ToolPolicy,
)
from custom_components.home_generative_agent.hga_new.memory import (
    ExecutionLedger,
    HouseKnowledge,
    MemoryStore,
    SuggestionTracker,
    WorkingMemory,
    learned_notes,
    similarity,
)
from custom_components.home_generative_agent.hga_new.types import (
    AgentIdentity,
    PermissionLevel,
    ToolCall,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, ServiceCall

AGENT = AgentIdentity("test", PermissionLevel.CONTROLLED_EXECUTION)


def test_similarity_ignores_diacritics_synonyms_and_typos() -> None:
    assert similarity("ovlaživač", "ovlazivac") > 0.9
    assert similarity("humidifier", "ovlaživač vazduha") >= 0.5
    assert similarity("grejanje", "klima heating") >= 0.5
    assert similarity("ovlazivak", "ovlazivac") > 0.5  # a typo
    assert similarity("svetlo u kuhinji", "pesma Dire Straits") < 0.3


def test_recall_finds_serbian_without_diacritics() -> None:
    m = MemoryStore(None)
    m.remember("semantic", "Ovlaživač se gasi na 45 % vlažnosti", source="t")
    assert m.recall("ovlazivac vlaznosti")


def test_similar_finds_by_meaning_and_does_not_count_as_use() -> None:
    m = MemoryStore(None)
    item = m.remember("semantic", "Prečišćivač vazduha radi do 75 %", source="t")
    m.remember("semantic", "Muzika za večeru je Dire Straits", source="t")
    found = m.similar("purifier")
    assert found
    assert found[0][1].id == item.id
    assert item.uses == 0
    assert not m.similar("kvantna fizika")


def test_short_term_expires_and_repeated_notes_are_promoted() -> None:
    t = [0.0]
    w = WorkingMemory(ttl_s=100, clock=lambda: t[0])
    w.note("Korisnik često ručno gasi ovlaživač uveče")
    w.note("jednokratna stvar")
    t[0] = 10
    w.note("korisnik često ručno gasi ovlaživač uveče")
    w.note("Korisnik često ručno gasi ovlaživač uveče")
    store = MemoryStore(None)
    assert w.promote(store) == 1
    promoted = store.recall("ovlaživač", tags=["promoted"])
    assert promoted
    assert promoted[0].source.startswith("promoted from short-term")
    assert promoted[0].confidence < 0.8
    t[0] = 500
    assert w.recent() == []  # everything left has expired


def test_house_knowledge_learns_relations_and_rooms() -> None:
    m = MemoryStore(None)
    k = HouseKnowledge(m)
    n = k.learn_relations(
        {
            "pm25": "sensor.pm",
            "purifier": "fan.p",
            "humidity": "sensor.h",
            "humidifier": "humidifier.h",
        }
    )
    assert n == 2
    assert k.related("sensor.pm")[0]["to"] == "fan.p"
    k.learn_relations({"pm25": "sensor.pm", "purifier": "fan.p"})
    assert m.counts()["semantic"] == 2  # replaced, not duplicated
    m.remember(
        "semantic",
        "Prostorija Dnevna soba",
        source="r",
        tags=["house", "room", "room:dnevna soba"],
        data={"area": "Dnevna soba", "entities": ["light.a"]},
    )
    assert k.room_of("light.a") == "Dnevna soba"
    assert k.entities_in("Dnevna soba") == ["light.a"]
    assert k.room_of("light.zzz") is None


async def test_ledger_records_outcomes_with_expectation_and_learns(hass) -> None:
    calls: list[ServiceCall] = []

    async def turn_on(call: ServiceCall) -> None:
        calls.append(call)
        hass.states.async_set("light.x", "on")

    hass.services.async_register("light", "turn_on", turn_on)
    hass.states.async_set("light.x", "off")
    m = MemoryStore(None)
    ledger = ExecutionLedger(m)
    gw = ToolGateway(
        hass,
        ToolPolicy(protected=()),
        AuditLog(None),
        execute=True,
        verify_timeout_s=0.5,
    )
    gw.add_observer(ledger.record)
    for _ in range(3):
        hass.states.async_set("light.x", "off")
        await gw.async_execute(
            AGENT,
            ToolCall("light", "turn_on", ["light.x"], {}, task_id="t", reason="test"),
        )
    rows = m.recall("", tags=["execution", "tool:light.turn_on"])
    assert len(rows) == 3
    assert rows[0].data["expected"]["state"] == "on"
    assert rows[0].data["outcome"] == "verified"
    assert ledger.consolidate() == 1
    assert ledger.consolidate() == 1  # rewritten, not piled up
    learned = m.recall("", tags=["learned"])
    assert len(learned) == 1
    assert learned[0].data == {
        "tool": "light.turn_on",
        "entity": "light.x",
        "good": 3,
        "total": 3,
        "rate": 1.0,
        "recent_rate": 1.0,
        "stale": False,
    }


async def test_dry_runs_and_a_failing_observer_do_not_break_the_gateway(hass) -> None:
    async def noop(_: ServiceCall) -> None:
        return None

    hass.services.async_register("light", "turn_on", noop)
    hass.states.async_set("light.x", "off")
    m = MemoryStore(None)
    gw = ToolGateway(hass, ToolPolicy(protected=()), AuditLog(None), execute=False)
    gw.add_observer(ExecutionLedger(m).record)

    def broken(*_: object) -> None:
        msg = "x"
        raise RuntimeError(msg)

    gw.add_observer(broken)
    res = await gw.async_execute(
        AGENT, ToolCall("light", "turn_on", ["light.x"], {}, task_id="t")
    )
    assert res.outcome.value == "dry_run"
    assert m.counts()["episodic"] == 0


def test_approvals_rejections_and_feedback_are_remembered() -> None:
    m = MemoryStore(None)
    ledger = ExecutionLedger(m)
    ledger.record_decision(
        "c1", "lock.unlock", ["lock.door"], approved=False, by="marko"
    )
    ledger.record_decision(
        "c2", "lock.unlock", ["lock.door"], approved=False, by="marko"
    )
    ledger.record_decision("c3", "fan.turn_on", ["fan.p"], approved=True, by="marko")
    assert ledger.rejected_before("lock.unlock", "lock.door") == 2
    assert ledger.rejected_before("fan.turn_on", "fan.p") == 0
    ledger.record_feedback(
        "Ne diraj klimu noću", by="marko", positive=False, about="climate"
    )
    got = m.recall("klimu", tags=["feedback", "negative"])
    assert got
    assert got[0].source == "korisnik marko"


def test_ignored_suggestions_are_not_repeated() -> None:
    t = [1000.0]
    s = SuggestionTracker(clock=lambda: t[0])
    assert s.offer("open-window")
    assert not s.offer("open-window")  # not again within the hour
    for _ in range(3):
        t[0] += 4000
        assert s.offer("open-window")
        s.ignored("open-window")
    t[0] += 4000
    assert not s.offer("open-window")  # cooling down after three ignores
    t[0] += 8 * 24 * 3600
    assert s.offer("open-window")
    s.accepted("open-window")
    s.rejected("never-this")
    t[0] += 10 * 24 * 3600
    assert not s.offer("never-this")  # a "no" holds for a long while
    assert s.status()["never-this"]["rejected"] is True
    t[0] += 30 * 24 * 3600
    assert s.offer("never-this")  # but it is not for ever
    assert s.status()["never-this"]["rejected"] is False


async def test_memory_survives_a_restart(hass: HomeAssistant) -> None:
    m = MemoryStore(hass)
    m.remember("preference", "Ne pali klimu pre 7h", source="korisnik", key="k1")
    await m._store.async_save({"items": [i.as_dict() for i in m._items.values()]})
    again = MemoryStore(hass)
    await again.async_load()
    got = again.recall("klimu")
    assert got
    assert got[0].source == "korisnik"
    assert again.similar("klima ujutru")


def _episodes(m: MemoryStore, outcomes: list[str]) -> None:
    for o in outcomes:
        m.remember(
            "episodic",
            f"lights: light.turn_on light.x -> {o}",
            source="test",
            tags=["execution", "tool:light.turn_on", f"outcome:{o}"],
            data={"tool": "light.turn_on", "entities": ["light.x"], "outcome": o},
        )


def test_a_learned_fact_stops_holding_when_the_latest_outcomes_turn_bad() -> None:
    m = MemoryStore(None)
    ledger = ExecutionLedger(m)
    _episodes(m, ["verified"] * 7)
    ledger.consolidate()
    fact = m.recall("", tags=["learned"])[0]
    assert fact.data["stale"] is False
    _episodes(m, ["denied"] * 5)  # conditions changed
    ledger.consolidate()
    fact = m.recall("", tags=["learned"])[0]
    assert fact.data["stale"] is True
    assert "stale" in fact.tags
    assert "NE VAŽI VIŠE" in fact.text
    assert fact.confidence <= 0.2
    note = learned_notes(m, None, None, ["light.x"])
    assert any("više ne važi" in n for n in note)


def test_a_learned_fact_is_forgotten_when_its_evidence_is_gone() -> None:
    m = MemoryStore(None)
    ledger = ExecutionLedger(m)
    _episodes(m, ["verified"] * 4)
    ledger.consolidate()
    assert m.recall("", tags=["learned"])
    for item in m.recall("", tags=["execution"], kind="episodic", limit=100):
        m.forget(item.id)  # the episodes aged out
    ledger.consolidate()
    assert not m.recall("", tags=["learned"])
