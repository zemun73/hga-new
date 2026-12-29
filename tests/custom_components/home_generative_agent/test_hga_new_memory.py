"""HGA NEW memory: recall, replacement, validation, decay, bounds, redaction."""

from __future__ import annotations

from datetime import timedelta

import pytest

from custom_components.home_generative_agent.hga_new.memory import MemoryStore
from custom_components.home_generative_agent.hga_new.types import utcnow


def test_remember_requires_text_source_and_known_kind() -> None:
    m = MemoryStore(None)
    with pytest.raises(ValueError, match="unknown memory kind"):
        m.remember("dream", "x", source="t")
    with pytest.raises(ValueError, match="needs text and a source"):
        m.remember("semantic", "x", source=" ")
    with pytest.raises(ValueError, match="needs text and a source"):
        m.remember("semantic", " ", source="t")


def test_secrets_are_redacted_before_storing() -> None:
    m = MemoryStore(None)
    item = m.remember(
        "semantic",
        "poziv sa Bearer abcdefghijklmnop",
        source="t",
        data={"api_key": "supersecret", "ok": 1},
    )
    assert "abcdefghijklmnop" not in item.text
    assert item.data == {"api_key": "**redacted**", "ok": 1}


def test_key_replaces_the_old_memory() -> None:
    m = MemoryStore(None)
    m.remember("semantic", "granica 45", source="a", key="humidity")
    m.remember("semantic", "granica 47", source="b", key="humidity")
    assert m.counts()["semantic"] == 1
    assert "47" in m.recall("granica")[0].text


def test_recall_ranks_by_overlap_and_filters_by_kind_and_tags() -> None:
    m = MemoryStore(None)
    m.remember("episodic", "prečišćivač 75 verified", source="t", tags=["fan"])
    m.remember("episodic", "klima heat executed", source="t", tags=["climate"])
    m.remember("preference", "klima uveče 23", source="t", tags=["climate"])
    assert [i.text for i in m.recall("klima", kind="episodic")] == [
        "klima heat executed"
    ]
    assert len(m.recall("klima", tags=["climate"])) == 2
    assert m.recall("nepostojeće") == []
    assert len(m.recall("")) == 3  # no query: everything, best first


def test_recall_counts_as_use() -> None:
    m = MemoryStore(None)
    item = m.remember("episodic", "nešto", source="t")
    m.recall("nešto")
    assert item.uses == 1
    assert item.last_used is not None


def test_contradiction_lowers_confidence_and_forgets() -> None:
    m = MemoryStore(None)
    item = m.remember("semantic", "tvrdnja", source="t", confidence=0.6)
    m.contradict(item.id)
    assert m.get(item.id) is not None  # 0.3: still above the floor
    m.contradict(item.id)
    assert m.get(item.id) is None
    other = m.remember("semantic", "druga", source="t", confidence=0.5)
    m.reinforce(other.id, 0.9)
    assert other.confidence == 1.0


def test_decay_drops_only_old_unused_episodes() -> None:
    m = MemoryStore(None, episodic_days=30)
    old_unused = m.remember("episodic", "staro", source="t")
    old_used = m.remember("episodic", "staro korišćeno", source="t")
    fact = m.remember("semantic", "činjenica", source="t")
    fresh = m.remember("episodic", "sveže", source="t")
    long_ago = (utcnow() - timedelta(days=40)).isoformat()
    for it in (old_unused, old_used, fact):
        it.created = long_ago
    old_used.uses = 2
    assert m.decay() == 1
    assert m.get(old_unused.id) is None
    assert all(m.get(i.id) for i in (old_used, fact, fresh))


def test_store_is_bounded_and_keeps_facts_over_episodes() -> None:
    m = MemoryStore(None, max_items=5)
    fact = m.remember("semantic", "pravilo", source="t")
    for n in range(10):
        m.remember("episodic", f"događaj {n}", source="t")
    assert sum(m.counts().values()) == 5
    assert m.get(fact.id) is not None


def test_forget() -> None:
    m = MemoryStore(None)
    item = m.remember("semantic", "x1", source="t")
    assert m.forget(item.id)
    assert not m.forget(item.id)


def test_recall_finds_synonyms_and_spelling_without_a_shared_word() -> None:
    m = MemoryStore(None)
    m.remember("semantic", "ovlaživač je preglasan noću", source="t")
    m.remember("semantic", "voli džez uveče", source="t")
    hits = m.recall("humidifier", limit=5)
    assert [h.text for h in hits] == ["ovlaživač je preglasan noću"]
    assert m.recall("potpuno nepovezano pitanje") == []


def test_a_rule_the_person_stated_outlives_learned_notes_when_full() -> None:
    m = MemoryStore(None, max_items=3)
    rule = m.remember("preference", "ne gasi lampu", source="korisnik test")
    for n in range(4):
        m.remember("preference", f"naučeno {n}", source="light engine")

    assert m.get(rule.id) is not None
    assert m.counts()["preference"] == 3


def test_recall_quiet_does_not_count_as_use() -> None:
    store = MemoryStore(None)
    item = store.remember(
        "preference", "Lampa 1 svetli 30%", source="light engine", tags=["light"]
    )
    before = (item.uses, item.last_used, dict(store.stats))
    found = store.recall_quiet("", tags=["light"], limit=5)
    assert [i.id for i in found] == [item.id]
    assert (item.uses, item.last_used, dict(store.stats)) == before
    store.recall("lampa", limit=5)
    assert item.uses == before[0] + 1


def test_repeated_routine_records_are_tidied() -> None:
    mem = MemoryStore(None)
    for n in range(30):
        mem.remember(
            "episodic",
            f"lights: light.turn_on light.a -> verified {n}",
            source="test",
            tags=["execution", "tool:light.turn_on", "entity:light.a"],
        )
    mem.remember("episodic", "nešto važno", source="test", tags=["feedback"])
    mem.remember(
        "episodic",
        "climate: off -> verified",
        source="test",
        tags=["execution", "tool:climate.set_hvac_mode", "entity:climate.a"],
    )
    assert mem.decay() == 10
    assert len(mem.export()) == 22
    assert any(i["text"].endswith("verified 29") for i in mem.export())
    assert not any(i["text"].endswith("verified 0") for i in mem.export())
