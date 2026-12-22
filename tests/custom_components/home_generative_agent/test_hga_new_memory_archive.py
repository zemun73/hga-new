# ruff: noqa: S101
"""HGA NEW memory archive: nothing is lost, search, restore, duplicates, recovery."""

from __future__ import annotations

import json
from datetime import timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from custom_components.home_generative_agent.hga_new.environment.policy import AirPolicy
from custom_components.home_generative_agent.hga_new.logic.climate import (
    seed_climate_knowledge,
)
from custom_components.home_generative_agent.hga_new.memory import (
    MemoryArchive,
    MemoryStore,
)
from custom_components.home_generative_agent.hga_new.memory.knowledge import (
    HouseKnowledge,
)
from custom_components.home_generative_agent.hga_new.memory.store import (
    STORAGE_KEY,
    MemoryItem,
)
from custom_components.home_generative_agent.hga_new.runtime import remember_rules
from custom_components.home_generative_agent.hga_new.types import utcnow

if TYPE_CHECKING:
    from pathlib import Path

    from homeassistant.core import HomeAssistant


def _store(tmp_path: Path, **kwargs: Any) -> MemoryStore:
    return MemoryStore(None, archive=MemoryArchive(tmp_path), **kwargs)


def _lines(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "memory-archive.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def test_without_archive_the_old_behaviour_is_unchanged() -> None:
    m = MemoryStore(None, max_items=3)
    for n in range(5):
        m.remember("episodic", f"zapis {n}", source="t")
    assert len(m.export()) == 3
    assert m._outbox == []
    assert m.search_archive("zapis") == []


def test_archive_does_not_change_which_records_stay_active(tmp_path: Path) -> None:
    plain, kept = MemoryStore(None, max_items=20), _store(tmp_path, max_items=20)
    for n in range(100):
        for m in (plain, kept):
            m.remember(
                ("episodic", "semantic", "preference")[n % 3],
                f"zapis {n}",
                source="korisnik a" if n % 7 == 0 else "engine",
                confidence=(n % 10) / 10,
            )
    assert [i.text for i in plain.recall("zapis", limit=50)] == [
        i.text for i in kept.recall("zapis", limit=50)
    ]


def test_limit_archives_the_whole_original_record(tmp_path: Path) -> None:
    m = _store(tmp_path, max_items=1)
    first = m.remember(
        "episodic",
        "čišćenje vazduha — šđčćž",
        source="engine",
        tags=["Fan"],
        data={"pm": 41, "nested": {"a": [1, 2]}},
    )
    original = first.as_dict()
    m.remember("episodic", "drugi", source="engine")
    m.drain_archive()
    (line,) = _lines(tmp_path)
    assert line["item"] == original  # id, text, metadata and timestamps
    assert line["reason"] == "limit"


@pytest.mark.parametrize("total", [1500, 10_000])
def test_more_than_a_thousand_records_none_lost(tmp_path: Path, total: int) -> None:
    m = _store(tmp_path, max_items=1000)
    ids = {
        m.remember("episodic", f"događaj broj {n}", source="t").id for n in range(total)
    }
    m.drain_archive()
    active = {i["id"] for i in m.export()}
    archived = {line["item"]["id"] for line in _lines(tmp_path)}
    assert len(active) == 1000
    assert len(archived) == total - 1000
    assert active | archived == ids
    assert not active & archived


def test_every_way_out_of_the_active_set_is_archived(tmp_path: Path) -> None:
    m = _store(tmp_path)
    old = m.remember("episodic", "staro", source="t")
    old.created = (utcnow() - timedelta(days=60)).isoformat()
    replaced = m.remember("semantic", "granica 45", source="t", key="h")
    m.remember("semantic", "granica 47", source="t", key="h")
    weak = m.remember("semantic", "slabo", source="t", confidence=0.3)
    m.contradict(weak.id)
    gone = m.remember("preference", "zaboravi me", source="t")
    assert m.forget(gone.id)
    assert m.decay() == 1
    m.drain_archive()
    assert {line["item"]["id"]: line["reason"] for line in _lines(tmp_path)} == {
        replaced.id: "replaced",
        weak.id: "contradicted",
        gone.id: "forgotten",
        old.id: "decay",
    }


def test_search_finds_archived_and_hides_forgotten(tmp_path: Path) -> None:
    m = _store(tmp_path, max_items=1)
    m.remember("episodic", "ovlaživač uključen noću", source="t")
    secret = m.remember("preference", "ovlaživač tajna", source="t")
    m.forget(secret.id)
    m.remember("episodic", "nešto drugo", source="t")
    # found both while still queued and after it reached the file
    for _ in range(2):
        assert [r["text"] for r in m.search_archive("ovlazivac")] == [
            "ovlaživač uključen noću"
        ]
        m.drain_archive()
    assert len(m.search_archive("ovlazivac", include_forgotten=True)) == 2
    assert m.search_archive("ovlazivac", kind="semantic") == []


def test_reactivate_keeps_identity_and_makes_no_duplicates(tmp_path: Path) -> None:
    m = _store(tmp_path, max_items=2)
    first = m.remember("episodic", "vratiti me", source="t", data={"k": 1})
    original = first.as_dict()
    m.remember("episodic", "b", source="t")
    m.remember("episodic", "c", source="t")
    m.drain_archive()
    back = m.reactivate(original["id"])
    again = m.reactivate(original["id"])
    assert again is back
    for field in ("id", "kind", "text", "source", "data", "created", "tags"):
        assert back.as_dict()[field] == original[field]
    assert [i["id"] for i in m.export()].count(back.id) == 1
    assert len(m.export()) == 2  # the limit holds; another one was archived
    assert m.search_archive("vratiti") == []  # active records are not repeated
    m.drain_archive()
    all_ids = {i["id"] for i in m.export()} | {
        line["item"]["id"] for line in _lines(tmp_path)
    }
    assert len(all_ids) == 3


def test_repeated_writes_add_no_lines(tmp_path: Path) -> None:
    archive = MemoryArchive(tmp_path)
    m = MemoryStore(None, max_items=1, archive=archive)
    m.remember("episodic", "a", source="t")
    m.remember("episodic", "b", source="t")
    queued = list(m._outbox)
    m.drain_archive()
    assert archive.append(queued) == 0
    assert MemoryArchive(tmp_path).append(queued) == 0  # also after a restart
    assert len(_lines(tmp_path)) == 1


def test_reactivate_refuses_conflicts_forgotten_and_unknown(tmp_path: Path) -> None:
    m = _store(tmp_path)
    old = m.remember("semantic", "granica 45", source="t", key="h")
    m.remember("semantic", "granica 47", source="t", key="h")
    with pytest.raises(ValueError, match="same key"):
        m.reactivate(old.id)
    gone = m.remember("semantic", "x", source="t")
    m.forget(gone.id)
    with pytest.raises(ValueError, match="forgotten"):
        m.reactivate(gone.id)
    assert m.reactivate(gone.id, include_forgotten=True).text == "x"
    with pytest.raises(ValueError, match="no archived memory"):
        m.reactivate("nepostojeci")


def test_failed_write_keeps_records_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = MemoryArchive(tmp_path)
    m = MemoryStore(None, max_items=1, archive=archive)
    real = archive._write

    def full_disk(_data: bytes) -> None:
        msg = "No space left on device"
        raise OSError(msg)

    monkeypatch.setattr(archive, "_write", full_disk)
    for n in range(5):
        m.remember("episodic", f"zapis {n}", source="t")
    assert m.drain_archive() == 0
    assert len(m._payload()["outbox"]) == 4
    assert len(m.search_archive("zapis")) == 4  # still searchable
    monkeypatch.setattr(archive, "_write", real)
    assert m.drain_archive() == 4
    assert "outbox" not in m._payload()
    assert len(_lines(tmp_path)) == 4


def test_torn_line_is_kept_and_does_not_damage_the_next(tmp_path: Path) -> None:
    m = _store(tmp_path, max_items=1)
    m.remember("episodic", "prvi", source="t")
    m.remember("episodic", "drugi", source="t")
    m.drain_archive()
    path = tmp_path / "memory-archive.jsonl"
    torn = b'{"reason": "limit", "item": {"id": "po'
    path.write_bytes(path.read_bytes() + torn)
    reopened = MemoryStore(None, max_items=1, archive=MemoryArchive(tmp_path))
    reopened.remember("episodic", "treci", source="t")
    reopened.remember("episodic", "cetvrti", source="t")
    reopened.drain_archive()
    texts = [e["item"]["text"] for e in MemoryArchive(tmp_path).entries()]
    assert sorted(texts) == ["prvi", "treci"]
    assert torn in path.read_bytes()  # nothing is ever removed


async def test_restart_with_unwritten_records_and_damaged_entries(
    hass: HomeAssistant, hass_storage: dict[str, Any], tmp_path: Path
) -> None:
    good = {"kind": "semantic", "text": "dobar", "source": "t", "id": "g1"}
    bad = {"kind": "semantic", "text": "nepoznato polje", "id": "b1", "x": 1}
    odd = {"kind": "dream", "text": "nepoznata vrsta", "source": "t", "id": "b2"}
    queued = {
        "reason": "limit",
        "archived_at": "2026-12-01T00:00:00+00:00",
        "item": {"kind": "episodic", "text": "čeka", "source": "t", "id": "q1"},
    }
    hass_storage[STORAGE_KEY] = {
        "version": 1,
        "minor_version": 1,
        "key": STORAGE_KEY,
        "data": {"items": [good, bad, odd], "outbox": [queued]},
    }
    m = MemoryStore(hass, archive=MemoryArchive(tmp_path))
    await m.async_load()
    await hass.async_block_till_done()
    await m.async_flush()
    assert [i["id"] for i in m.export()] == ["g1"]
    saved = hass_storage[STORAGE_KEY]["data"]
    assert "outbox" not in saved
    by_id = {e["item"]["id"]: e for e in MemoryArchive(tmp_path).entries()}
    assert by_id["b1"]["item"] == bad
    assert by_id["b2"]["item"] == odd
    assert by_id["q1"]["reason"] == "limit"
    assert (await m.async_reactivate("q1")).text == "čeka"
    assert await m.async_withdraw("nista") is False
    await m.async_flush()


async def test_switching_the_archive_off_keeps_the_queue(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    queued = {"reason": "limit", "archived_at": "x", "item": {"id": "q1"}}
    hass_storage[STORAGE_KEY] = {
        "version": 1,
        "minor_version": 1,
        "key": STORAGE_KEY,
        "data": {"items": [], "outbox": [queued]},
    }
    m = MemoryStore(hass)
    await m.async_load()
    await m.async_flush()
    assert hass_storage[STORAGE_KEY]["data"]["outbox"] == [queued]


def test_unchanged_knowledge_is_not_written_again(tmp_path: Path) -> None:
    m = _store(tmp_path)
    seed_climate_knowledge(m)
    remember_rules(m, AirPolicy(), source="korisnik (hga_rules)")
    ha = SimpleNamespace(
        areas=lambda: [{"area_id": "k", "name": "Kuhinja", "entities": ["light.a"]}]
    )
    house = HouseKnowledge(m)
    house.learn_rooms(ha)
    house.learn_relations({"temperature": "sensor.t", "climate": "climate.c"})
    before = {i.id: i.as_dict() for i in m.recall_quiet("", limit=200)}

    # A restart: records come back from storage as JSON.
    again = _store(tmp_path)
    again._items = {
        k: MemoryItem(**json.loads(json.dumps(v))) for k, v in before.items()
    }
    seed_climate_knowledge(again)
    remember_rules(again, AirPolicy(), source="korisnik (hga_rules)")
    house = HouseKnowledge(again)
    house.learn_rooms(ha)
    house.learn_relations({"temperature": "sensor.t", "climate": "climate.c"})
    again.drain_archive()

    assert {i.id for i in again.recall_quiet("", limit=200)} == set(before)
    assert not (tmp_path / "memory-archive.jsonl").exists()


def test_changed_keyed_memory_is_still_replaced(tmp_path: Path) -> None:
    m = _store(tmp_path)
    first = m.remember("semantic", "cilj 24", source="s", key="k", skip_same=True)
    second = m.remember("semantic", "cilj 23", source="s", key="k", skip_same=True)
    third = m.remember(
        "semantic", "cilj 23", source="s", key="k", confidence=0.5, skip_same=True
    )
    # Without skip_same an identical write replaces, as before.
    fourth = m.remember("semantic", "cilj 23", source="s", key="k", confidence=0.5)
    m.drain_archive()

    assert len({first.id, second.id, third.id, fourth.id}) == 4
    assert [line["reason"] for line in _lines(tmp_path)] == ["replaced"] * 3
