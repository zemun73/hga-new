"""The history part of the decision brief: read-only, facts apart from guesses."""

from __future__ import annotations

from typing import TYPE_CHECKING

from custom_components.home_generative_agent.hga_new.memory.archive import (
    MemoryArchive,
)
from custom_components.home_generative_agent.hga_new.memory.history import history
from custom_components.home_generative_agent.hga_new.memory.store import MemoryStore

if TYPE_CHECKING:
    from pathlib import Path

LAMP = "light.hall"


def _correct(store: MemoryStore, n: int) -> None:
    store.remember(
        "episodic",
        f"{LAMP}: korisnik je promenio na 'off' {n} min posle akcije",
        source="feedback",
        tags=["feedback:correction", f"entity:{LAMP}"],
    )


def test_finds_archived_and_active_without_counting_use(tmp_path: Path) -> None:
    store = MemoryStore(None, max_items=2, archive=MemoryArchive(tmp_path))
    for n in range(4):
        _correct(store, n)
    store.archive.append(list(store._outbox))
    store._outbox.clear()
    before = store.export()

    found = history(store, "svetlo", (LAMP,))

    assert found["matched"] == {"active": 2, "archive": 2}
    assert {f["where"] for f in found["facts"]} == {"active", "archive"}
    assert len(found["corrections"]) == 4
    (guess,) = found["estimates"]
    assert guess["status"] == "hypothesis"
    assert guess["times"] == 4
    assert store.export() == before


def test_other_entities_and_smalltalk_find_nothing(tmp_path: Path) -> None:
    store = MemoryStore(None, archive=MemoryArchive(tmp_path))
    _correct(store, 1)
    assert history(store, "svetlo", ("light.other",))["facts"] == []
    assert history(store, "zdravo")["searched"] is False


def test_forgotten_records_are_not_shown(tmp_path: Path) -> None:
    store = MemoryStore(None, archive=MemoryArchive(tmp_path))
    item = store.remember(
        "semantic", "pumpa u podrumu curi", source="korisnik", tags=[]
    )
    store.forget(item.id)
    store.archive.append(list(store._outbox))
    store._outbox.clear()
    assert history(store, "pumpa u podrumu")["facts"] == []
