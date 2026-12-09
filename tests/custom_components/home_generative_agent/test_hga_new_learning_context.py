# ruff: noqa: S101
"""What was learned reaches the model as notes; decisions feed the tracker."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import custom_components.home_generative_agent.hga_new.memory.context as ctx
from custom_components.home_generative_agent.hga_new.memory import (
    ExecutionLedger,
    HouseKnowledge,
    MemoryStore,
    SuggestionTracker,
    learned_notes,
    suggestion_key,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant


def parts(hass: HomeAssistant) -> tuple[MemoryStore, ExecutionLedger, HouseKnowledge]:
    mem = MemoryStore(hass)
    return mem, ExecutionLedger(mem), HouseKnowledge(mem)


async def test_no_knowledge_gives_no_notes(hass: HomeAssistant) -> None:
    mem, _, know = parts(hass)
    assert learned_notes(mem, know, SuggestionTracker(), ["light.a"]) == []


async def test_relations_learned_rates_and_rejections_become_notes(
    hass: HomeAssistant,
) -> None:
    mem, ledger, know = parts(hass)
    know.learn_relations({"purifier": "fan.p", "pm25": "sensor.pm"})
    for _ in range(4):
        mem.remember(
            "episodic",
            "x",
            source="t",
            tags=["execution", "tool:fan.turn_on", "entity:fan.p"],
            data={"tool": "fan.turn_on", "entities": ["fan.p"], "outcome": "verified"},
        )
    ledger.consolidate()
    ledger.record_decision("c1", "fan.turn_off", ["fan.p"], approved=False, by="Marko")

    notes = learned_notes(mem, know, SuggestionTracker(), ["fan.p"])
    text = " ".join(notes)
    assert "4 od 4 uspešno" in text
    assert "ranije odbio fan.turn_off" in text
    assert len(notes) <= 8


async def test_a_rejected_suggestion_is_not_offered_again(hass: HomeAssistant) -> None:
    mem, _, know = parts(hass)
    tracker = SuggestionTracker()
    tracker.rejected(suggestion_key("light.turn_on", "light.k"))
    notes = learned_notes(mem, know, tracker, ["light.k"])
    assert any("ne nudi" in n for n in notes)


async def test_notes_are_capped_and_unique(hass: HomeAssistant) -> None:
    mem, ledger, know = parts(hass)
    for i in range(12):
        ledger.record_decision(
            f"c{i}", f"x.tool{i}", ["light.a"], approved=False, by="m"
        )
    notes = learned_notes(mem, know, None, ["light.a"] * 3)
    assert len(notes) == len(set(notes)) <= 8


async def test_a_rejection_fades_and_is_not_a_ban(hass: HomeAssistant) -> None:
    mem, ledger, know = parts(hass)
    ledger.record_decision("c1", "fan.turn_off", ["fan.p"], approved=False, by="m")
    text = " ".join(learned_notes(mem, know, None, ["fan.p"]))
    assert "ne zabrana" in text
    assert "ne predlaži" not in text
    for item in mem._items.values():  # make it older than the time limit
        item.created = "2000-01-01T00:00:00+00:00"
    assert learned_notes(mem, know, None, ["fan.p"]) == []


async def test_learned_lines_say_source_time_and_confidence(
    hass: HomeAssistant,
) -> None:
    mem, ledger, know = parts(hass)
    ledger.record_decision("c1", "fan.turn_off", ["fan.p"], approved=False, by="Marko")
    note = learned_notes(mem, know, None, ["fan.p"])[0]
    assert "izvor: korisnik Marko" in note
    assert "pouzdanost 1.00" in note
    assert "[izvor:" in note


async def test_same_feedback_is_stored_once(hass: HomeAssistant) -> None:
    mem, ledger, _ = parts(hass)
    for text in ("Previše je glasno", "  previše   je GLASNO "):
        ledger.record_feedback(text, by="Marko", positive=False, about="music")
    ledger.record_feedback("Previše je glasno", by="Ana", positive=False, about="music")
    ledger.record_decision("c9", "x.y", ["a.b"], approved=True, by="m")
    ledger.record_decision("c9", "x.y", ["a.b"], approved=True, by="m")
    assert len(mem.recall("", tags=["feedback"], limit=50)) == 2  # Marko once, Ana once
    assert len(mem.recall("", tags=["approval"], limit=50)) == 1


def test_notes_cannot_approve_anything() -> None:
    """The notes module never reaches the gateway, so memory cannot approve a call."""
    source = Path(ctx.__file__).read_text(encoding="utf-8")
    assert "import" in source
    assert "async_approve" not in source
    assert "from ..gateway" not in source
    assert "async_execute" not in source
