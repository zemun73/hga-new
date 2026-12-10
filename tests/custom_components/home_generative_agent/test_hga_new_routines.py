"""Habits are found only when they repeat on different days, and only as knowledge."""

# ruff: noqa: S101
from __future__ import annotations

from custom_components.home_generative_agent.hga_new.memory import (
    MemoryStore,
    mine_routines,
)

DAY = 86400.0


def note(mem: MemoryStore, kind: str, day: int, hour: str = "22") -> None:
    mem.remember(
        "episodic",
        f"light.lampa1: ručno u {hour}:05",
        source="test",
        tags=["light", kind, "entity:light.lampa1"],
        data={"ts": day * DAY + 1000.0 * day, "entity": "light.lampa1", "hour": hour},
    )


def test_a_habit_needs_several_different_days() -> None:
    mem = MemoryStore(None)
    for d in (1, 2, 3):
        note(mem, "light:manual_off", d)
    assert mine_routines(mem) == 0
    note(mem, "light:manual_off", 4)
    assert mine_routines(mem) == 1
    got = mem.peek(["routine"])
    assert got[0].kind == "semantic"
    assert "gasi" in got[0].text
    assert got[0].data["days"] == 4


def test_the_same_day_counts_once_and_mining_twice_does_not_duplicate() -> None:
    mem = MemoryStore(None)
    for d in (1, 1, 1, 1, 1):
        note(mem, "light:manual_on", d)
    assert mine_routines(mem) == 0
    for d in (2, 3, 4):
        note(mem, "light:manual_on", d)
    assert mine_routines(mem) == 1
    assert mine_routines(mem) == 1
    assert len(mem.peek(["routine"])) == 1


def test_different_hours_are_different_habits() -> None:
    mem = MemoryStore(None)
    for d in (1, 2, 3, 4):
        note(mem, "light:manual_on", d, "07")
        note(mem, "light:manual_off", d, "23")
    assert mine_routines(mem) == 2
