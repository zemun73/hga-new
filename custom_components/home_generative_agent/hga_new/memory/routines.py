"""
Routines: habits that repeat, read out of what the brain has already observed.

When the user switches the same lamp the same way around the same hour on
several different days, that is a habit. The habit is kept as a semantic memory
(advice and knowledge only): it never switches anything and is not permission
to act. It is replaced, not duplicated, each time it is mined again.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .store import MemoryStore

MIN_DAYS = 4  # the same thing on this many different days
_SECONDS_PER_DAY = 86400
_KINDS = {"light:manual_on": "pali", "light:manual_off": "gasi"}


def mine(memory: MemoryStore, *, min_days: int = MIN_DAYS) -> int:
    """Store the habits found in the episodic memory; return how many there are."""
    days: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    for kind in _KINDS:
        for item in memory.peek([kind]):
            if item.kind != "episodic":
                continue
            eid, hour, ts = (
                item.data.get("entity"),
                item.data.get("hour"),
                item.data.get("ts"),
            )
            if not (eid and hour and isinstance(ts, int | float)):
                continue
            days[(str(eid), kind, str(hour))].add(int(ts // _SECONDS_PER_DAY))
    found = 0
    for (eid, kind, hour), seen in sorted(days.items()):
        if len(seen) < min_days:
            continue
        found += 1
        memory.remember(
            "semantic",
            f"Navika: korisnik obično {_KINDS[kind]} {eid} oko {hour}h "
            f"({len(seen)} različitih dana)",
            source="posmatrano: ponavljanje u epizodnoj memoriji",
            tags=["routine", kind, f"entity:{eid}"],
            data={"entity": eid, "kind": kind, "hour": hour, "days": len(seen)},
            confidence=min(0.9, 0.4 + 0.1 * len(seen)),
            key=f"routine-{eid}-{kind.split(':')[-1]}-{hour}",
        )
    return found
