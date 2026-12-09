"""
Short-term memory: what just happened, kept for minutes, not months.

Notes expire after ``ttl_s``. A note seen again and again inside its window is
a pattern, not an accident: ``promote`` turns notes seen ``min_count`` times
into long-term memory, with the source "promoted from short-term" and a low
confidence that real use can raise. Everything else is simply forgotten.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .semantic import fold

if TYPE_CHECKING:
    from collections.abc import Callable

    from .store import MemoryStore


@dataclass(slots=True)
class Note:
    """One short-term note."""

    text: str
    tags: list[str] = field(default_factory=list)
    count: int = 1
    first: float = 0.0
    last: float = 0.0


class WorkingMemory:
    """Bounded, expiring notes."""

    def __init__(
        self,
        *,
        ttl_s: float = 1800,
        max_notes: int = 100,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Set the lifetime of a note and the bound."""
        self._notes: OrderedDict[str, Note] = OrderedDict()
        self.ttl_s = ttl_s
        self.max_notes = max_notes
        self._clock = clock

    def _expire(self) -> None:
        now = self._clock()
        for key in [k for k, n in self._notes.items() if now - n.last > self.ttl_s]:
            del self._notes[key]

    def note(self, text: str, tags: list[str] | None = None) -> Note:
        """Add a note, or count it again when the same one is already there."""
        self._expire()
        key = fold(text).strip()
        now = self._clock()
        existing = self._notes.get(key)
        if existing is not None:
            existing.count += 1
            existing.last = now
            self._notes.move_to_end(key)
            return existing
        note = Note(text[:300], list(tags or []), 1, now, now)
        self._notes[key] = note
        while len(self._notes) > self.max_notes:
            self._notes.popitem(last=False)
        return note

    def recent(self, limit: int = 20) -> list[Note]:
        """Return the live notes, newest first."""
        self._expire()
        return list(reversed(self._notes.values()))[:limit]

    def promote(self, store: MemoryStore, *, min_count: int = 3) -> int:
        """Move repeated notes to long-term memory; return how many moved."""
        self._expire()
        moved = 0
        for key, n in list(self._notes.items()):
            if n.count >= min_count:
                store.remember(
                    "semantic",
                    n.text,
                    source="promoted from short-term memory "
                    f"({n.count} times in {int(n.last - n.first)} s)",
                    tags=[*n.tags, "promoted"],
                    confidence=0.5,
                    key=f"promoted-{key[:60]}",
                )
                del self._notes[key]
                moved += 1
        return moved
