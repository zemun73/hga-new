"""
Session context of the music subsystem.

What the Central Brain and the orchestrator may ask about the conversation:
what is playing, what was played before, which player was last used, what the
assistant just offered (so "izaberi nešto mirnije" refers to the same artist)
and an open clarification question. Held in memory only; it expires after
``IDLE_SECONDS`` without use, so an old thread never leaks into a new one.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .models import MusicIntent, MusicItem, fold

IDLE_SECONDS = 30 * 60
HISTORY = 30


@dataclass(slots=True)
class Pending:
    """An open question the assistant asked, with the options it offered."""

    kind: str  # choose_item | choose_player | choose_album
    options: list[MusicItem] = field(default_factory=list)
    player_options: list[str] = field(default_factory=list)
    intent: MusicIntent | None = None


@dataclass(slots=True)
class MusicSession:
    """Short-term state of the music conversation."""

    current: MusicItem | None = None
    artist: str | None = None
    player: str | None = None  # entity_id of the last player used
    history: deque[MusicItem] = field(default_factory=lambda: deque(maxlen=HISTORY))
    offered: list[MusicItem] = field(default_factory=list)
    recommended: deque[str] = field(default_factory=lambda: deque(maxlen=60))
    pending: Pending | None = None
    queue_snapshot: dict[str, Any] | None = None
    last_intent: MusicIntent | None = None
    started_at: float = field(default_factory=time.monotonic)
    touched_at: float = field(default_factory=time.monotonic)
    last_play_at: float | None = None

    def touch(self) -> None:
        """Mark the session as used now."""
        self.touched_at = time.monotonic()

    @property
    def expired(self) -> bool:
        """Return whether the session has been idle too long."""
        return time.monotonic() - self.touched_at > IDLE_SECONDS

    def reset(self) -> None:
        """Forget the whole conversation."""
        self.current = self.artist = self.player = None
        self.history.clear()
        self.offered = []
        self.recommended.clear()
        self.pending = self.queue_snapshot = self.last_intent = None
        self.last_play_at = None
        self.touch()

    def played(self, item: MusicItem, player: str | None) -> None:
        """Record that ``item`` started playing on ``player``."""
        if self.current is not None and self.current.uri != item.uri:
            self.history.append(self.current)
        self.current = item
        self.artist = item.artist or self.artist
        self.player = player or self.player
        self.last_play_at = time.monotonic()
        self.recommended.append(item.uri)
        self.pending = None
        self.touch()

    def previous(self) -> MusicItem | None:
        """Return the item played before the current one, if any."""
        return self.history[-1] if self.history else None

    def seconds_into_track(self) -> float | None:
        """Return how long the current item has been playing (None: unknown)."""
        return (
            None if self.last_play_at is None else time.monotonic() - self.last_play_at
        )

    def pick_offered(self, words: str) -> MusicItem | None:
        """Resolve "1", "prvi", "the second" or a name to one offered option."""
        options = self.pending.options if self.pending else self.offered
        if not options:
            return None
        text = fold(words)
        ordinals = {
            "1": 0,
            "prvi": 0,
            "prva": 0,
            "prvo": 0,
            "first": 0,
            "one": 0,
            "2": 1,
            "drugi": 1,
            "druga": 1,
            "drugo": 1,
            "second": 1,
            "two": 1,
            "3": 2,
            "treci": 2,
            "treca": 2,
            "trece": 2,
            "third": 2,
            "three": 2,
            "4": 3,
            "cetvrti": 3,
            "fourth": 3,
            "5": 4,
            "peti": 4,
            "fifth": 4,
        }
        for tok in text.split():
            idx = ordinals.get(tok)
            if idx is not None and idx < len(options):
                return options[idx]
        hits = [
            o
            for o in options
            if text and (fold(o.name) in text or text in fold(o.name))
        ]
        return hits[0] if len(hits) == 1 else None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe view for status and the dashboard."""
        return {
            "current": self.current.label() if self.current else None,
            "artist": self.artist,
            "player": self.player,
            "history": [i.label() for i in list(self.history)[-5:]],
            "pending": self.pending.kind if self.pending else None,
            "expired": self.expired,
        }
