"""
Observability of the music subsystem, and learning from what actually plays.

``status()`` feeds the HGA status sensor and the dashboard: players,
providers, the session, counters and the last actions. ``observe()`` watches
Music Assistant players: a track that played for a minute or more counts as a
full play (assumed learning only), one replaced within 30 s without a command
of ours counts as an early skip. Nothing is concluded from a single play.
"""

# ruff: noqa: ARG002

from __future__ import annotations

import time
from collections import deque
from typing import TYPE_CHECKING, Any

from .models import MusicItem

if TYPE_CHECKING:
    from homeassistant.core import State

    from .adapter import MusicAssistantAdapter
    from .session import MusicSession
    from .taste import MusicMemory

FULL_PLAY_SECONDS = 60
EARLY_SKIP_SECONDS = 30


class MusicMonitor:
    """Counters, recent actions and track-change learning."""

    def __init__(
        self, memory: MusicMemory, session: MusicSession, adapter: MusicAssistantAdapter
    ) -> None:
        """Bind to the memory, session and adapter."""
        self._mem = memory
        self._session = session
        self._a = adapter
        self.counters: dict[str, int] = {
            "requests": 0,
            "ok": 0,
            "failed": 0,
            "asked": 0,
        }
        self.recent: deque[dict[str, Any]] = deque(maxlen=20)
        self.errors: deque[str] = deque(maxlen=10)
        self._started: dict[str, tuple[str, float, str | None]] = {}
        self._our_command_at: dict[str, float] = {}

    def note(
        self, action: str, text: str, *, ok: bool, asked: bool = False, detail: str = ""
    ) -> None:
        """Record one handled request."""
        self.counters["requests"] += 1
        self.counters["asked" if asked else ("ok" if ok else "failed")] += 1
        if not ok and not asked and detail:
            self.errors.append(detail)
        self.recent.append(
            {
                "action": action,
                "text": text[:80],
                "ok": ok,
                "asked": asked,
                "at": time.strftime("%H:%M:%S"),
            }
        )

    def command_sent(self, entity_id: str) -> None:
        """Remember that we changed this player ourselves just now."""
        self._our_command_at[entity_id] = time.monotonic()

    def observe(self, entity_id: str, old: State | None, new: State | None) -> None:
        """Learn from a media_player state change (Music Assistant players only)."""
        if new is None or "active_queue" not in new.attributes:
            return
        title = new.attributes.get("media_title")
        artist = new.attributes.get("media_artist")
        prev = self._started.get(entity_id)
        now = time.monotonic()
        if prev and title != prev[0]:
            heard, since, who = prev
            seconds = now - since
            item = MusicItem(
                uri=f"heard://{entity_id}",
                name=heard,
                media_type="track",
                artists=[who] if who else [],
            )
            last_cmd = self._our_command_at.get(entity_id)
            # None, not 0: the monotonic clock can be small, and then "no command"
            # would look like "a command a moment ago".
            ours = last_cmd is not None and now - last_cmd < EARLY_SKIP_SECONDS + 5
            if seconds >= FULL_PLAY_SECONDS:
                self._mem.record_play(item, entity_id, full=True)
            elif seconds < EARLY_SKIP_SECONDS and not ours:
                self._mem.record_skip(item, seconds)
        if title and (not prev or title != prev[0]):
            self._started[entity_id] = (
                str(title),
                now,
                str(artist) if artist else None,
            )
        elif not title:
            self._started.pop(entity_id, None)

    def status(self, players: list[Any] | None = None) -> dict[str, Any]:
        """Return the dashboard view."""
        plist = players if players is not None else self._a.players()
        return {
            "players": [p.as_dict() for p in plist],
            "providers_seen": sorted(self._a.providers_seen),
            "session": self._session.as_dict(),
            "counters": dict(self.counters),
            "recent": list(self.recent),
            "errors": list(self.errors),
            "last_adapter_error": self._a.last_error,
        }
