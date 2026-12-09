"""
Do not repeat ignored suggestions.

Every suggestion has a key. ``offer`` says whether it may be shown now: not
when the user rejected it, not while it is on cooldown after being ignored
``IGNORE_LIMIT`` times, and never right after it was shown. ``ignored`` and
``accepted`` feed that back; an acceptance resets the count.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

IGNORE_LIMIT = 3
COOLDOWN_S = 7 * 24 * 3600
MIN_GAP_S = 3600


@dataclass(slots=True)
class _State:
    offered: int = 0
    ignored: int = 0
    last_offer: float | None = None
    suppressed_until: float = 0.0
    rejected: bool = False


class SuggestionTracker:
    """Remembers how each suggestion was received."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        """Start with nothing offered."""
        self._s: dict[str, _State] = {}
        self._clock = clock

    def _get(self, key: str) -> _State:
        return self._s.setdefault(key, _State())

    def offer(self, key: str) -> bool:
        """Return True and count it when ``key`` may be suggested now."""
        st = self._get(key)
        now = self._clock()
        if (
            st.rejected
            or now < st.suppressed_until
            or (st.last_offer is not None and now - st.last_offer < MIN_GAP_S)
        ):
            return False
        st.offered += 1
        st.last_offer = now
        return True

    def ignored(self, key: str) -> None:
        """Count a suggestion the user did not react to; enough puts it on cooldown."""
        st = self._get(key)
        st.ignored += 1
        if st.ignored >= IGNORE_LIMIT:
            st.suppressed_until = self._clock() + COOLDOWN_S
            st.ignored = 0

    def accepted(self, key: str) -> None:
        """Record that the user took it; forget past ignores."""
        st = self._get(key)
        st.ignored = 0
        st.suppressed_until = 0.0

    def rejected(self, key: str) -> None:
        """Record that the user said no: never suggest it again."""
        self._get(key).rejected = True

    def status(self) -> dict[str, dict[str, int | bool]]:
        """Return the state of every key (for the status view)."""
        return {
            k: {
                "offered": s.offered,
                "ignored": s.ignored,
                "rejected": s.rejected,
                "suppressed": self._clock() < s.suppressed_until,
            }
            for k, s in self._s.items()
        }
