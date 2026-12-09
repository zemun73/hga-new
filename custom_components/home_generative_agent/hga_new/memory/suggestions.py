"""
Do not repeat ignored suggestions; a rejection fades after ``REJECT_TTL_S``.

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
# A no is not for ever: circumstances change, so it holds for a long while only.
REJECT_TTL_S = 30 * 24 * 3600


@dataclass(slots=True)
class _State:
    offered: int = 0
    ignored: int = 0
    last_offer: float | None = None
    suppressed_until: float = 0.0
    rejected_at: float | None = None


class SuggestionTracker:
    """Remembers how each suggestion was received."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        """Start with nothing offered."""
        self._s: dict[str, _State] = {}
        self._clock = clock

    def _get(self, key: str) -> _State:
        return self._s.setdefault(key, _State())

    def _is_rejected(self, st: _State) -> bool:
        """Return True while a rejection is younger than ``REJECT_TTL_S``."""
        return (
            st.rejected_at is not None and self._clock() - st.rejected_at < REJECT_TTL_S
        )

    def offer(self, key: str) -> bool:
        """Return True and count it when ``key`` may be suggested now."""
        st = self._get(key)
        now = self._clock()
        if (
            self._is_rejected(st)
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
        st.rejected_at = None  # taking it back after a no clears the no

    def rejected(self, key: str) -> None:
        """Record that the user said no: do not suggest it for ``REJECT_TTL_S``."""
        self._get(key).rejected_at = self._clock()

    def status(self) -> dict[str, dict[str, int | bool]]:
        """Return the state of every key (for the status view)."""
        return {
            k: {
                "offered": s.offered,
                "ignored": s.ignored,
                "rejected": self._is_rejected(s),
                "suppressed": self._clock() < s.suppressed_until,
            }
            for k, s in self._s.items()
        }
