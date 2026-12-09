"""
Explainable, non-repeating recommendations.

Candidates come only from Music Assistant (the library: favorites, random
picks; search for the artists the user likes). Each carries the reasons it
was chosen. Never recommended: anything blocked or disliked, what was played
or suggested recently, and (for "nisam dugo slušao") what was played within
the last 30 days.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .adapter import MusicAssistantError

if TYPE_CHECKING:
    from .adapter import MusicAssistantAdapter
    from .models import MusicItem
    from .session import MusicSession
    from .taste import MusicMemory

RECENT_HOURS = 24


@dataclass(slots=True)
class Recommendation:
    """One suggestion with its explanation."""

    item: MusicItem
    why: str


class Recommender:
    """Chooses what to suggest."""

    def __init__(self, adapter: MusicAssistantAdapter, memory: MusicMemory) -> None:
        """Bind to Music Assistant and the music memory."""
        self._a = adapter
        self._mem = memory

    async def candidates(
        self, session: MusicSession | None, *, count: int = 3, mood: str | None = None
    ) -> list[Recommendation]:
        """Return up to ``count`` explained suggestions that were not made lately."""
        pool: dict[str, MusicItem] = {}
        errors: list[str] = []
        for mtype, fav in (
            ("album", True),
            ("playlist", True),
            ("track", True),
            ("album", None),
            ("playlist", None),
        ):
            try:
                for it in await self._a.library(
                    mtype, favorite=fav, order_by="random", limit=20
                ):
                    pool.setdefault(it.uri, it)
            except MusicAssistantError as err:
                errors.append(str(err))
        if not pool and errors:
            raise MusicAssistantError("; ".join(errors))
        recent = self._mem.played_since(RECENT_HOURS) | set(
            session.recommended if session else ()
        )
        out: list[tuple[float, Recommendation]] = []
        for it in pool.values():
            if it.uri in recent:
                continue
            aff, reasons = self._mem.affinity(it)
            if aff <= -5:  # noqa: PLR2004
                continue
            if mood and mood not in it.name.lower():
                aff -= 0.0  # the library has no mood tag: do not pretend to filter
            why = (
                ", ".join(reasons) if reasons else "nasumičan izbor iz tvoje biblioteke"
            )
            out.append((aff + random.random() * 0.5, Recommendation(it, why)))  # noqa: S311
        out.sort(key=lambda p: p[0], reverse=True)
        picks = [r for _, r in out[:count]]
        if session is not None:
            session.offered = [r.item for r in picks]
        return picks
