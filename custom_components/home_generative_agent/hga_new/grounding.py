"""
What the brain already knows about you, put into its answers.

Two sources, both read from the one memory store:

* your own habits: the hours at which you switch a lamp by hand (the light
  engine records each of those as an episode);
* your answers to proposals (``answer:`` memories written by the Telegram
  yes/no flow), so a step you refused twice is not offered again.

Recalling counts as using a memory, which keeps useful ones from fading.
"""

from __future__ import annotations

import re
import statistics
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .memory import MemoryStore

MIN_EPISODES = 5
DECLINES = 2
_HOUR = re.compile(r"\b(\d{1,2}):\d{2}")


def _slug(summary: str) -> str:
    return "answer:" + re.sub(r"\W+", "-", summary.lower()).strip("-")[:60]


class Grounding:
    """Short, sourced notes from memory for the situation answers."""

    def __init__(self, memory: MemoryStore | None) -> None:
        """Bind to the memory store (None keeps every method quiet)."""
        self._mem = memory

    # -- habits ----------------------------------------------------------
    def hand_hours(self, action: str) -> tuple[int, int] | None:
        """Return (typical hour, how many times) of manual ``on``/``off``."""
        if self._mem is None:
            return None
        items = self._mem.recall_quiet(
            "", tags=["light", f"light:manual_{action}"], limit=200
        )
        hours: list[int] = []
        for i in items:
            h = i.data.get("hour")
            if h is None:
                m = _HOUR.search(i.text)
                h = m.group(1) if m else None
            if h is not None:
                hours.append(int(h))
        if len(hours) < MIN_EPISODES:
            return None
        return int(statistics.median(hours)), len(hours)

    def note(self, kind: str) -> str | None:
        """Return one line of known habit relevant to a situation, or None."""
        if kind == "dark":
            got = self.hand_hours("on")
            if got:
                return f"Znam: lampe obično pališ ručno oko {got[0]:02d}h ({got[1]}x)."
        elif kind in {"bright", "left_on"}:
            got = self.hand_hours("off")
            if got:
                return f"Znam: lampe obično gasiš ručno oko {got[0]:02d}h ({got[1]}x)."
        return None

    # -- answers to proposals -------------------------------------------
    def tally(self, summary: str, *, yes: bool) -> None:
        """Remember one da/ne for a proposal."""
        if self._mem is None:
            return
        tag = f"key:{_slug(summary)}"
        old = next(iter(self._mem.peek([tag])), None)
        counts = dict(old.data) if old else {"yes": 0, "no": 0}
        counts["yes" if yes else "no"] += 1
        self._mem.remember(
            "preference",
            f"Predlog „{summary}“: da {counts['yes']}, ne {counts['no']}",
            source="telegram da/ne odgovori",
            tags=["answer", "proposal"],
            data=counts,
            key=_slug(summary),
            confidence=0.8,
        )

    def declined(self, summary: str) -> bool:
        """Return True when you refused this proposal at least twice, more than yes."""
        if self._mem is None:
            return False
        old = next(iter(self._mem.peek([f"key:{_slug(summary)}"])), None)
        if old is None:
            return False
        return old.data.get("no", 0) >= DECLINES and old.data["no"] > old.data.get(
            "yes", 0
        )

    def answered(self) -> list[tuple[str, int, int]]:
        """Return (summary text, yes, no) for every remembered proposal."""
        if self._mem is None:
            return []
        return [
            (i.text, int(i.data.get("yes", 0)), int(i.data.get("no", 0)))
            for i in self._mem.peek(["answer"])
        ]
