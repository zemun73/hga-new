# ruff: noqa: RUF001
"""
Keyword ranking of memories, used when semantic search is unavailable.

When no embedding provider answers, the agent used to inject the ten most
recent memories whatever the person had just said, so an older rule such as
"never turn off the bedroom light when I say good night" could silently drop
out of the prompt once newer memories pushed it past the tenth place. This
module ranks a larger pool of recent memories by the words they share with the
request instead. It needs no model, no network and no new dependency.

Words are folded (case, Serbian diacritics, Cyrillic to Latin) and cut to a
short stem, so "svetlo", "svetla" and "светлу" meet. The ranking is a plain
overlap count; ties keep the incoming order, which is recency.
"""

from __future__ import annotations

import re
import time
import unicodedata
from typing import Any

# How many recent memories are read to rank from, and the shortest word kept.
FALLBACK_POOL_SIZE = 200
_MIN_WORD_LEN = 3
_STEM_LEN = 5

_CYRILLIC = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ђ": "d", "е": "e",
    "ж": "z", "з": "z", "и": "i", "ј": "j", "к": "k", "л": "l", "љ": "lj",
    "м": "m", "н": "n", "њ": "nj", "о": "o", "п": "p", "р": "r", "с": "s",
    "т": "t", "ћ": "c", "у": "u", "ф": "f", "х": "h", "ц": "c", "ч": "c",
    "џ": "dz", "ш": "s",
}  # fmt: skip
_WORD = re.compile(r"[a-z0-9]+")


def _fold(text: str) -> str:
    """Lowercase, Cyrillic to Latin, strip diacritics (č, ć, š, ž, đ)."""
    lowered = text.lower().replace("đ", "d")
    latin = "".join(_CYRILLIC.get(ch, ch) for ch in lowered)
    decomposed = unicodedata.normalize("NFKD", latin)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def stems(text: str) -> set[str]:
    """Return the set of word stems of ``text``."""
    return {
        word[:_STEM_LEN]
        for word in _WORD.findall(_fold(text))
        if len(word) >= _MIN_WORD_LEN
    }


def _memory_text(item: Any) -> str:
    """Return the searchable text of one stored memory, or "" when it has none."""
    value = getattr(item, "value", None)
    if not isinstance(value, dict):
        return ""
    return " ".join(str(value.get(key, "")) for key in ("content", "context"))


def rank_by_keywords(items: list[Any], query: str, limit: int) -> list[Any]:
    """
    Return up to ``limit`` memories, best word overlap with ``query`` first.

    ``items`` come newest first. Memories sharing no word with the query fill
    the remaining places in that order, so the result is never worse than the
    plain recency list it replaces.
    """
    wanted = stems(query)
    scored: list[tuple[int, int, Any]] = []
    for index, item in enumerate(items):
        score = len(wanted & stems(_memory_text(item))) if wanted else 0
        scored.append((score, index, item))
    matched = sorted((s for s in scored if s[0] > 0), key=lambda s: (-s[0], s[1]))
    rest = [s for s in scored if s[0] == 0]
    return [item for _, _, item in (matched + rest)[:limit]]


# What the last memory searches used, for the health supervisor: semantic
# search (embeddings) or this keyword ranking. Counted since the last restart.
SEARCH_STATS: dict[str, float] = {
    "semantic": 0,
    "fallback": 0,
    "streak": 0,  # keyword searches in a row since the last semantic one
    "last_fallback": 0.0,
}
STREAK_LIMIT = 3
RECENT_S = 1800.0


def note_semantic_search() -> None:
    """Record that a memory search was answered by embeddings."""
    SEARCH_STATS["semantic"] += 1
    SEARCH_STATS["streak"] = 0


def note_keyword_search() -> None:
    """Record that a memory search fell back to keywords."""
    SEARCH_STATS["fallback"] += 1
    SEARCH_STATS["streak"] += 1
    SEARCH_STATS["last_fallback"] = time.time()


def semantic_search_down(now: float | None = None) -> bool:
    """Return whether the recent searches all fell back to keywords."""
    now = time.time() if now is None else now
    return (
        SEARCH_STATS["streak"] >= STREAK_LIMIT
        and now - SEARCH_STATS["last_fallback"] <= RECENT_S
    )
