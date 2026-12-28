"""
Headlines: what the portals report, the stories both of them report first.

No model is called. The brain takes the newest headlines of every portal,
writes them in Latin letters, joins the ones that tell the same story (two
portals reporting the same thing is the best sign it matters) and puts those
first, then the newest. It only reads; it never speaks or acts by itself.
"""

# ruff: noqa: RUF001
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from ..devices import dev  # noqa: TID252
from .adapter import NewsError

if TYPE_CHECKING:
    from .adapter import NewsAdapter

DEFAULT_SOURCES = {
    "RTS": dev("sensor.rts_vesti_latest_article"),
    "N1": dev("sensor.n1_info_rs_feed_latest_article"),
}
PER_SOURCE = 8
SHOWN = 6
SAME_STORY_WORDS = 2  # meaningful words two headlines share to be one story
_MIN_WORD = 4

_CYR = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ђ": "đ", "е": "e",
    "ж": "ž", "з": "z", "и": "i", "ј": "j", "к": "k", "л": "l", "љ": "lj",
    "м": "m", "н": "n", "њ": "nj", "о": "o", "п": "p", "р": "r", "с": "s",
    "т": "t", "ћ": "ć", "у": "u", "ф": "f", "х": "h", "ц": "c", "ч": "č",
    "џ": "dž", "ш": "š",
}  # fmt: skip
_NEWS_WORDS = re.compile(
    r"\b(vesti|vestima|vest|novosti|novostima|news|naslovi|naslova|headlines)\b"
)


def to_latin(text: str) -> str:
    """Write Serbian Cyrillic in Latin letters (the other way round is lossless)."""
    out = []
    for ch in text:
        low = ch.lower()
        if low in _CYR:
            rep = _CYR[low]
            out.append(rep.capitalize() if ch != low else rep)
        else:
            out.append(ch)
    return "".join(out)


def _words(title: str) -> set[str]:
    flat = unicodedata.normalize("NFD", to_latin(title).lower())
    flat = "".join(c for c in flat if unicodedata.category(c) != "Mn")
    return {w for w in re.findall(r"[a-z0-9]+", flat) if len(w) >= _MIN_WORD}


def is_news_question(text: str) -> bool:
    """Return whether a sentence asks for the news."""
    flat = unicodedata.normalize("NFD", text.lower())
    flat = "".join(c for c in flat if unicodedata.category(c) != "Mn")
    return bool(_NEWS_WORDS.search(flat))


_EPOCH = datetime.min.replace(tzinfo=UTC)


def _when(entry: dict[str, Any]) -> datetime:
    try:
        return datetime.fromisoformat(str(entry.get("published")))
    except ValueError:
        return _EPOCH


@dataclass
class Story:
    """One story: the headline and the portals that report it."""

    title: str
    sources: list[str] = field(default_factory=list)
    when: datetime = _EPOCH
    link: str = ""
    words: set[str] = field(default_factory=set)


def rank(by_source: dict[str, list[dict[str, Any]]], shown: int = SHOWN) -> list[Story]:
    """Join the same stories, put the ones several portals report first."""
    stories: list[Story] = []
    for source, entries in by_source.items():
        for e in entries:
            words = _words(str(e["title"]))
            when = _when(e)
            for s in stories:
                if source not in s.sources and len(s.words & words) >= SAME_STORY_WORDS:
                    s.sources.append(source)
                    s.when = max(s.when, when)
                    break
            else:
                stories.append(
                    Story(
                        to_latin(str(e["title"])).strip(),
                        [source],
                        when,
                        str(e.get("link") or ""),
                        words,
                    )
                )
    stories.sort(key=lambda s: (len(s.sources), s.when), reverse=True)
    return stories[:shown]


@dataclass
class NewsReply:
    """What the news agent answers."""

    text: str
    ok: bool = True
    data: dict[str, Any] = field(default_factory=dict)


class NewsAgent:
    """Reads the headlines (read only)."""

    def __init__(
        self,
        adapter: NewsAdapter,
        sources: dict[str, str] | None = None,
    ) -> None:
        """Bind to the adapter and the feeds (name -> sensor)."""
        self._a = adapter
        self.sources = dict(sources or DEFAULT_SOURCES)
        self.last: dict[str, Any] | None = None

    def available(self) -> dict[str, str]:
        """Return the feeds that exist in this home."""
        return {n: e for n, e in self.sources.items() if self._a.exists(e)}

    async def headlines(self, shown: int = SHOWN) -> NewsReply:
        """Return the ranked headlines of every feed that answers."""
        feeds = self.available()
        if not feeds:
            return NewsReply("Nema podešenih izvora vesti.", ok=False)
        got: dict[str, list[dict[str, Any]]] = {}
        failed: list[str] = []
        for name, eid in feeds.items():
            try:
                got[name] = await self._a.entries(eid, PER_SOURCE)
            except NewsError:
                failed.append(name)
        if not got:
            return NewsReply(
                "Vesti trenutno nisu dostupne: " + ", ".join(failed), ok=False
            )
        stories = rank(got, shown)
        lines = [
            f"{i}. {s.title} ({' i '.join(s.sources)})"
            for i, s in enumerate(stories, 1)
        ]
        text = "Vesti: " + " ".join(lines)
        if failed:
            text += f" (nije odgovorio: {', '.join(failed)})"
        data = {
            "stories": [
                {"title": s.title, "sources": s.sources, "link": s.link}
                for s in stories
            ],
            "failed": failed,
        }
        self.last = data
        return NewsReply(text, data=data)
