"""
Long-term memory of the central brain.

Four kinds, all in one bounded, persisted store (HA storage, no database):

- ``episodic``   what happened: a decision, its action and its verified result
- ``semantic``   facts and the house rules, with where they came from
- ``preference`` what the user chose or corrected
- ``procedural`` how a task is done (learned or given)

Rules for what is kept:

- a fact states its ``source``; nothing is stored without one
- a fact can be reinforced or contradicted; its ``confidence`` moves, and
  below ``MIN_CONFIDENCE`` it is forgotten
- episodic memories fade: unused ones older than ``episodic_days`` are
  dropped, and the store never exceeds ``max_items`` (the least useful go)
- semantic facts and preferences never expire by age
- secrets are redacted before anything is stored
"""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.helpers.storage import Store

from ..gateway.audit import redact  # noqa: TID252
from ..types import utcnow  # noqa: TID252
from .semantic import fold, similarity

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

STORAGE_KEY = "home_generative_agent.hga_new_memory"
STORAGE_VERSION = 1
KINDS = ("episodic", "semantic", "preference", "procedural")
MIN_CONFIDENCE = 0.2
_WORD = re.compile(r"\w+", re.UNICODE)

NEAR_MIN = 0.5  # similarity needed to recall a memory with no shared word


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(fold(text)) if len(w) > 1}


@dataclass(slots=True)
class MemoryItem:
    """One remembered thing."""

    kind: str
    text: str
    source: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    tags: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.8
    created: str = field(default_factory=lambda: utcnow().isoformat())
    last_used: str | None = None
    uses: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        return asdict(self)


class MemoryStore:
    """Bounded, persisted memory with recall, validation and decay."""

    def __init__(
        self,
        hass: HomeAssistant | None,
        *,
        max_items: int = 1000,
        episodic_days: int = 30,
    ) -> None:
        """``hass=None`` keeps everything in memory only (tests)."""
        self._items: dict[str, MemoryItem] = {}
        self._store: Store | None = (
            Store(hass, STORAGE_VERSION, STORAGE_KEY) if hass is not None else None
        )
        self.max_items = max_items
        self.episodic_days = episodic_days
        self.stats = {"recalls": 0, "hits": 0}  # since restart

    # -- persistence -------------------------------------------------------

    async def async_load(self) -> None:
        """Load persisted memory; a damaged entry is skipped, not fatal."""
        if self._store is None:
            return
        data = await self._store.async_load()
        if not isinstance(data, dict):
            return
        for raw in data.get("items", []):
            try:
                item = MemoryItem(**raw)
            except TypeError:
                continue
            if item.kind in KINDS:
                self._items[item.id] = item

    async def async_flush(self) -> int:
        """Write the memory to disk now (not after the delay); return the count."""
        if self._store is not None:
            await self._store.async_save(
                {"items": [i.as_dict() for i in self._items.values()]}
            )
        return len(self._items)

    def _save(self) -> None:
        if self._store is not None:
            self._store.async_delay_save(
                lambda: {"items": [i.as_dict() for i in self._items.values()]}, 10
            )

    # -- writing -------------------------------------------------------------

    def remember(  # noqa: PLR0913
        self,
        kind: str,
        text: str,
        *,
        source: str,
        tags: list[str] | None = None,
        data: dict[str, Any] | None = None,
        confidence: float = 0.8,
        key: str | None = None,
    ) -> MemoryItem:
        """
        Store one memory.

        With ``key`` (kept as a ``key:<key>`` tag) an existing memory with the
        same key is replaced, so a rule that changes is not remembered twice.
        """
        if kind not in KINDS:
            msg = f"unknown memory kind {kind!r}"
            raise ValueError(msg)
        text = str(redact(text)).strip()[:500]
        if not text or not source.strip():
            msg = "a memory needs text and a source"
            raise ValueError(msg)
        all_tags = sorted({t.lower() for t in (tags or [])})
        if key:
            tag = f"key:{key}"
            all_tags = sorted({*all_tags, tag})
            for old in [i for i in self._items.values() if tag in i.tags]:
                del self._items[old.id]
        item = MemoryItem(
            kind=kind,
            text=text,
            source=source,
            tags=all_tags,
            data=redact(data or {}),
            confidence=min(1.0, max(0.0, confidence)),
        )
        self._items[item.id] = item
        self._trim()
        self._save()
        return item

    def forget(self, memory_id: str) -> bool:
        """Remove one memory; return whether it existed."""
        found = self._items.pop(memory_id, None) is not None
        if found:
            self._save()
        return found

    def reinforce(self, memory_id: str, amount: float = 0.1) -> None:
        """Raise confidence: the user or a verified outcome confirmed the memory."""
        if item := self._items.get(memory_id):
            item.confidence = min(1.0, item.confidence + amount)
            self._save()

    def contradict(self, memory_id: str, amount: float = 0.3) -> None:
        """Lower confidence on a contradiction; below the floor it is forgotten."""
        if item := self._items.get(memory_id):
            item.confidence -= amount
            if item.confidence < MIN_CONFIDENCE:
                del self._items[memory_id]
            self._save()

    # -- reading ---------------------------------------------------------------

    def get(self, memory_id: str) -> MemoryItem | None:
        """Return one memory by id."""
        return self._items.get(memory_id)

    def _rank(
        self,
        query: str,
        kind: str | None,
        tags: list[str] | None,
        limit: int,
    ) -> list[MemoryItem]:
        """Return the best matches, without counting them as used."""
        want = _words(query)
        need = {t.lower() for t in (tags or [])}
        scored: list[tuple[float, MemoryItem]] = []
        for item in self._items.values():
            if kind and item.kind != kind:
                continue
            if need and not need <= set(item.tags):
                continue
            overlap = len(want & (_words(item.text) | set(item.tags)))
            near = 0.0
            if want and not overlap:
                # no shared word: synonyms and similar spellings still count
                near = similarity(query, item.text)
                if near < NEAR_MIN:
                    continue
            score = overlap + near + item.confidence + min(item.uses, 10) * 0.05
            scored.append((score, item))
        scored.sort(key=lambda p: (p[0], p[1].created), reverse=True)
        return [item for _, item in scored[:limit]]

    def recall(
        self,
        query: str = "",
        *,
        kind: str | None = None,
        tags: list[str] | None = None,
        limit: int = 10,
    ) -> list[MemoryItem]:
        """
        Return the most relevant memories, best first.

        Relevance is word overlap with the text and tags, plus confidence and
        a small bonus for use and recency of use. Recalled memories count as
        used, which keeps useful ones from fading. Use ``recall_quiet`` for an
        engine's own bookkeeping: that is not the person's use of a memory.
        """
        out = self._rank(query, kind, tags, limit)
        self.stats["recalls"] += 1
        self.stats["hits"] += bool(out)
        now = utcnow().isoformat()
        for item in out:
            item.last_used = now
            item.uses += 1
        if out:
            self._save()
        return out

    def recall_quiet(
        self,
        query: str = "",
        *,
        kind: str | None = None,
        tags: list[str] | None = None,
        limit: int = 10,
    ) -> list[MemoryItem]:
        """
        Return the same matches as ``recall`` without counting any as used.

        For the engines that read their own records every cycle (lights,
        kitchen, music taste, logic): counting those made ``uses`` climb into
        the thousands and the recall statistics meaningless.
        """
        return self._rank(query, kind, tags, limit)

    def peek(self, tags: list[str] | None = None) -> list[MemoryItem]:
        """Return the memories that carry every tag, without counting a use."""
        need = {t.lower() for t in (tags or [])}
        return [i for i in self._items.values() if need <= set(i.tags)]

    def similar(
        self,
        query: str,
        *,
        kind: str | None = None,
        limit: int = 10,
        min_score: float = 0.45,
    ) -> list[tuple[float, MemoryItem]]:
        """
        Return (score, memory) by meaning, best first.

        Matches ignore diacritics and use synonyms (Serbian/English) and
        character trigrams, so a different wording or a typo still finds it.
        Unlike ``recall`` it does not count as use.
        """
        scored = [
            (similarity(query, f"{i.text} {' '.join(i.tags)}"), i)
            for i in self._items.values()
            if not kind or i.kind == kind
        ]
        scored = [(round(s, 3), i) for s, i in scored if s >= min_score]
        scored.sort(key=lambda p: (p[0], p[1].confidence), reverse=True)
        return scored[:limit]

    def export(self) -> list[dict[str, Any]]:
        """Return every memory as a plain dict (for a backup file)."""
        return [i.as_dict() for i in self._items.values()]

    def counts(self) -> dict[str, int]:
        """Return how many memories of each kind there are."""
        out = dict.fromkeys(KINDS, 0)
        for item in self._items.values():
            out[item.kind] += 1
        return out

    # -- upkeep ----------------------------------------------------------------

    def decay(self) -> int:
        """Drop unused episodic memories past their age; return how many."""
        cutoff = utcnow() - timedelta(days=self.episodic_days)
        stale = [
            i.id
            for i in self._items.values()
            if i.kind == "episodic"
            and i.uses == 0
            and (created := _parse(i.created)) is not None
            and created < cutoff
        ]
        for mid in stale:
            del self._items[mid]
        if stale:
            self._save()
        return len(stale)

    def _trim(self) -> None:
        """
        Keep at most ``max_items``: episodic first, least useful first.

        What the person said themselves (source "korisnik ...") goes last
        within its class, so a rule they stated outlives anything learned.
        """
        excess = len(self._items) - self.max_items
        if excess <= 0:
            return
        order = sorted(
            self._items.values(),
            key=lambda i: (
                i.kind != "episodic",  # episodic goes first
                i.source.startswith("korisnik"),  # said by the person: kept longest
                i.confidence + min(i.uses, 10) * 0.05,
                i.created,
            ),
        )
        for item in order[:excess]:
            del self._items[item.id]


def _parse(ts: str) -> datetime | None:
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None
