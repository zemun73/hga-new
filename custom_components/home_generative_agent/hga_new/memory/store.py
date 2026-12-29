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

import asyncio
import json
import logging
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.helpers.storage import Store

from ..gateway.audit import redact  # noqa: TID252
from ..types import utcnow  # noqa: TID252
from .archive import (
    DAMAGED,
    FORGOTTEN,
    MemoryArchive,
    make_entry,
    matches,
    record_id,
)
from .semantic import fold, similarity

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

LOGGER = logging.getLogger(__name__)

STORAGE_KEY = "home_generative_agent.hga_new_memory"
STORAGE_VERSION = 1
KINDS = ("episodic", "semantic", "preference", "procedural")
MIN_CONFIDENCE = 0.2
_WORD = re.compile(r"\w+", re.UNICODE)

MAX_ALIKE = 20  # "I did this to that" records kept per tool and device
_COUNTED_BY_ENGINES = 1000  # no person used one memory this often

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
        archive: MemoryArchive | None = None,
    ) -> None:
        """``hass=None`` keeps everything in memory only (tests)."""
        self._items: dict[str, MemoryItem] = {}
        # None: no archive, records are dropped as before.
        self.archive = archive
        # Records that left the active set and are not yet in the archive file.
        # Saved in the same storage write as the items, so none is in limbo.
        self._outbox: list[dict[str, Any]] = []
        self._drain_lock = asyncio.Lock()
        self._drain_pending = False
        self._store: Store | None = (
            Store(hass, STORAGE_VERSION, STORAGE_KEY) if hass is not None else None
        )
        self._hass = hass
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
        self._outbox = list(data.get("outbox", []))
        for raw in data.get("items", []):
            try:
                item = MemoryItem(**raw)
            except TypeError:
                self._quarantine(raw)
                continue
            if item.kind in KINDS:
                if item.uses > _COUNTED_BY_ENGINES:
                    item.uses = 0
                self._items[item.id] = item
            else:
                self._quarantine(raw)
        self._schedule_drain()

    async def async_flush(self) -> int:
        """Write the memory to disk now (not after the delay); return the count."""
        await self.async_drain_archive()
        if self._store is not None:
            await self._store.async_save(self._payload())
        return len(self._items)

    def _payload(self) -> dict[str, Any]:
        data: dict[str, Any] = {"items": [i.as_dict() for i in self._items.values()]}
        if self._outbox:  # kept even if the archive is switched off again
            data["outbox"] = list(self._outbox)
        return data

    def _save(self) -> None:
        if self._store is not None:
            self._store.async_delay_save(self._payload, 10)
        self._schedule_drain()

    # -- archive -------------------------------------------------------------

    def _retire(self, item: MemoryItem, reason: str) -> None:
        """Queue a record for the archive before it leaves the active set."""
        if self.archive is not None:
            self._outbox.append(make_entry(reason, item.as_dict()))

    def _quarantine(self, raw: Any) -> None:
        if self.archive is not None and isinstance(raw, dict):
            self._outbox.append(make_entry(DAMAGED, raw))

    def _schedule_drain(self) -> None:
        if (
            self._hass is None
            or self.archive is None
            or not self._outbox
            or self._drain_pending
        ):
            return
        self._drain_pending = True
        self._hass.async_create_task(
            self.async_drain_archive(), "hga_new memory archive"
        )

    def drain_archive(self) -> int:
        """
        Write queued records to the archive now; return how many left the queue.

        Blocking. A record leaves the queue only after it is on disk; on an
        error everything stays queued and is tried again later.
        """
        if self.archive is None or not self._outbox:
            return 0
        batch = list(self._outbox)
        try:
            self.archive.append(batch)
        except OSError as err:
            LOGGER.warning(
                "Memory archive not written (%s); %d record(s) kept in storage",
                err,
                len(batch),
            )
            return 0
        return self._drop_from_outbox(batch)

    async def async_drain_archive(self) -> int:
        """Write queued records from an executor; see ``drain_archive``."""
        if self._hass is None:
            return self.drain_archive()
        total = 0
        async with self._drain_lock:
            try:
                while self.archive is not None and self._outbox:
                    batch = list(self._outbox)
                    try:
                        await self._hass.async_add_executor_job(
                            self.archive.append, batch
                        )
                    except OSError as err:
                        LOGGER.warning(
                            "Memory archive not written (%s); %d record(s) kept",
                            err,
                            len(batch),
                        )
                        break
                    total += self._drop_from_outbox(batch)
                    if self._store is not None:
                        self._store.async_delay_save(self._payload, 10)
            finally:
                self._drain_pending = False
        return total

    def _drop_from_outbox(self, batch: list[dict[str, Any]]) -> int:
        done = {id(e) for e in batch}
        before = len(self._outbox)
        self._outbox = [e for e in self._outbox if id(e) not in done]
        return before - len(self._outbox)

    def _queued(self, memory_id: str) -> dict[str, Any] | None:
        for entry in reversed(self._outbox):
            if record_id(entry["item"]) == memory_id:
                return entry
        return None

    def archived_entry(self, memory_id: str) -> dict[str, Any] | None:
        """Return the newest archived version of a record. Blocking."""
        if self.archive is None:
            return None
        return self._queued(memory_id) or self.archive.get(memory_id)

    def search_archive(
        self,
        query: str = "",
        *,
        kind: str | None = None,
        limit: int = 10,
        include_forgotten: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Search records that are archived and not active. Blocking.

        Each result is the original record plus ``archive_reason``,
        ``archived_at`` and ``score``.
        """
        if self.archive is None:
            return []
        latest = {record_id(e["item"]): e for e in self.archive.entries()}
        latest.update({record_id(e["item"]): e for e in list(self._outbox)})
        hidden = {FORGOTTEN, DAMAGED} if not include_forgotten else set()
        found = []
        for rid, entry in latest.items():
            item = entry["item"]
            if (
                rid in self._items
                or entry["reason"] in hidden
                or (kind and item.get("kind") != kind)
            ):
                continue
            if score := matches(query, item):
                found.append(
                    {
                        **item,
                        "archive_reason": entry["reason"],
                        "archived_at": entry["archived_at"],
                        "score": round(score, 3),
                    }
                )
        found.sort(key=lambda r: (r["score"], str(r.get("created"))), reverse=True)
        return found[:limit]

    def reactivate(
        self, memory_id: str, *, include_forgotten: bool = False
    ) -> MemoryItem:
        """
        Bring an archived record back into the active set. Blocking.

        It keeps its id, text, metadata and creation time, and counts as used
        once. An already active id is returned unchanged.
        """
        if item := self._items.get(memory_id):
            return item
        return self._activate(
            self.archived_entry(memory_id), include_forgotten=include_forgotten
        )

    async def async_reactivate(
        self, memory_id: str, *, include_forgotten: bool = False
    ) -> MemoryItem:
        """Read the archive in an executor, then ``reactivate``."""
        if item := self._items.get(memory_id):
            return item
        if self._hass is None:
            return self.reactivate(memory_id, include_forgotten=include_forgotten)
        entry = await self._hass.async_add_executor_job(self.archived_entry, memory_id)
        return self._items.get(memory_id) or self._activate(
            entry, include_forgotten=include_forgotten
        )

    def _activate(
        self, entry: dict[str, Any] | None, *, include_forgotten: bool
    ) -> MemoryItem:
        if entry is None:
            msg = "no archived memory with that id"
            raise ValueError(msg)
        if entry["reason"] == FORGOTTEN and not include_forgotten:
            msg = "that memory was forgotten; ask for it explicitly"
            raise ValueError(msg)
        try:
            item = MemoryItem(**entry["item"])
        except TypeError as err:
            msg = "the archived record is damaged"
            raise ValueError(msg) from err
        if item.kind not in KINDS:
            msg = f"unknown memory kind {item.kind!r}"
            raise ValueError(msg)
        keys = {t for t in item.tags if t.startswith("key:")}
        if any(keys & set(other.tags) for other in self._items.values()):
            msg = "a newer memory with the same key is active"
            raise ValueError(msg)
        item.uses += 1  # a used memory does not fade by age
        item.last_used = utcnow().isoformat()
        self._items[item.id] = item
        self._trim(keep=item.id)
        self._save()
        return item

    async def async_withdraw(self, memory_id: str) -> bool:
        """Hide an archived record from search; it stays in the file."""
        if self.archive is None:
            return False
        if self._hass is None:
            entry = self.archived_entry(memory_id)
        else:
            entry = await self._hass.async_add_executor_job(
                self.archived_entry, memory_id
            )
        if entry is None:
            return False
        self._outbox.append(make_entry(FORGOTTEN, entry["item"]))
        self._save()
        return True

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
        skip_same: bool = False,
    ) -> MemoryItem:
        """
        Store one memory.

        With ``key`` (kept as a ``key:<key>`` tag) an existing memory with the
        same key is replaced, so a rule that changes is not remembered twice.
        With ``skip_same`` an identical memory under that key is left as it is
        (same id and creation time): for knowledge written again at every start.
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
            olds = [i for i in self._items.values() if tag in i.tags]
            if skip_same and len(olds) == 1:
                new = (kind, text, source, all_tags, redact(data or {}))
                old = olds[0]
                now = (old.kind, old.text, old.source, old.tags, old.data)
                if _as_json(new) == _as_json(now) and old.confidence == confidence:
                    self._schedule_drain()
                    return old
            for old in olds:
                self._retire(old, "replaced")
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
        """Remove one memory from the active set; return whether it existed."""
        item = self._items.get(memory_id)
        if item is None:
            return False
        self._retire(item, FORGOTTEN)
        del self._items[memory_id]
        self._save()
        return True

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
                self._retire(item, "contradicted")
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
        out: dict[str, int] = {str(kind): 0 for kind in KINDS}
        for item in self._items.values():
            out[item.kind] += 1
        return out

    # -- upkeep ----------------------------------------------------------------

    def decay(self) -> int:
        """Drop unused old episodic memories and repeated routine; return how many."""
        cutoff = utcnow() - timedelta(days=self.episodic_days)
        stale = [
            i.id
            for i in self._items.values()
            if i.kind == "episodic"
            and i.uses == 0
            and (created := _parse(i.created)) is not None
            and created < cutoff
        ]
        gone = set(stale)
        stale += [i for i in self._repeated() if i not in gone]
        for mid in stale:
            self._retire(self._items[mid], "decay")
            del self._items[mid]
        if stale:
            self._save()
        else:
            self._schedule_drain()  # retry an earlier failed write
        return len(stale)

    def _repeated(self) -> list[str]:
        """Return the ids of routine records beyond the newest few alike."""
        alike: dict[tuple[str, ...], list[MemoryItem]] = {}
        for item in self._items.values():
            if item.kind == "episodic" and _is_routine(item):
                key = tuple(t for t in item.tags if not t.startswith("outcome:"))
                alike.setdefault(key, []).append(item)
        return [
            item.id
            for items in alike.values()
            for item in sorted(items, key=lambda i: i.created)[:-MAX_ALIKE]
        ]

    def _trim(self, *, keep: str | None = None) -> None:
        """
        Keep at most ``max_items``: episodic first, least useful first.

        What the person said themselves (source "korisnik ...") goes last
        within its class, so a rule they stated outlives anything learned.
        """
        excess = len(self._items) - self.max_items
        if excess <= 0:
            return
        order = sorted(
            (i for i in self._items.values() if i.id != keep),
            key=lambda i: (
                i.kind != "episodic",  # episodic goes first
                not _is_routine(i),  # "I did it" goes before anything learned
                i.source.startswith("korisnik"),  # said by the person: kept longest
                i.confidence + min(i.uses, 10) * 0.05,
                i.created,
            ),
        )
        for item in order[:excess]:
            self._retire(item, "limit")
            del self._items[item.id]


def _is_routine(item: MemoryItem) -> bool:
    """Return whether a memory only says that the brain carried something out."""
    return any(t == "execution" or t.startswith("action:") for t in item.tags)


def _as_json(value: Any) -> str:
    """Return a value as it reads back from storage (tuples become lists)."""
    return json.dumps(value, sort_keys=True, default=str)


def _parse(ts: str) -> datetime | None:
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None
