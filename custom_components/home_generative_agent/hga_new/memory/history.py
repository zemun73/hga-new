"""
Past records about a question or some entities, for the decision brief.

Read-only: it reads the active memory and the archive, counts no use and calls
nothing. Facts are recorded data with date, source and confidence. Estimates
are counted from them and always marked as hypotheses. Matching is by entity
and by words, so a record worded differently can be missed.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

from ..gateway.audit import redact_text  # noqa: TID252
from .decision import recurring
from .past import _stems
from .rag import route

if TYPE_CHECKING:
    from .store import MemoryStore

MAX_TEXT = 200
MIN_CORRECTIONS = 3
# Replaced and forgotten records are no longer true and are never shown.
_USABLE = {"limit", "decay"}


def _entities(record: dict[str, Any]) -> set[str]:
    data = record.get("data") or {}
    found = {str(e) for e in data.get("entities") or []}
    if data.get("entity"):
        found.add(str(data["entity"]))
    found.update(
        t.removeprefix("entity:")
        for t in map(str, record.get("tags") or [])
        if t.startswith("entity:")
    )
    return found


def _fact(record: dict[str, Any]) -> dict[str, Any]:
    data = record.get("data") or {}
    return {
        "id": record.get("id"),
        "created": record.get("created"),
        "kind": record.get("kind"),
        "text": redact_text(str(record.get("text", "")))[:MAX_TEXT],
        "source": record.get("source"),
        "confidence": record.get("confidence"),
        "outcome": data.get("outcome"),
        "where": "archive" if "archive_reason" in record else "active",
    }


def history(
    memory: MemoryStore,
    query: str,
    entities: tuple[str, ...] = (),
    *,
    limit: int = 8,
    active: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Collect what was recorded about ``entities`` or ``query``. Blocking.

    From the event loop's executor, pass ``active`` (an export taken in the
    loop), so the live memory is not walked from another thread.
    """
    out: dict[str, Any] = {
        "searched": False,
        "facts": [],
        "corrections": [],
        "outcomes": {},
        "estimates": [],
        "matched": {"active": 0, "archive": 0},
    }
    if not entities and route(query).intent in ("smalltalk", "command"):
        return out
    out["searched"] = True
    records = [
        *(memory.export() if active is None else active),
        *(
            r
            for r in memory.search_archive("", limit=10**9)
            if r["archive_reason"] in _USABLE
        ),
    ]
    want = _stems(query)
    wanted = set(entities)
    matched: list[tuple[int, str, dict[str, Any]]] = []
    for record in records:
        if wanted and not wanted & _entities(record):
            continue
        tags = " ".join(map(str, record.get("tags") or []))
        hits = len(want & _stems(f"{record.get('text', '')} {tags}"))
        if wanted or hits:
            matched.append((hits, str(record.get("created", "")), record))
    matched.sort(key=lambda m: m[:2], reverse=True)
    found = [m[2] for m in matched]

    out["facts"] = [_fact(r) for r in found[:limit]]
    for record in found:
        out["matched"]["archive" if "archive_reason" in record else "active"] += 1

    outcomes: dict[str, Counter[str]] = {}
    for record in found:
        data = record.get("data") or {}
        if data.get("tool") and data.get("outcome"):
            for entity in data.get("entities") or ["-"]:
                key = f"{data['tool']} {entity}"
                outcomes.setdefault(key, Counter())[str(data["outcome"])] += 1
    out["outcomes"] = {k: dict(v) for k, v in sorted(outcomes.items())}

    corrections = sorted(
        (r for r in found if "feedback:correction" in (r.get("tags") or [])),
        key=lambda r: str(r.get("created", "")),
        reverse=True,
    )
    out["corrections"] = [_fact(r) for r in corrections[:limit]]

    out["estimates"] = recurring(found)
    per_entity = Counter(e for r in corrections for e in _entities(r))
    out["estimates"] += [
        {
            "pattern": "repeated_correction",
            "entity_id": entity,
            "times": times,
            "status": "hypothesis",
        }
        for entity, times in per_entity.most_common()
        if times >= MIN_CORRECTIONS
    ]
    return out
