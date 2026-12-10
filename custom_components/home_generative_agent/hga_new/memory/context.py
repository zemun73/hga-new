"""
What the brain has learned, as short notes for a task.

Read-only and advisory: a note never approves or runs anything (approval stays
with the gateway and the user), a rejection is a fact that fades, and every
learned line says its source, date and confidence. It looks at the ledger's
learned success rates, what the user approved or rejected before, the room and
relations of the entities, and how suggestions were received, and returns a few
lines the model gets as context. It never calls anything.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from .suggestions import REJECT_TTL_S

if TYPE_CHECKING:
    from .knowledge import HouseKnowledge
    from .store import MemoryItem, MemoryStore
    from .suggestions import SuggestionTracker

MAX_NOTES = 8
MAX_ENTITIES = 5
_REJECTION_AGE = timedelta(seconds=REJECT_TTL_S)


def _stamp(m: MemoryItem) -> str:
    """Return where, when and how sure a learned thing is, for the model."""
    return f"[izvor: {m.source}; {m.created[:10]}; pouzdanost {m.confidence:.2f}]"


def _fresh(m: MemoryItem) -> bool:
    """Return True while a remembered rejection is younger than its time limit."""
    try:
        made = datetime.fromisoformat(m.created)
    except ValueError:
        return False
    if made.tzinfo is None:
        made = made.replace(tzinfo=UTC)
    return datetime.now(UTC) - made < _REJECTION_AGE


def suggestion_key(tool: str, entity_id: str) -> str:
    """Return the key the tracker uses for one tool on one entity."""
    return f"{tool}:{entity_id}"


def learned_notes(
    memory: MemoryStore,
    knowledge: HouseKnowledge | None,
    suggestions: SuggestionTracker | None,
    entity_ids: list[str],
) -> list[str]:
    """Return up to ``MAX_NOTES`` lines about what is known of these entities."""
    notes: list[str] = []
    for eid in entity_ids[:MAX_ENTITIES]:
        if knowledge is not None:
            room = knowledge.room_of(eid)
            if room:
                notes.append(f"{eid} je u prostoriji {room}.")
            notes.extend(
                f"{r['from']} se odnosi na {r['to']} ({r['role']})."
                for r in knowledge.related(eid)[:2]
            )
        notes.extend(
            f"{m.text} [{m.data.get('status')}, {_stamp(m)}]"
            for m in memory.recall(
                "", tags=["climate:summary", f"entity:{eid}"], limit=1
            )
        )
        for m in memory.recall(
            "", kind="procedural", tags=["learned", f"entity:{eid}"], limit=3
        ):
            d = m.data
            if d.get("stale"):
                notes.append(
                    f"Ranije je {d['tool']} na {eid} uspevao ({d['good']} od "
                    f"{d['total']}), ali poslednji put nije: to više ne važi, "
                    f"ne oslanjaj se na to. {_stamp(m)}"
                )
            elif d.get("total"):
                notes.append(
                    f"Naučeno: {d['tool']} na {eid}: {d['good']} od "
                    f"{d['total']} uspešno. {_stamp(m)}"
                )
        rejected = [
            m
            for m in memory.recall("", tags=["rejection", f"entity:{eid}"], limit=3)
            if _fresh(m)
        ]
        notes.extend(
            f"Korisnik je ranije odbio {m.data.get('tool')} na {eid}. To je "
            f"samo podatak, ne zabrana: ako su se okolnosti promenile, možeš da "
            f"predložiš ponovo i tražiš odobrenje. {_stamp(m)}"
            for m in rejected
            if m.data.get("tool")
        )
        if suggestions is not None:
            for key, st in suggestions.status().items():
                if key.endswith(f":{eid}") and (st["rejected"] or st["suppressed"]):
                    note = f"Predlog {key} je odbijen ili ignorisan; ne nudi ga."
                    if note not in notes:
                        notes.append(note)
    seen: set[str] = set()
    unique = [n for n in notes if not (n in seen or seen.add(n))]
    return unique[:MAX_NOTES]
