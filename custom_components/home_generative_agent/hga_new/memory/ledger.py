"""
What was done, what was expected, what happened, and what the user said.

``ExecutionLedger`` records every gateway outcome with the expected state and
the result, the user's approvals and rejections, and free feedback. From that
it learns in a checkable way: ``consolidate`` turns repeated outcomes of one
tool on one entity into a procedural fact with its counts ("9 of 10 verified"),
which is rewritten, not piled up, each time it runs.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from ..gateway.gateway import expected_state  # noqa: TID252
from ..types import ExecutionOutcome  # noqa: TID252

if TYPE_CHECKING:
    from ..gateway.gateway import GatewayResult  # noqa: TID252
    from ..types import AgentIdentity, ToolCall  # noqa: TID252
    from .store import MemoryStore

_GOOD = {ExecutionOutcome.VERIFIED.value, ExecutionOutcome.EXECUTED.value}
_NOISE = {ExecutionOutcome.DRY_RUN.value}
MIN_SAMPLES = 3
RECENT = 5  # how many of the latest outcomes show a change of conditions
STALE_DROP = 0.3  # the recent rate this far under the overall rate = it no longer holds
STALE_BELOW = 0.5


def _feedback_key(text: str, by: str, about: str | None) -> str:
    """Return a stable key so identical feedback is stored once."""
    norm = " ".join(text.lower().split())
    digest = hashlib.sha1(
        f"{by}|{about or ''}|{norm}".encode(), usedforsecurity=False
    ).hexdigest()[:16]
    return f"feedback-{digest}"


class ExecutionLedger:
    """Execution results, approvals and feedback, in the shared memory."""

    def __init__(self, memory: MemoryStore) -> None:
        """Bind to the shared memory store."""
        self._m = memory

    def record(
        self, ident: AgentIdentity, call: ToolCall, result: GatewayResult
    ) -> None:
        """Remember one gateway outcome with what was expected."""
        outcome = result.outcome.value
        if outcome in _NOISE:
            return
        state, attr, value = expected_state(call)
        expected = {"state": state, "attribute": attr, "value": value}
        eid = call.entity_ids[0] if call.entity_ids else ""
        self._m.remember(
            "episodic",
            f"{ident.agent_id}: {call.tool_id} {eid} -> {outcome}",
            source=f"izvršavanje ({ident.agent_id})",
            tags=[
                "execution",
                f"tool:{call.tool_id}",
                f"outcome:{outcome}",
                *([f"entity:{eid}"] if eid else []),
            ],
            data={
                "tool": call.tool_id,
                "entities": call.entity_ids,
                "outcome": outcome,
                "expected": expected,
                "detail": result.detail[:200],
                "reason": call.reason[:200],
            },
            confidence=0.7,
        )

    def record_decision(
        self, call_id: str, tool: str, entities: list[str], *, approved: bool, by: str
    ) -> None:
        """Remember a user's approval or rejection of a pending call."""
        word = "odobrio" if approved else "odbio"
        self._m.remember(
            "preference",
            f"Korisnik {by} je {word}: {tool} na {', '.join(entities) or '-'}",
            source=f"korisnik {by}",
            tags=[
                "approval" if approved else "rejection",
                f"tool:{tool}",
                *[f"entity:{e}" for e in entities[:5]],
            ],
            data={
                "call_id": call_id,
                "tool": tool,
                "entities": entities,
                "approved": approved,
            },
            confidence=1.0,
            # One answer per pending call, however often it is reported.
            key=f"decision-{call_id}",
        )

    def record_feedback(
        self,
        text: str,
        *,
        by: str,
        positive: bool | None = None,
        about: str | None = None,
    ) -> None:
        """Remember something the user said about what the brain did."""
        tag = (
            "neutral" if positive is None else ("positive" if positive else "negative")
        )
        self._m.remember(
            "preference",
            f"Povratna informacija ({tag}): {text}",
            source=f"korisnik {by}",
            tags=["feedback", tag, *([f"about:{about}"] if about else [])],
            data={"positive": positive, "about": about},
            confidence=1.0,
            # The same words from the same person about the same thing count once.
            key=_feedback_key(text, by, about),
        )

    def rejected_before(self, tool: str, entity_id: str) -> int:
        """Return how many times the user rejected this tool on this entity."""
        return len(
            self._m.recall(
                "", tags=["rejection", f"tool:{tool}", f"entity:{entity_id}"], limit=50
            )
        )

    def consolidate(self) -> int:
        """
        Rewrite per-tool success facts from the episodes; return the count.

        A learned fact is not forever. When the latest outcomes are much worse
        than the overall record, conditions have changed: the fact is rewritten
        as ``stale`` (low confidence, says so) so nobody relies on it. When the
        evidence has faded away (too few episodes left), the fact is forgotten.
        """
        groups: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
        for m in self._m.recall_quiet("", tags=["execution"], limit=1000):
            if m.kind != "episodic":
                continue
            d: dict[str, Any] = m.data
            for eid in d.get("entities") or [""]:
                groups[(d["tool"], eid)].append((m.created, d["outcome"]))
        written = 0
        kept: set[str] = set()
        for (tool, eid), rows in groups.items():
            if len(rows) < MIN_SAMPLES:
                continue
            outcomes = [o for _, o in sorted(rows)]
            good = sum(o in _GOOD for o in outcomes)
            rate = good / len(outcomes)
            latest = outcomes[-RECENT:]
            recent_rate = sum(o in _GOOD for o in latest) / len(latest)
            stale = (
                len(outcomes) > len(latest)
                and recent_rate < STALE_BELOW
                and rate - recent_rate >= STALE_DROP
            )
            key = f"learned-{tool}-{eid}"
            kept.add(f"key:{key}")
            tail = (
                f" NE VAŽI VIŠE: poslednjih {len(latest)} samo "
                f"{sum(o in _GOOD for o in latest)} uspešno."
                if stale
                else ""
            )
            self._m.remember(
                "procedural",
                f"{tool} na {eid or 'više entiteta'}: "
                f"{good} od {len(outcomes)} uspešno.{tail}",
                source="učenje iz izvršavanja (consolidate)",
                tags=[
                    "execution",
                    "learned",
                    f"tool:{tool}",
                    *(["stale"] if stale else []),
                    *([f"entity:{eid}"] if eid else []),
                ],
                data={
                    "tool": tool,
                    "entity": eid,
                    "good": good,
                    "total": len(outcomes),
                    "rate": round(rate, 3),
                    "recent_rate": round(recent_rate, 3),
                    "stale": stale,
                },
                confidence=0.2 if stale else round(0.4 + 0.5 * rate, 2),
                key=key,
            )
            written += 1
        for old in self._m.recall_quiet(
            "", kind="procedural", tags=["learned", "execution"], limit=1000
        ):
            if not any(t.startswith("key:learned-") for t in old.tags):
                continue
            if not (set(old.tags) & kept):
                self._m.forget(old.id)  # the evidence is gone
        return written
