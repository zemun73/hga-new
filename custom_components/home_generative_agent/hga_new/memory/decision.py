"""
What to know before a complex action. Reads only; it cannot act.

The brief collects past experiences, active rules, current values and what the
gateway's policy says about each proposed call. It has no way to call a Home
Assistant service: execution, approval and verification stay in the Tool
Gateway, which checks everything again at that moment. Retrieved text never
changes a permission verdict.

Also here: repeated failures found in real records, reported as a hypothesis.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

from .graph import PROBLEM_OUTCOMES

if TYPE_CHECKING:
    from ..gateway.policy import ToolPolicy  # noqa: TID252
    from .rag import Retriever
    from .store import MemoryStore

PLAN = (
    "review the experiences and rules below",
    "confirm the current values",
    "send each permitted call through the Tool Gateway; ask where approval is needed",
    "check the verified result and record it",
)


def permission(
    policy: ToolPolicy,
    domain: str,
    service: str,
    entity_id: str,
    *,
    agent_id: str | None = None,
) -> dict[str, Any]:
    """Return what the policy says about one call (a preview, not an approval)."""
    rule = policy.rule_for(domain, service)
    protected = bool(policy.protected_hits([entity_id], agent_id))
    return {
        "call": f"{domain}.{service}",
        "entity_id": entity_id,
        "protected": protected,
        "capability": "blocked" if protected else rule.level.name,
        "risk": rule.risk.name,
    }


async def decision_brief(  # noqa: PLR0913
    query: str,
    *,
    memory: MemoryStore,
    policy: ToolPolicy,
    calls: tuple[tuple[str, str, str], ...] = (),
    retriever: Retriever | None = None,
    agent_id: str | None = None,
    history: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect everything relevant to ``query`` and the proposed ``calls``."""
    entities = tuple(dict.fromkeys(c[2] for c in calls))
    past: list[dict[str, Any]] = []
    live: list[dict[str, Any]] = []
    degraded: list[str] = []
    context = ""
    if retriever is not None:
        found = await retriever.retrieve(query, live_entities=entities)
        past, context, degraded = found.items, found.context, found.degraded
        if retriever.read_state is not None:
            # A decision always looks at the present, whatever the wording.
            live = [s for e in entities if (s := retriever.read_state(e))]
    return {
        "request": query,
        "rules": [i.as_dict() for i in memory.recall_quiet(query, tags=["rules"])],
        "experiences": [
            i.as_dict() for i in memory.recall_quiet(query, kind="episodic")
        ],
        "archived": past,
        "history": history,
        "context": context,
        "current": live,
        "permissions": [permission(policy, *call, agent_id=agent_id) for call in calls],
        "plan": list(PLAN),
        "executes": False,
        "degraded": degraded,
    }


def recurring(
    records: list[dict[str, Any]], *, min_count: int = 3, min_days: int = 2
) -> list[dict[str, Any]]:
    """
    Find the same call failing on the same entity again and again.

    Counted from recorded outcomes only. It is a hint of a repeating problem,
    not a proven cause and not a promise that it will happen again.
    """
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    seen: set[str] = set()
    for item in records:
        data = item.get("data") or {}
        rid = str(item.get("id"))
        if rid in seen or data.get("outcome") not in PROBLEM_OUTCOMES:
            continue
        seen.add(rid)
        for entity in data.get("entities") or ["?"]:
            groups[(str(data.get("tool")), str(entity))].append(
                str(item.get("created"))
            )
    found = [
        {
            "tool": tool,
            "entity_id": entity,
            "times": len(when),
            "days": len({w[:10] for w in when}),
            "last": max(when),
            "status": "hypothesis",
        }
        for (tool, entity), when in groups.items()
        if len(when) >= min_count and len({w[:10] for w in when}) >= min_days
    ]
    return sorted(found, key=lambda f: (f["times"], f["last"]), reverse=True)
