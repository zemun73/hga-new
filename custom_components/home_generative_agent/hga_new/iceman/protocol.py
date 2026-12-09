"""
ICEMAN's JSON action protocol (used when the model has no tool calling).

The model must answer with one JSON object:

    {
      "summary": "...",
      "facts": ["..."],          # read from the provided state only
      "assumptions": ["..."],
      "actions": [
        {"domain": "light", "service": "turn_off",
         "entity_ids": ["light.lampa_3"], "data": {}, "reason": "..."}
      ],
      "needs_user": null          # or a question for the user
    }

Parsing is strict: unknown keys are dropped, types are checked, and an action
may only target entities the task was scoped to. That scope comes from the
orchestrator, not from the model, so text inside device names or attributes
cannot widen what ICEMAN may touch (prompt-injection containment).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

MAX_ACTIONS = 10
_NAME = re.compile(r"^[a-z0-9_]{1,64}$")
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class ProtocolError(ValueError):
    """The model's answer does not follow the protocol."""


@dataclass(slots=True)
class ProposedAction:
    """One action as the model proposed it (validated)."""

    domain: str
    service: str
    entity_ids: list[str]
    data: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


@dataclass(slots=True)
class IcemanPlan:
    """A parsed answer."""

    summary: str
    facts: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    actions: list[ProposedAction] = field(default_factory=list)
    needs_user: str | None = None
    rejected: list[str] = field(default_factory=list)


def extract_json(text: str) -> dict[str, Any]:
    """Find the JSON object in a model answer (fenced or bare)."""
    candidates = [m.group(1) for m in _FENCE.finditer(text)]
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for chunk in candidates:
        try:
            obj = json.loads(chunk.strip())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    msg = "no JSON object in the answer"
    raise ProtocolError(msg)


def _str_list(value: Any, limit: int = 20) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(v)[:500] for v in value if isinstance(v, (str, int, float))][:limit]


def parse_plan(text: str, allowed_entities: set[str]) -> IcemanPlan:
    """Parse and validate an answer against the task's entity scope."""
    obj = extract_json(text)
    plan = IcemanPlan(
        summary=str(obj.get("summary", ""))[:1000],
        facts=_str_list(obj.get("facts")),
        assumptions=_str_list(obj.get("assumptions")),
        needs_user=(str(obj["needs_user"])[:500] if obj.get("needs_user") else None),
    )
    raw_actions = obj.get("actions") or []
    if not isinstance(raw_actions, list):
        msg = "'actions' must be a list"
        raise ProtocolError(msg)
    for i, raw in enumerate(raw_actions):
        if i >= MAX_ACTIONS:
            plan.rejected.append(f"more than {MAX_ACTIONS} actions; rest dropped")
            break
        if not isinstance(raw, dict):
            plan.rejected.append(f"action {i}: not an object")
            continue
        domain = str(raw.get("domain", ""))
        service = str(raw.get("service", ""))
        if not (_NAME.match(domain) and _NAME.match(service)):
            plan.rejected.append(f"action {i}: bad domain/service")
            continue
        ents = raw.get("entity_ids") or raw.get("entity_id") or []
        if isinstance(ents, str):
            ents = [ents]
        if not isinstance(ents, list) or not all(isinstance(e, str) for e in ents):
            plan.rejected.append(f"action {i}: bad entity_ids")
            continue
        outside = [e for e in ents if e not in allowed_entities]
        if outside or not ents:
            plan.rejected.append(
                f"action {i}: entities outside task scope: {outside or 'none given'}"
            )
            continue
        data = raw.get("data")
        if data is None:
            data = {}
        if not isinstance(data, dict):
            plan.rejected.append(f"action {i}: data must be an object")
            continue
        plan.actions.append(
            ProposedAction(
                domain=domain,
                service=service,
                entity_ids=list(dict.fromkeys(ents)),
                data=data,
                reason=str(raw.get("reason", ""))[:500],
            )
        )
    return plan
