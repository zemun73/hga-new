"""
Relations between memories, read from what a record explicitly says.

Nodes: sensor, device, automation, event (the record), problem, solution,
result. Nothing is guessed: a solution exists only when a record names one.
Pure functions, stored by ``rag`` in two tables of the same database.
"""

from __future__ import annotations

import re
from typing import Any

_ENTITY = re.compile(
    r"\b(sensor|binary_sensor|light|switch|fan|climate|humidifier|media_player|"
    r"automation|script|cover|lock|vacuum|camera|input_boolean)\.([a-z0-9_]+)\b"
)
PROBLEM_OUTCOMES = ("failed", "error", "unverified")

Node = tuple[str, str]  # (type, name)


def entity_node(entity_id: str) -> Node:
    """Return the node of an entity, typed by its domain."""
    domain = entity_id.split(".", 1)[0]
    if domain in ("sensor", "binary_sensor"):
        return ("sensor", entity_id)
    if domain == "automation":
        return ("automation", entity_id)
    return ("device", entity_id)


def edges(rid: str, item: dict[str, Any]) -> list[tuple[Node, str, Node]]:
    """Return the (source, relation, target) edges one record states."""
    raw = item.get("data")
    data: dict[str, Any] = raw if isinstance(raw, dict) else {}
    text = " ".join(
        [str(item.get("text", "")), *map(str, item.get("tags") or []), str(data)]
    )
    event: Node = ("event", rid)
    entities = [entity_node(m.group(0)) for m in _ENTITY.finditer(text)]
    entities = list(dict.fromkeys(entities))
    out: list[tuple[Node, str, Node]] = [(event, "about", node) for node in entities]
    outcome = data.get("outcome")
    if outcome:
        out.append((event, "had_result", ("result", str(outcome))))
    problem = data.get("problem")
    if not problem and outcome in PROBLEM_OUTCOMES:
        problem = f"{data.get('tool', '?')} {outcome}"
    if problem:
        node = ("problem", str(problem)[:200])
        out += [(e, "had_problem", node) for e in entities]
        out.append((event, "reports", node))
        if solution := data.get("solution"):
            out.append((node, "solved_by", ("solution", str(solution)[:200])))
    return out
