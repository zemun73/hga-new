"""
The short form of an event for the fine-tuned Nano model.

One line in, a few tokens out: no instructions and no examples, so the model
answers much faster. Memory goes in as fields: how often this happened this week
and what the user said about it before. Standard library only, because the
training scripts load this file without Home Assistant. Not wired in yet.
"""

from __future__ import annotations

from typing import Any

ANSWERS = (
    "ignore",
    "note",
    "escalate",
    "task lighting",
    "task air_quality",
    "task climate",
    "task energy",
    "task device_health",
    "task habits",
)


def _level(value: float, limit: float) -> str:
    """Say how far past the limit a value is, so the model need not divide."""
    off = abs(value - limit) / max(abs(limit), 1.0)
    if off < 0.1:  # noqa: PLR2004
        return "slight"
    return "high" if off < 1.0 else "extreme"


def encode(event: dict[str, Any]) -> str:
    """Return the event as the one line the model was trained on."""
    parts = [str(event.get("event", "?")), str(event.get("topic", "?"))]
    if "value" in event and "limit" in event:
        parts.append(f"level={_level(float(event['value']), float(event['limit']))}")
    if "minutes" in event:
        minutes = float(event["minutes"])
        parts.append(
            "long=" + ("short" if minutes < 30 else "mid" if minutes < 60 else "long")  # noqa: PLR2004
        )
        if minutes >= 180:  # noqa: PLR2004
            parts.append("hours")
    for key, name in (("anyone_home", "home"), ("night", "night")):
        if key in event:
            parts.append(f"{name}={int(bool(event[key]))}")
    if event.get("by"):
        parts.append(f"by={event['by']}")
    if event.get("conflict"):
        parts.append("conflict")
    times = int(event.get("times") or 1)
    parts.append("times=" + ("1" if times == 1 else "2" if times == 2 else "many"))  # noqa: PLR2004
    parts.append(f"user={event.get('user') or 'none'}")
    return " ".join(parts) + " ->"


def decode(text: str) -> tuple[str, str] | None:
    """Return (action, task) from the model's answer, or None."""
    answer = " ".join(text.strip().split("\n")[0].split())
    if answer not in ANSWERS:
        return None
    action, _, task = answer.partition(" ")
    return action, task or "none"
