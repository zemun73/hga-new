"""
Sort one house event into: ignore, note, task or escalate.

Standard library only, so the evaluation script can load this file without Home
Assistant. It has no way to call a service or write memory: it returns a
decision and nothing else. Safety events never reach the model, and when the
model is slow, wrong or unsure the fixed rules decide.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

ACTIONS = ("ignore", "note", "task", "escalate")
TASKS = (
    "none",
    "lighting",
    "air_quality",
    "climate",
    "energy",
    "device_health",
    "habits",
)
SAFETY = frozenset({"smoke", "gas", "water_leak", "carbon_monoxide", "alarm"})
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"enum": list(ACTIONS)},
        "task": {"enum": list(TASKS)},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["action", "task", "confidence"],
    "additionalProperties": False,
}
SYSTEM = (
    "You sort one smart home event. Answer with JSON only.\n"
    "action: ignore = normal, nothing to do. note = unusual but harmless, keep it. "
    "task = run one analysis now. escalate = a larger model must think: signals "
    "conflict, several things are wrong at once, or it is new and may matter.\n"
    "task: which analysis when action is task, otherwise none.\n"
    "confidence: 0 to 1."
)
MIN_CONFIDENCE = 0.5
# Worked examples: the small model follows these far better than the rules text.
EXAMPLES = (
    ({"event": "value_changed", "topic": "air", "value": 7}, "ignore", "none"),
    ({"event": "above_limit", "topic": "air", "value": 80}, "task", "air_quality"),
    ({"event": "unavailable", "topic": "device", "minutes": 2}, "ignore", "none"),
    (
        {"event": "unavailable", "topic": "device", "minutes": 90},
        "task",
        "device_health",
    ),
    ({"event": "user_override", "topic": "light", "times": 1}, "note", "none"),
    ({"event": "above_limit", "conflict": True}, "escalate", "none"),
)
_TASK_OF = {
    "light": "lighting",
    "air": "air_quality",
    "climate": "climate",
    "humidity": "climate",
    "power": "energy",
}


@dataclass(frozen=True, slots=True)
class Decision:
    """What to do about an event, and who decided."""

    action: str
    task: str = "none"
    confidence: float = 1.0
    source: str = "rules"


def rules(event: dict[str, Any]) -> Decision:  # noqa: PLR0911
    """Decide without a model; also the baseline the model has to beat."""
    kind = str(event.get("event", ""))
    topic = str(event.get("topic", ""))
    times = int(event.get("times") or 1)
    minutes = float(event.get("minutes") or 0)
    if kind in SAFETY:
        return Decision("escalate", source="safety")
    if event.get("conflict"):
        return Decision("escalate")
    if kind == "unavailable":
        if minutes >= 60:  # noqa: PLR2004
            return Decision("task", "device_health")
        return Decision("ignore")
    if kind == "action_failed":
        if times >= 3:  # noqa: PLR2004
            return Decision("task", "device_health")
        return Decision("note")
    if kind == "user_override":
        if times >= 3:  # noqa: PLR2004
            return Decision("task", "habits")
        return Decision("note")
    if kind in ("above_limit", "below_limit"):
        return Decision("task", _TASK_OF.get(topic, "device_health"))
    if kind == "left_on" and minutes >= 60 and event.get("anyone_home") is False:  # noqa: PLR2004
        return Decision("task", _TASK_OF.get(topic, "energy"))
    return Decision("ignore")


def messages(event: dict[str, Any]) -> list[dict[str, str]]:
    """Return the question for the model: examples, then the event as JSON."""
    out = [{"role": "system", "content": SYSTEM}]
    for example, action, task in EXAMPLES:
        answer = {"action": action, "task": task, "confidence": 0.9}
        out.append({"role": "user", "content": json.dumps(example, sort_keys=True)})
        out.append({"role": "assistant", "content": json.dumps(answer)})
    out.append({"role": "user", "content": json.dumps(event, sort_keys=True)})
    return out


def parse(text: str) -> Decision | None:
    """Return the model's decision, or None when it is not a valid one."""
    try:
        data = json.loads(text)
        action, task = data["action"], data["task"]
        confidence = float(data["confidence"])
    except (ValueError, TypeError, KeyError):
        return None
    if action not in ACTIONS or task not in TASKS or not 0 <= confidence <= 1:
        return None
    if (action == "task") != (task != "none"):
        return None
    return Decision(action, task, confidence, "model")


class NanoBrain:
    """The model behind brakes: safety bypass, repeat cache and daily limit."""

    def __init__(
        self,
        ask: Callable[[list[dict[str, str]], dict[str, Any]], Awaitable[str]],
        *,
        timeout_s: float = 8.0,
        repeat_s: float = 600.0,
        daily_escalations: int = 20,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """``ask`` sends the messages and the answer schema to the model."""
        self._ask = ask
        self._timeout = timeout_s
        self._repeat = repeat_s
        self._daily = daily_escalations
        self._clock = clock
        self._seen: dict[str, float] = {}
        self._escalated: list[float] = []
        self._lock = asyncio.Lock()  # one question at a time

    async def decide(self, event: dict[str, Any]) -> Decision:
        """Sort one event. Never raises for a model problem."""
        if str(event.get("event", "")) in SAFETY:
            return Decision("escalate", source="safety")
        async with self._lock:
            now = self._clock()
            key = json.dumps(event, sort_keys=True)
            self._seen = {k: t for k, t in self._seen.items() if now - t < self._repeat}
            if key in self._seen:
                return Decision("ignore", source="repeat")
            try:
                async with asyncio.timeout(self._timeout):
                    answer = parse(await self._ask(messages(event), SCHEMA))
            except (TimeoutError, OSError, ValueError):
                answer = None
            if answer is None or answer.confidence < MIN_CONFIDENCE:
                answer = rules(event)
            self._seen[key] = now
            if answer.action == "escalate":
                self._escalated = [t for t in self._escalated if now - t < 86400]  # noqa: PLR2004
                if len(self._escalated) >= self._daily:
                    return Decision("note", source="limit")
                self._escalated.append(now)
            return answer
