"""Nano Brain's brakes: the model can be wrong, slow or gone."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from custom_components.home_generative_agent.hga_new.nano import NanoBrain, rules

OVERRIDE = {"entity": "light.hall", "event": "user_override", "times": 3}


def _model(*answers: str) -> Any:
    asked: list[Any] = []

    async def ask(messages: list[dict[str, str]], _: dict[str, Any]) -> str:
        asked.append(messages)
        return answers[min(len(asked), len(answers)) - 1]

    return ask, asked


def _json(action: str, task: str = "none", confidence: float = 0.9) -> str:
    return json.dumps({"action": action, "task": task, "confidence": confidence})


async def test_safety_never_reaches_the_model() -> None:
    ask, asked = _model(_json("ignore"))
    got = await NanoBrain(ask).decide({"event": "smoke"})
    assert (got.action, got.source, asked) == ("escalate", "safety", [])


async def test_bad_or_unsure_answers_fall_back_to_rules() -> None:
    for answer in ("nonsense", _json("task"), _json("ignore", confidence=0.1)):
        got = await NanoBrain(_model(answer)[0]).decide(OVERRIDE)
        assert got == rules(OVERRIDE)


async def test_a_dead_model_falls_back_to_rules() -> None:
    async def ask(*_: Any) -> str:
        raise ConnectionError

    assert await NanoBrain(ask).decide(OVERRIDE) == rules(OVERRIDE)


async def test_repeats_and_the_daily_limit_brake() -> None:
    ask, asked = _model(_json("escalate"))
    brain = NanoBrain(ask, daily_escalations=1)
    assert (await brain.decide({"event": "a"})).action == "escalate"
    assert (await brain.decide({"event": "a"})).source == "repeat"
    assert (await brain.decide({"event": "b"})).source == "limit"
    assert len(asked) == 2


def test_the_scenarios_use_known_answers() -> None:
    path = Path(__file__).parents[3] / "scripts/hga_nano_scenarios.json"
    cases = json.loads(path.read_text())
    assert cases
    for case in cases:
        assert (case["action"] == "task") == (case["task"] != "none")
