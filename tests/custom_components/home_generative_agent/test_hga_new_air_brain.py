"""The AI air brain: answers are checked against the devices, the trend is asked."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from custom_components.home_generative_agent.hga_new.air_brain import (
    AirBrain,
    AirFacts,
    parse_plan,
)


@pytest.fixture(autouse=True)
def _checker_agrees(monkeypatch: pytest.MonkeyPatch) -> None:
    """Agree: these tests are about the brain, the checker has its own."""

    async def agree(*_args: object, **_kw: object) -> tuple[bool, str]:
        return True, ""

    monkeypatch.setattr(
        "custom_components.home_generative_agent.hga_new.critic.critique", agree
    )


def _facts(pm: float = 120.0) -> AirFacts:
    return AirFacts(
        pm, 150.0, 38.0, 23.0, 75, (0, 33, 50, 75), True,  # noqa: FBT003
        ("Level1", "Level2", "Level3"), "Level2", 12,
    )  # fmt: skip


class _Router:
    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.seen: list[str] = []

    async def complete(self, profile, messages, **kw):  # noqa: ANN003, ANN202
        self.seen.append(messages[1]["content"])
        return SimpleNamespace(
            result=SimpleNamespace(text=self.answers.pop(0)), model_key="fake"
        )


def test_parse_plan_snaps_speed_and_drops_unknown_level() -> None:
    plan = parse_plan(
        '{"purifier_pct": 60, "humidifier_level": "LevelX", "recheck_min": 1}',
        _facts(),
    )
    assert plan is not None
    assert plan.purifier_pct == 50
    assert plan.humidifier_level is None
    assert plan.recheck_min == 10


@pytest.mark.asyncio
async def test_plan_stays_in_force_and_is_asked_again_on_a_jump() -> None:
    router = _Router(
        json.dumps({"purifier_pct": 75, "recheck_min": 30}),
        json.dumps({"purifier_pct": 50, "recheck_min": 10}),
    )
    brain = AirBrain(router)
    assert await brain.turn(_facts(100.0), 0.0)
    assert brain.owns(10.0)
    assert not await brain.turn(_facts(101.0), 60.0)
    assert await brain.turn(_facts(150.0), 700.0)
    assert "poslednja odluka" in router.seen[1]
