"""The AI climate brain: answers are checked, pacing and follow-up work."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from custom_components.home_generative_agent.hga_new.climate_brain import (
    ClimateBrain,
    Facts,
    parse_plan,
)
from custom_components.home_generative_agent.hga_new.model_router import (
    ProviderError,
)


@pytest.fixture(autouse=True)
def _checker_agrees(monkeypatch: pytest.MonkeyPatch) -> None:
    """Agree: these tests are about the brain, the checker has its own."""

    async def agree(*_args: object, **_kw: object) -> tuple[bool, str]:
        return True, ""

    monkeypatch.setattr(
        "custom_components.home_generative_agent.hga_new.critic.critique", agree
    )


def _facts(indoor: float, outdoor: float, fan: str = "auto") -> Facts:
    return Facts(
        indoor, outdoor, "heat", 22.0, fan,
        ("off", "cool", "dry", "fan_only", "heat", "auto"),
        ("auto", "low", "medium", "high"), 16.0, 30.0, 12,
    )  # fmt: skip


class _Router:
    def __init__(self, *answers: object) -> None:
        self.answers = list(answers)
        self.seen: list[str] = []

    async def complete(self, profile, messages, **kw):  # noqa: ANN003, ANN202
        self.seen.append(messages[1]["content"])
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return SimpleNamespace(result=SimpleNamespace(text=a), model_key="fake")


def test_parse_plan_drops_what_the_device_cannot_do() -> None:
    plan = parse_plan(
        '{"hvac_mode":"turbo","temperature":99,"fan_mode":"max"}', _facts(20, 5)
    )
    assert plan is not None
    assert plan.hvac_mode is None
    assert plan.temperature == 30
    assert plan.fan_mode is None


@pytest.mark.asyncio
async def test_cold_outside_then_warming_returns_fan_to_auto() -> None:
    router = _Router(
        json.dumps({"hvac_mode": "heat", "temperature": 26, "fan_mode": "high"}),
        json.dumps({"fan_mode": "auto", "why": "stan raste"}),
    )
    brain = ClimateBrain(router)
    first = await brain.turn(_facts(19.0, -5.0), 0.0)
    assert first.plan is not None
    assert first.plan.fan_mode == "high"
    brain.record(0.0, 19.0, first.plan, "verified")
    assert (await brain.turn(_facts(19.2, -5.0), 60.0)).kind == "idle"
    second = await brain.turn(_facts(20.6, -5.0), 1300.0)
    assert second.plan is not None
    assert second.plan.fan_mode == "auto"
    assert "19 °C" in router.seen[1]


@pytest.mark.asyncio
async def test_failure_hands_back_to_the_fixed_rules() -> None:
    brain = ClimateBrain(_Router(*[ProviderError("x")] * 3))  # one per profile
    turn = await brain.turn(_facts(19.0, -5.0), 0.0)
    assert turn.kind == "failed"
    assert not brain.owns(0.0)
