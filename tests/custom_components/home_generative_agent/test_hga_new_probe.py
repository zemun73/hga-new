# ruff: noqa: S101
"""Model probe: each model is tried alone and one failure never stops the rest."""

from __future__ import annotations

import asyncio

from custom_components.home_generative_agent.hga_new.iceman.probe import (
    judge,
    probe_models,
)
from custom_components.home_generative_agent.hga_new.model_router.adapters import (
    ChatResult,
)
from custom_components.home_generative_agent.hga_new.model_router.errors import (
    RateLimitedError,
    TransientError,
)


class _Client:
    def __init__(self, behaviour: dict) -> None:
        self.behaviour = behaviour
        self.calls = []

    async def chat(self, model: str, messages: list, **kw: object) -> ChatResult:
        self.calls.append(model)
        what = self.behaviour[model]
        if isinstance(what, Exception):
            raise what
        return ChatResult(text=what, model=model)


def test_judge_accepts_the_right_json_even_with_noise():
    assert judge('```json\n{"zbir": 42, "jezik": "sr"}\n```') == {
        "json": True,
        "correct": True,
    }
    assert judge('{"zbir": 41}') == {"json": True, "correct": False}
    assert judge("zbir je 42") == {"json": False, "correct": False}
    assert judge("") == {"json": False, "correct": False}


def test_every_model_is_reported_and_failures_do_not_stop_the_rest():
    client = _Client(
        {
            "a/good": '{"zbir": 42, "jezik": "sr"}',
            "a/limited": RateLimitedError("model limit", provider="opencode"),
            "a/broken": TransientError("boom", provider="opencode"),
            "a/wrong": "nemam pojma",
            "a/crash": RuntimeError("x"),
        }
    )
    rows = asyncio.run(probe_models(client, list(client.behaviour)))
    by = {r["model"]: r for r in rows}
    assert client.calls == list(client.behaviour)
    assert by["a/good"]["status"] == "ok"
    assert by["a/limited"]["status"] == "rate_limited"
    assert by["a/broken"]["status"] == "error"
    assert by["a/wrong"]["status"] == "bad_answer"
    assert by["a/crash"]["status"] == "error"
    assert all("seconds" in r for r in rows)
