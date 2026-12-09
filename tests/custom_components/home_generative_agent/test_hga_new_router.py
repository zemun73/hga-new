# ruff: noqa: S101, FBT003, ANN202, ANN003, D101
"""HGA NEW Model Router: selection, quotas, cooldowns and bounded fallback."""

from __future__ import annotations

from typing import Any

import pytest

from custom_components.home_generative_agent.hga_new.model_router import (
    AuthError,
    BadRequestError,
    ChatResult,
    ModelGoneError,
    ModelInfo,
    ModelRouter,
    ModelSpec,
    NoModelAvailableError,
    QuotaTracker,
    RateLimitedError,
    TaskProfile,
    TransientError,
)
from custom_components.home_generative_agent.hga_new.model_router.adapters import (
    parse_retry_after,
)
from custom_components.home_generative_agent.hga_new.model_router.defaults import (
    build_specs,
    openrouter_free_specs,
)

ALL = frozenset(TaskProfile)
NOW = 1_796_000_000.0


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class FakeAdapter:
    """Answers from a per-model script: an exception or a text."""

    def __init__(self, provider: str, script: dict[str, list[Any]]) -> None:
        self.provider = provider
        self.script = script
        self.calls: list[tuple[str, Any]] = []

    async def chat(self, model, messages, *, tools=None, **_: Any) -> ChatResult:
        self.calls.append((model, tools))
        steps = self.script.get(model, ["ok"])
        step = steps.pop(0) if len(steps) > 1 else steps[0]
        if isinstance(step, Exception):
            raise step
        return ChatResult(
            text=f"{model}:{step}", model=model, prompt_tokens=3, completion_tokens=4
        )


def spec(provider: str, model: str, prio: int, **kw: Any) -> ModelSpec:
    return ModelSpec(
        provider=provider,
        model=model,
        profiles=kw.pop("profiles", ALL),
        priority=prio,
        **kw,
    )


MSG = [{"role": "user", "content": "hi"}]


async def test_primary_model_answers_first() -> None:
    oc = FakeAdapter("opencode", {})
    router = ModelRouter(
        {"opencode": oc},
        [spec("opencode", "big-pickle", 1), spec("opencode", "iceman-free", 0)],
        QuotaTracker(),
    )
    res = await router.complete(TaskProfile.PLAN, MSG)
    assert res.model_key == "opencode/iceman-free"
    assert res.result.text == "iceman-free:ok"
    assert [a.outcome for a in res.attempts] == ["ok"]


async def test_rate_limit_falls_back_and_cools_down() -> None:
    clock = Clock()
    quota = QuotaTracker(clock)
    oc = FakeAdapter(
        "opencode", {"iceman-free": [RateLimitedError("slow", retry_after=120)]}
    )
    router = ModelRouter(
        {"opencode": oc},
        [spec("opencode", "iceman-free", 0), spec("opencode", "big-pickle", 1)],
        quota,
    )
    res = await router.complete(TaskProfile.PLAN, MSG)
    assert res.model_key == "opencode/big-pickle"
    assert res.attempts[0].outcome == "rate_limited"
    # Cooling down: the next request skips iceman without calling it.
    oc.calls.clear()
    res2 = await router.complete(TaskProfile.PLAN, MSG)
    assert res2.model_key == "opencode/big-pickle"
    assert [c[0] for c in oc.calls] == ["big-pickle"]
    assert quota.snapshot()["opencode/iceman-free"]["cooldown_s"] == pytest.approx(120)
    clock.t += 121
    oc.script["iceman-free"] = ["ok"]
    res3 = await router.complete(TaskProfile.PLAN, MSG)
    assert res3.model_key == "opencode/iceman-free"


async def test_rate_limit_without_hint_backs_off_exponentially() -> None:
    clock = Clock()
    quota = QuotaTracker(clock)
    assert quota.record_rate_limit("m", None) == 30
    assert quota.record_rate_limit("m", None) == 60
    assert quota.record_rate_limit("m", None) == 120
    quota.record_success("m")
    assert quota.record_rate_limit("m", None) == 30


async def test_auth_error_disables_every_model_of_the_provider() -> None:
    quota = QuotaTracker()
    oc = FakeAdapter(
        "opencode", {"iceman-free": [AuthError("bad password", status=401)]}
    )
    router = ModelRouter(
        {"opencode": oc},
        [spec("opencode", "iceman-free", 0), spec("opencode", "big-pickle", 1)],
        quota,
    )
    with pytest.raises(NoModelAvailableError) as exc:
        await router.complete(TaskProfile.PLAN, MSG)
    outcomes = [(a.model_key, a.outcome) for a in exc.value.attempts]
    assert ("opencode/iceman-free", "auth") in outcomes
    assert ("opencode/big-pickle", "skipped") in outcomes
    snap = quota.snapshot()
    assert snap["opencode/big-pickle"]["disabled_reason"].startswith("auth")
    quota.enable("opencode/big-pickle")
    assert quota.can_use("opencode/big-pickle") == (True, None)


async def test_model_gone_is_disabled_permanently() -> None:
    quota = QuotaTracker()
    oc = FakeAdapter(
        "opencode", {"iceman-free": [ModelGoneError("free period over", status=404)]}
    )
    router = ModelRouter(
        {"opencode": oc},
        [spec("opencode", "iceman-free", 0), spec("opencode", "big-pickle", 1)],
        quota,
    )
    res = await router.complete(TaskProfile.PLAN, MSG)
    assert res.model_key == "opencode/big-pickle"
    assert quota.can_use("opencode/iceman-free")[0] is False


async def test_attempts_are_bounded_no_endless_retry() -> None:
    specs = [spec("p", f"m{i}", i) for i in range(10)]
    adapter = FakeAdapter("p", {f"m{i}": [TransientError("down")] for i in range(10)})
    router = ModelRouter({"p": adapter}, specs, QuotaTracker(), max_attempts=3)
    with pytest.raises(NoModelAvailableError) as exc:
        await router.complete(TaskProfile.FAST, MSG)
    assert len(adapter.calls) == 3
    assert sum(a.outcome == "transient" for a in exc.value.attempts) == 3
    assert sum(a.detail == "attempt budget used" for a in exc.value.attempts) == 7


async def test_transient_streak_opens_circuit() -> None:
    clock = Clock()
    quota = QuotaTracker(clock)
    assert quota.record_transient("m", "x") is False
    assert quota.record_transient("m", "x") is False
    assert quota.record_transient("m", "x") is True
    assert quota.can_use("m")[0] is False
    clock.t += 61
    assert quota.can_use("m") == (True, None)


async def test_rpm_limit_is_respected() -> None:
    clock = Clock()
    oc = FakeAdapter("p", {})
    router = ModelRouter(
        {"p": oc}, [spec("p", "a", 0, rpm=2), spec("p", "b", 1)], QuotaTracker(clock)
    )
    keys = [(await router.complete(TaskProfile.FAST, MSG)).model_key for _ in range(3)]
    assert keys == ["p/a", "p/a", "p/b"]
    clock.t += 61
    assert (await router.complete(TaskProfile.FAST, MSG)).model_key == "p/a"


async def test_tools_skip_models_known_without_tools_and_learn() -> None:
    adapter = FakeAdapter(
        "p", {"notools": ["ok"], "unknown": [BadRequestError("tools not supported")]}
    )
    specs = [
        spec("p", "notools", 0, supports_tools=False),
        spec("p", "unknown", 1),
        spec("p", "withtools", 2, supports_tools=True),
    ]
    router = ModelRouter({"p": adapter}, specs, QuotaTracker())
    tools = [{"type": "function", "function": {"name": "x", "parameters": {}}}]
    res = await router.complete(TaskProfile.TOOL_CALLING, MSG, tools=tools)
    # Known tool support goes before unknown; notools is never asked.
    assert res.model_key == "p/withtools"
    assert [c[0] for c in adapter.calls] == ["withtools"]


async def test_request_too_large_is_skipped() -> None:
    adapter = FakeAdapter("p", {})
    router = ModelRouter(
        {"p": adapter},
        [spec("p", "small", 0, context_window=10), spec("p", "big", 1)],
        QuotaTracker(),
    )
    res = await router.complete(
        TaskProfile.FAST, [{"role": "user", "content": "x" * 400}]
    )
    assert res.model_key == "p/big"
    assert "request" in (res.attempts[0].detail or "")


async def test_context_is_kept_across_fallback() -> None:
    adapter = FakeAdapter("p", {"a": [TransientError("x")]})
    seen: list[Any] = []
    orig = adapter.chat

    async def spy(model, messages, **kw):
        seen.append(messages)
        return await orig(model, messages, **kw)

    adapter.chat = spy  # type: ignore[method-assign]
    router = ModelRouter(
        {"p": adapter}, [spec("p", "a", 0), spec("p", "b", 1)], QuotaTracker()
    )
    await router.complete(TaskProfile.PLAN, MSG)
    assert seen[0] is seen[1] is MSG


async def test_specs_without_adapter_are_not_routable() -> None:
    router = ModelRouter({}, [spec("gemini", "g", 0)], QuotaTracker())
    assert router.specs == []
    with pytest.raises(NoModelAvailableError):
        await router.complete(TaskProfile.FAST, MSG)


def test_reserves_are_off_by_default() -> None:
    specs = build_specs({"opencode", "gemini", "groq"})
    assert [s.key for s in specs] == ["opencode/iceman-free", "opencode/big-pickle"]
    with_reserve = build_specs({"opencode", "groq"}, reserve_providers={"groq"})
    assert {s.provider for s in with_reserve} == {"opencode", "groq"}


def test_overrides_replace_defaults() -> None:
    specs = build_specs(
        {"opencode"}, [{"provider": "opencode", "model": "iceman-free", "priority": 5}]
    )
    by_key = {s.key: s for s in specs}
    assert by_key["opencode/iceman-free"].priority == 5
    assert by_key["opencode/iceman-free"].context_window == 262_144


def test_apply_model_list_disables_missing_and_fills_capabilities() -> None:
    quota = QuotaTracker()
    s1 = spec("p", "present", 0)
    s2 = spec("p", "retired", 1)
    router = ModelRouter({"p": FakeAdapter("p", {})}, [s1, s2], quota)
    disabled = router.apply_model_list(
        "p", [ModelInfo("present", context_window=4096, supports_tools=True)]
    )
    assert disabled == ["p/retired"]
    assert s1.supports_tools is True
    assert s1.context_window == 4096
    assert quota.can_use("p/retired")[0] is False


def test_openrouter_free_discovery_filters_and_orders() -> None:
    models = [
        ModelInfo("paid/model", 100000, True, False),
        ModelInfo("a/small:free", 8000, False, True),
        ModelInfo("b/big:free", 128000, True, True),
        ModelInfo("c/fake:free", 64000, True, False),  # priced: not free
    ]
    specs = openrouter_free_specs(models)
    assert [s.model for s in specs] == ["b/big:free", "a/small:free"]
    assert TaskProfile.TOOL_CALLING not in specs[1].profiles


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"retry-after": "7"}, 7.0),
        ({"x-ratelimit-reset-requests": "2m59.56s"}, 179.56),
        ({"x-ratelimit-reset-requests": "120ms"}, 0.12),
        ({"x-ratelimit-reset": str(int((NOW + 30) * 1000))}, 30.0),
        ({}, None),
    ],
)
def test_parse_retry_after(headers: dict[str, str], expected: float | None) -> None:
    got = parse_retry_after(headers, now=NOW)
    if expected is None:
        assert got is None
    else:
        assert got == pytest.approx(expected)
