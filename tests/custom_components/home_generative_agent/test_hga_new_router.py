# ruff: noqa: FBT003, ANN202, ANN003, D101
"""HGA NEW Model Router: selection, quotas, cooldowns and bounded fallback."""

from __future__ import annotations

import asyncio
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
    OpenAICompatibleAdapter,
    parse_retry_after,
)
from custom_components.home_generative_agent.hga_new.model_router.defaults import (
    build_specs,
    kilo_specs,
    opencode_free_specs,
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


class SlowAdapter(FakeAdapter):
    """A number in the script is how long the model takes to answer."""

    def __init__(self, provider: str, script: dict[str, list[Any]]) -> None:
        super().__init__(provider, script)
        self.cancelled: list[str] = []

    async def chat(self, model, messages, *, tools=None, **kw: Any) -> ChatResult:
        step = self.script.get(model, ["ok"])[0]
        if isinstance(step, float):
            self.calls.append((model, tools))
            try:
                await asyncio.sleep(step)
            except asyncio.CancelledError:
                self.cancelled.append(model)
                raise
            return ChatResult(text=model, model=model)
        return await super().chat(model, messages, tools=tools, **kw)


async def test_a_slow_model_gets_a_second_one_beside_it() -> None:
    adapter = SlowAdapter("p", {"slow": [30.0], "next": [0.01]})
    router = ModelRouter(
        {"p": adapter},
        [spec("p", "slow", 0), spec("p", "next", 1), spec("p", "third", 2)],
        QuotaTracker(),
        hedge_s=0.02,
    )
    res = await asyncio.wait_for(router.complete(TaskProfile.FAST, MSG), 5)
    assert res.model_key == "p/next"
    assert adapter.cancelled == ["slow"]
    assert [c[0] for c in adapter.calls] == ["slow", "next"]  # never all at once
    assert [(a.model_key, a.outcome) for a in res.attempts] == [
        ("p/slow", "slow"),
        ("p/next", "ok"),
    ]
    assert router.quota.snapshot()["p/slow"]["failures"] == 0


async def test_a_slow_model_still_wins_when_the_second_fails() -> None:
    adapter = SlowAdapter("p", {"slow": [0.1], "bad": [TransientError("x")]})
    router = ModelRouter(
        {"p": adapter},
        [spec("p", "slow", 0), spec("p", "bad", 1)],
        QuotaTracker(),
        hedge_s=0.01,
    )
    res = await router.complete(TaskProfile.FAST, MSG)
    assert res.model_key == "p/slow"


async def test_a_quick_model_is_asked_alone() -> None:
    adapter = SlowAdapter("p", {})
    router = ModelRouter(
        {"p": adapter},
        [spec("p", "a", 0), spec("p", "b", 1)],
        QuotaTracker(),
        hedge_s=1.0,
    )
    await router.complete(TaskProfile.FAST, MSG)
    assert [c[0] for c in adapter.calls] == ["a"]


async def test_cancelling_the_request_stops_the_models() -> None:
    adapter = SlowAdapter("p", {"slow": [30.0]})
    router = ModelRouter({"p": adapter}, [spec("p", "slow", 0)], QuotaTracker())
    task = asyncio.ensure_future(router.complete(TaskProfile.FAST, MSG))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert adapter.cancelled == ["slow"]


async def test_a_shared_allowance_rests_the_whole_group() -> None:
    adapter = FakeAdapter("p", {"a": [RateLimitedError("used up")]})
    router = ModelRouter(
        {"p": adapter},
        [
            spec("p", "a", 0, limit_group="zen"),
            spec("p", "b", 1, limit_group="zen"),
            spec("p", "c", 2),
        ],
        QuotaTracker(),
    )
    res = await router.complete(TaskProfile.FAST, MSG)
    assert res.model_key == "p/c"
    assert [c[0] for c in adapter.calls] == ["a", "c"]


def test_only_the_free_opencode_models_are_added() -> None:
    listed = [
        {"model": "opencode/big-pickle", "enabled": True, "free": True},
        {"model": "opencode/x-free", "enabled": True, "free": True},
        {"model": "opencode/hy-flash-free", "enabled": True, "free": True},
        {"model": "opencode/off-free", "enabled": False, "free": True},
        {"model": "opencode/paid", "enabled": True, "free": True},
        {"model": "opencode-go/big", "enabled": True, "free": True},
    ]
    specs = opencode_free_specs(listed)
    assert [s.model for s in specs] == [
        "opencode/hy-flash-free",
        "opencode/big-pickle",
        "opencode/x-free",
    ]
    assert {s.limit_group for s in specs} == {"opencode-zen"}
    assert all(TaskProfile.TOOL_CALLING not in s.profiles for s in specs)


def last(model: str, prio: int = 0) -> ModelSpec:
    return spec("p", model, prio, last_resort=True)


async def test_a_last_resort_waits_for_a_slow_model() -> None:
    adapter = SlowAdapter("p", {"slow": [0.1]})
    router = ModelRouter(
        {"p": adapter}, [last("k"), spec("p", "slow", 5)], QuotaTracker(), hedge_s=0.01
    )
    res = await router.complete(TaskProfile.FAST, MSG, prefer=("p/k",))
    assert res.model_key == "p/slow"
    assert [c[0] for c in adapter.calls] == ["slow"]


async def test_a_last_resort_answers_when_all_others_failed() -> None:
    adapter = FakeAdapter(
        "p", {"a": [TransientError("x")], "b": [RateLimitedError("y")]}
    )
    router = ModelRouter(
        {"p": adapter},
        [last("k"), spec("p", "a", 1), spec("p", "b", 2)],
        QuotaTracker(),
        max_attempts=2,
        hedge_s=1.0,
    )
    res = await router.complete(TaskProfile.FAST, MSG)
    assert res.model_key == "p/k"
    assert [c[0] for c in adapter.calls] == ["a", "b", "k"]


async def test_a_last_resort_rests_while_another_model_is_untried() -> None:
    adapter = FakeAdapter("p", {"a": [TransientError("x")]})
    router = ModelRouter(
        {"p": adapter},
        [last("k"), spec("p", "a", 1), spec("p", "b", 2)],
        QuotaTracker(),
        max_attempts=1,
    )
    with pytest.raises(NoModelAvailableError):
        await router.complete(TaskProfile.FAST, MSG)
    assert [c[0] for c in adapter.calls] == ["a"]


async def test_a_second_opinion_never_uses_a_last_resort() -> None:
    adapter = FakeAdapter("p", {})
    router = ModelRouter({"p": adapter}, [last("k"), spec("p", "a", 1)], QuotaTracker())
    with pytest.raises(NoModelAvailableError):
        await router.complete(TaskProfile.FAST, MSG, avoid=frozenset({"p/a"}))
    assert adapter.calls == []


def test_kilo_is_only_a_last_resort_and_sends_no_key() -> None:
    assert all(s.last_resort for s in kilo_specs())
    open_one = OpenAICompatibleAdapter("kilo", "", None, base_url="https://x/v1")
    assert open_one._headers() == {}
    keyed = OpenAICompatibleAdapter("y", "k", None, base_url="https://x/v1")
    assert keyed._headers() == {"Authorization": "Bearer k"}


def swarm(script: dict[str, list[Any]], *specs: ModelSpec):
    adapters = {s.provider: SlowAdapter(s.provider, script) for s in specs}
    return ModelRouter(adapters, list(specs), QuotaTracker(), swarm=3), adapters


async def test_the_quickest_of_the_swarm_wins_and_the_others_stop() -> None:
    router, ad = swarm(
        {"a": [30.0], "b": [0.02], "c": [30.0]},
        spec("p", "a", 0),
        spec("q", "b", 1),
        spec("r", "c", 2),
        spec("s", "d", 3),
    )
    res = await asyncio.wait_for(router.complete(TaskProfile.FAST, MSG), 5)
    assert res.model_key == "q/b"
    assert (ad["p"].cancelled, ad["r"].cancelled) == (["a"], ["c"])
    assert ad["s"].calls == []  # three at once, not everyone


async def test_a_swarm_takes_one_model_per_allowance_and_no_last_resort() -> None:
    router, ad = swarm(
        {"a": [0.05], "c": [0.05]},
        spec("p", "a", 0, limit_group="zen"),
        spec("p", "b", 1, limit_group="zen"),
        spec("q", "c", 2),
        spec("k", "kilo", 3, last_resort=True),
    )
    await router.complete(TaskProfile.FAST, MSG)
    assert [c[0] for c in ad["p"].calls] == ["a"]
    assert [c[0] for c in ad["q"].calls] == ["c"]
    assert ad["k"].calls == []


async def test_the_next_in_line_replaces_one_out_of_its_allowance() -> None:
    router, ad = swarm(
        {"a": [RateLimitedError("used up")], "b": [30.0], "c": [30.0], "d": [0.02]},
        *(spec(p, m, n) for n, (p, m) in enumerate(["pa", "qb", "rc", "sd"])),
    )
    res = await asyncio.wait_for(router.complete(TaskProfile.FAST, MSG), 5)
    assert res.model_key == "s/d"
    assert ad["q"].cancelled == ["b"]


async def test_an_unusable_quick_answer_does_not_win() -> None:
    router, _ = swarm({"b": [0.05]}, spec("p", "a", 0), spec("q", "b", 1))
    res = await router.complete(TaskProfile.FAST, MSG, accept=lambda t: t == "b")
    assert res.model_key == "q/b"
    assert router.scores() == {"p/a": {"answers": 1, "bad": 1}}


async def test_no_usable_answer_goes_to_the_caller_not_to_a_last_resort() -> None:
    router, ad = swarm(
        {"b": [0.05]},
        spec("p", "a", 0),
        spec("q", "b", 1),
        spec("k", "kilo", 2, last_resort=True),
    )
    res = await router.complete(TaskProfile.FAST, MSG, accept=lambda _: False)
    assert res.model_key == "q/b"
    assert ad["k"].calls == []


async def test_planning_and_preferred_models_get_no_swarm() -> None:
    router, ad = swarm({}, spec("p", "a", 0), spec("q", "b", 1))
    await router.complete(TaskProfile.PLAN, MSG)
    await router.complete(TaskProfile.FAST, MSG, prefer=("p/a",))
    assert len(ad["p"].calls) == 2
    assert ad["q"].calls == []
