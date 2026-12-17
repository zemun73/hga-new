# ruff: noqa: S101, D101
"""HGA NEW free-tier reserves: keys, routing order and model discovery."""

from __future__ import annotations

from typing import Any

from custom_components.home_generative_agent.hga_new.config import (
    CLEAR_KEY_MARK,
    CONF_RESERVE_GEMINI_KEY,
    CONF_RESERVE_GROQ_KEY,
    CONF_RESERVE_OPENROUTER_KEY,
    reserve_keys,
)
from custom_components.home_generative_agent.hga_new.model_router import (
    ChatResult,
    ModelInfo,
    ModelRouter,
    QuotaTracker,
    RateLimitedError,
    TaskProfile,
)
from custom_components.home_generative_agent.hga_new.model_router.defaults import (
    build_specs,
)
from custom_components.home_generative_agent.hga_new.model_router.discovery import (
    discover_reserve_models,
)

MSG = [{"role": "user", "content": "hi"}]


class FakeAdapter:
    def __init__(
        self,
        provider: str,
        *,
        fail: Exception | None = None,
        models: list[ModelInfo] | Exception | None = None,
    ) -> None:
        self.provider = provider
        self.fail = fail
        self.models = models if models is not None else []
        self.calls: list[str] = []

    async def chat(self, model: str, messages: Any, **_: Any) -> ChatResult:
        self.calls.append(model)
        if self.fail:
            raise self.fail
        return ChatResult(
            text=f"{self.provider}:{model}",
            model=model,
            prompt_tokens=1,
            completion_tokens=1,
        )

    async def list_models(self, **_: Any) -> list[ModelInfo]:
        if isinstance(self.models, Exception):
            raise self.models
        return self.models


def test_no_key_means_no_reserve() -> None:
    assert reserve_keys({}) == {}
    assert (
        reserve_keys({CONF_RESERVE_GEMINI_KEY: "  ", CONF_RESERVE_GROQ_KEY: None}) == {}
    )


def test_keys_are_stripped_and_the_clear_mark_is_ignored() -> None:
    keys = reserve_keys(
        {
            CONF_RESERVE_GEMINI_KEY: " abc ",
            CONF_RESERVE_GROQ_KEY: CLEAR_KEY_MARK,
            CONF_RESERVE_OPENROUTER_KEY: "or-key",
        }
    )
    assert keys == {"gemini": "abc", "openrouter": "or-key"}


def test_reserves_are_listed_only_for_providers_with_a_key() -> None:
    off = build_specs({"opencode"})
    assert {s.provider for s in off} == {"opencode"}
    on = build_specs({"opencode", "groq"}, reserve_providers={"groq"})
    assert {s.provider for s in on} == {"opencode", "groq"}
    assert all(s.priority >= 10 for s in on if s.provider == "groq")
    assert all(s.priority < 10 for s in on if s.provider == "opencode")


async def test_by_default_opencode_answers_first_and_a_reserve_takes_over_on_429() -> (
    None
):
    oc = FakeAdapter("opencode")
    gem = FakeAdapter("gemini")
    specs = build_specs({"opencode", "gemini"}, reserve_providers={"gemini"})
    router = ModelRouter({"opencode": oc, "gemini": gem}, specs, QuotaTracker())
    first = await router.complete(TaskProfile.FAST, MSG)
    assert first.result.text.startswith("opencode:")
    assert gem.calls == []

    oc2 = FakeAdapter(
        "opencode", fail=RateLimitedError("daily limit", provider="opencode")
    )
    gem2 = FakeAdapter("gemini")
    router2 = ModelRouter({"opencode": oc2, "gemini": gem2}, specs, QuotaTracker())
    second = await router2.complete(TaskProfile.FAST, MSG)
    assert second.result.text.startswith("gemini:")


async def test_discovery_switches_off_a_model_the_provider_no_longer_lists() -> None:
    specs = build_specs({"opencode", "groq"}, reserve_providers={"groq"})
    groq = FakeAdapter("groq", models=[ModelInfo("openai/gpt-oss-120b")])
    router = ModelRouter(
        {"opencode": FakeAdapter("opencode"), "groq": groq}, specs, QuotaTracker()
    )
    await discover_reserve_models(
        router, {"opencode": FakeAdapter("opencode"), "groq": groq}
    )
    off = {
        s.key
        for s in router.specs
        if not router.quota.can_use(s.key, rpm=None, rpd=None)[0]
    }
    assert "groq/qwen/qwen3-32b" in off
    assert "groq/openai/gpt-oss-120b" not in off


async def test_discovery_adds_openrouter_free_models_only() -> None:
    models = [
        ModelInfo(
            "a/free-one:free", context_window=100_000, supports_tools=True, free=True
        ),
        ModelInfo("b/paid", context_window=200_000, supports_tools=True, free=False),
    ]
    orr = FakeAdapter("openrouter", models=models)
    router = ModelRouter({"openrouter": orr}, [], QuotaTracker())
    await discover_reserve_models(router, {"openrouter": orr})
    assert [s.model for s in router.specs] == ["a/free-one:free"]


async def test_discovery_survives_an_unreachable_provider() -> None:
    specs = build_specs({"groq"}, reserve_providers={"groq"})
    groq = FakeAdapter("groq", models=RuntimeError("down"))
    router = ModelRouter({"groq": groq}, specs, QuotaTracker())
    await discover_reserve_models(router, {"groq": groq})
    assert len(router.specs) == len(specs)  # left as configured


def test_reserves_first_puts_opencode_last_only_when_a_reserve_exists() -> None:
    plain = build_specs({"opencode"}, reserves_first=True)
    assert all(s.priority < 10 for s in plain)
    both = build_specs(
        {"opencode", "gemini", "groq"},
        reserve_providers={"gemini", "groq"},
        reserves_first=True,
    )
    free = [s.priority for s in both if s.provider != "opencode"]
    oc = [s.priority for s in both if s.provider == "opencode"]
    assert max(free) < min(oc)


async def test_free_tier_answers_first_and_opencode_is_the_last_resort() -> None:
    specs = build_specs(
        {"opencode", "gemini"}, reserve_providers={"gemini"}, reserves_first=True
    )
    oc = FakeAdapter("opencode")
    gem = FakeAdapter("gemini")
    router = ModelRouter({"opencode": oc, "gemini": gem}, specs, QuotaTracker())
    first = await router.complete(TaskProfile.FAST, MSG)
    assert first.result.text.startswith("gemini:")
    assert oc.calls == []

    gem_down = FakeAdapter("gemini", fail=RateLimitedError("quota", provider="gemini"))
    oc2 = FakeAdapter("opencode")
    router2 = ModelRouter({"opencode": oc2, "gemini": gem_down}, specs, QuotaTracker())
    second = await router2.complete(TaskProfile.FAST, MSG)
    assert second.result.text.startswith("opencode:")
