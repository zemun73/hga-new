"""Which concrete model each role uses, chosen while the entry is set up."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from .const import (
    CHAT_MODEL_MAX_TOKENS,
    CHAT_MODEL_REPEAT_PENALTY,
    CHAT_MODEL_TOP_P,
    CONF_ANTHROPIC_CHAT_MODEL,
    CONF_ANTHROPIC_SENTINEL_MODEL,
    CONF_ANTHROPIC_SUMMARIZATION_MODEL,
    CONF_ANTHROPIC_VLM,
    CONF_CHAT_MODEL_PROVIDER,
    CONF_CHAT_MODEL_TEMPERATURE,
    CONF_CHAT_MODEL_TOP_P,
    CONF_CHAT_REASONING,
    CONF_CHAT_REASONING_BUDGET,
    CONF_CHAT_REASONING_BY_MODEL,
    CONF_GEMINI_CHAT_MODEL,
    CONF_GEMINI_SENTINEL_MODEL,
    CONF_GEMINI_SUMMARIZATION_MODEL,
    CONF_GEMINI_VLM,
    CONF_OLLAMA_CHAT_CONTEXT_SIZE,
    CONF_OLLAMA_CHAT_KEEPALIVE,
    CONF_OLLAMA_CHAT_MODEL,
    CONF_OLLAMA_REASONING,
    CONF_OLLAMA_SENTINEL_CONTEXT_SIZE,
    CONF_OLLAMA_SENTINEL_KEEPALIVE,
    CONF_OLLAMA_SENTINEL_MODEL,
    CONF_OLLAMA_SUMMARIZATION_CONTEXT_SIZE,
    CONF_OLLAMA_SUMMARIZATION_KEEPALIVE,
    CONF_OLLAMA_SUMMARIZATION_MODEL,
    CONF_OLLAMA_VLM,
    CONF_OLLAMA_VLM_CONTEXT_SIZE,
    CONF_OLLAMA_VLM_KEEPALIVE,
    CONF_OPENAI_CHAT_MODEL,
    CONF_OPENAI_COMPATIBLE_CHAT_MODEL,
    CONF_OPENAI_COMPATIBLE_SENTINEL_MODEL,
    CONF_OPENAI_COMPATIBLE_SUMMARIZATION_MODEL,
    CONF_OPENAI_COMPATIBLE_VLM,
    CONF_OPENAI_SENTINEL_MODEL,
    CONF_OPENAI_SUMMARIZATION_MODEL,
    CONF_OPENAI_VLM,
    CONF_SENTINEL_MODEL_PROVIDER,
    CONF_SENTINEL_MODEL_TEMPERATURE,
    CONF_SENTINEL_MODEL_TOP_P,
    CONF_SUMMARIZATION_MODEL_PROVIDER,
    CONF_SUMMARIZATION_MODEL_TEMPERATURE,
    CONF_SUMMARIZATION_MODEL_TOP_P,
    CONF_VLM_PROVIDER,
    CONF_VLM_TEMPERATURE,
    CONF_VLM_TOP_P,
    MODEL_CATEGORY_SPECS,
    RECOMMENDED_ANTHROPIC_CHAT_MODEL,
    RECOMMENDED_ANTHROPIC_SENTINEL_MODEL,
    RECOMMENDED_ANTHROPIC_SUMMARIZATION_MODEL,
    RECOMMENDED_ANTHROPIC_VLM,
    RECOMMENDED_CHAT_MODEL_PROVIDER,
    RECOMMENDED_CHAT_MODEL_TEMPERATURE,
    RECOMMENDED_GEMINI_CHAT_MODEL,
    RECOMMENDED_GEMINI_SENTINEL_MODEL,
    RECOMMENDED_GEMINI_SUMMARIZATION_MODEL,
    RECOMMENDED_GEMINI_VLM,
    RECOMMENDED_OLLAMA_CHAT_KEEPALIVE,
    RECOMMENDED_OLLAMA_CHAT_MODEL,
    RECOMMENDED_OLLAMA_CONTEXT_SIZE,
    RECOMMENDED_OLLAMA_REASONING,
    RECOMMENDED_OLLAMA_SENTINEL_KEEPALIVE,
    RECOMMENDED_OLLAMA_SENTINEL_MODEL,
    RECOMMENDED_OLLAMA_SUMMARIZATION_KEEPALIVE,
    RECOMMENDED_OLLAMA_SUMMARIZATION_MODEL,
    RECOMMENDED_OLLAMA_VLM,
    RECOMMENDED_OLLAMA_VLM_KEEPALIVE,
    RECOMMENDED_OPENAI_CHAT_MODEL,
    RECOMMENDED_OPENAI_COMPATIBLE_CHAT_MODEL,
    RECOMMENDED_OPENAI_COMPATIBLE_SENTINEL_MODEL,
    RECOMMENDED_OPENAI_COMPATIBLE_SUMMARIZATION_MODEL,
    RECOMMENDED_OPENAI_COMPATIBLE_VLM,
    RECOMMENDED_OPENAI_SENTINEL_MODEL,
    RECOMMENDED_OPENAI_SUMMARIZATION_MODEL,
    RECOMMENDED_OPENAI_VLM,
    RECOMMENDED_SENTINEL_MODEL_TEMPERATURE,
    RECOMMENDED_SUMMARIZATION_MODEL_PROVIDER,
    RECOMMENDED_SUMMARIZATION_MODEL_TEMPERATURE,
    RECOMMENDED_VLM_PROVIDER,
    RECOMMENDED_VLM_TEMPERATURE,
    SENTINEL_MIRO_STAT,
    SENTINEL_MODEL_PREDICT,
    SENTINEL_MODEL_REPEAT_PENALTY,
    SENTINEL_MODEL_TOP_P,
    SUMMARIZATION_MIRO_STAT,
    SUMMARIZATION_MODEL_PREDICT,
    SUMMARIZATION_MODEL_REPEAT_PENALTY,
    SUMMARIZATION_MODEL_TOP_P,
    VLM_MIRO_STAT,
    VLM_NUM_PREDICT,
    VLM_REPEAT_PENALTY,
    VLM_TOP_P,
)
from .core.utils import (
    gemini_sampling_configurable,
    gemini_served_model,
    is_edge_deployment,
    openai_api_configurable,
    reasoning_field,
    thinking_configurable,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from .core.fallback import (
        CircuitBreaker,
    )
    from .core.subentry_types import ModelProviderConfig
from .core.utils import ollama_provider_settings_url
from .migration import (  # noqa: F401 - part of the package's names
    async_migrate_entry,
)
from .proposal_services import (  # noqa: F401 - part of the package's names  # noqa: F401 - part of the package's names
    _approve_rule_proposal,
    _covered_builtin_rule_for_candidate,
    _preview_rule_proposal,
    _promote_discovery_candidate,
    _trigger_sentinel_discovery,
)
from .service_setup import (  # noqa: F401 - part of the package's names  # noqa: F401 - part of the package's names
    SENTINEL_NETWORK_DEVICE_SCHEMA,
    _async_require_admin,
)

LOGGER = logging.getLogger(__name__)


class NullChat:
    """Non-throwing fallback implementing common chat model methods."""

    async def ainvoke(self, _input: Any, _config: Any = None, **_kw: Any) -> str:
        """Return a placeholder response."""
        return "LLM unavailable."

    async def astream(
        self, _input: Any, _config: Any = None, **_kw: Any
    ) -> AsyncGenerator[str, Any]:
        """Return a placeholder response."""
        yield "LLM unavailable."

    def bind_tools(self, _tools: Any) -> NullChat:
        """Return self, as tool binding is a no-op for the fallback model."""
        return self

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        """Initialize the placeholder with the config it was given, if any."""
        self.config: dict[str, Any] = dict(config or {})

    def with_config(self, config: Any = None, **kwargs: Any) -> NullChat:
        """
        Return a placeholder that keeps the config, as a bound model does.

        It runs nothing, but a fallback of the primary's type reads the
        primary's model and context from it: with the primary down at setup,
        the fallback is the one that answers (#1022).
        """
        new = {**dict(config or {}), **kwargs}
        configurable = {
            **dict(self.config.get("configurable") or {}),
            **dict(new.get("configurable") or {}),
        }
        merged = {**self.config, **new}
        if configurable:
            merged["configurable"] = configurable
        return NullChat(merged)


def _top_p_if_set(top_p: float | None) -> dict[str, float]:
    """Return a configured top-p; without one the server keeps the model's own."""
    return {} if top_p is None else {"top_p": top_p}


def _ollama_provider_url(provider: ModelProviderConfig) -> str:
    """Return the Ollama URL a provider's models use, as setup keys it."""
    return ollama_provider_settings_url(provider.data.get("settings", {}))


# Model names that only one account can run: OpenAI fine-tunes and Gemini
# tuned models (#1022 review).
_ACCOUNT_MODEL_PREFIXES = ("ft:", "tunedModels/")


@dataclass(slots=True)
class RoleModels:
    """The models of the four roles, and the helpers the fallback chains use."""

    append_available_model: Any
    breaker_for: Any
    configured_model_for_provider: Any
    finalize_model_chain: Any
    chat_model: Any
    chat_provider: Any
    ollama_chat_model_options: Any
    sentinel_model: Any
    sentinel_provider: Any
    sum_provider: Any
    summarization_model: Any
    vision_model: Any
    vlm_provider: Any


def build_role_models(  # noqa: C901, PLR0912, PLR0913, PLR0915
    *,
    _head_model: Any,
    _model_instance_for_provider: Any,
    _provider_server: Any,
    anthropic_provider: Any,
    chain_servers: Any,
    gemini_provider: Any,
    model_deployments: Any,
    ollama_chat_url: Any,
    ollama_providers: Any,
    ollama_sentinel_url: Any,
    ollama_sum_url: Any,
    ollama_vlm_url: Any,
    openai_compatible_provider: Any,
    openai_provider: Any,
    options: Any,
    setup_model_fallbacks: Any,
) -> RoleModels:
    """Choose and configure the chat, vision, summary and Sentinel models."""
    # ----- Choose concrete models for roles from constants -----

    ollama_reasoning: bool = options.get(
        CONF_OLLAMA_REASONING, RECOMMENDED_OLLAMA_REASONING
    )
    chat_ollama_provider = ollama_providers.get(ollama_chat_url)
    vlm_ollama_provider = ollama_providers.get(ollama_vlm_url)
    summarization_ollama_provider = ollama_providers.get(ollama_sum_url)
    sentinel_ollama_provider = ollama_providers.get(ollama_sentinel_url)

    # CHAT
    chat_provider = options.get(
        CONF_CHAT_MODEL_PROVIDER, RECOMMENDED_CHAT_MODEL_PROVIDER
    )
    chat_temp = options.get(
        CONF_CHAT_MODEL_TEMPERATURE, RECOMMENDED_CHAT_MODEL_TEMPERATURE
    )
    chat_top_p_setting = options.get(CONF_CHAT_MODEL_TOP_P)
    chat_top_p = options.get(CONF_CHAT_MODEL_TOP_P, CHAT_MODEL_TOP_P)
    chat_reasoning = options.get(CONF_CHAT_REASONING)
    chat_reasoning_budget = options.get(CONF_CHAT_REASONING_BUDGET)
    chat_reasoning_by_model: dict[str, Any] = dict(
        options.get(CONF_CHAT_REASONING_BY_MODEL) or {}
    )

    def _chat_thinking_for_model(
        provider_type: str, model_name: Any, *, default_to_flat: bool = True
    ) -> dict[str, Any]:
        """
        Thinking configurable entries for a chat model, keyed by model name.

        The flat effective setting mirrors the primary chat model, so fallback
        models pass default_to_flat=False and only apply a remembered per-model
        entry.
        """
        remembered = chat_reasoning_by_model.get(str(model_name))
        if isinstance(remembered, Mapping):
            reasoning_val = remembered.get("reasoning")
            budget_val = remembered.get("budget")
            # A budget-only entry (older stored data) must not mask the flat
            # setting for the primary model.
            if reasoning_val is None and default_to_flat:
                reasoning_val = chat_reasoning
                budget_val = budget_val or chat_reasoning_budget
        elif default_to_flat:
            reasoning_val = chat_reasoning
            budget_val = chat_reasoning_budget
        else:
            return {}
        try:
            budget_int = int(budget_val) if budget_val else None
        except (TypeError, ValueError):
            budget_int = None
        return thinking_configurable(
            provider_type=provider_type,
            reasoning=reasoning_val,
            budget=budget_int,
            model=str(model_name),
        )

    ollama_chat_keep_alive = options.get(
        CONF_OLLAMA_CHAT_KEEPALIVE, RECOMMENDED_OLLAMA_CHAT_KEEPALIVE
    )
    ollama_chat_context_size = options.get(
        CONF_OLLAMA_CHAT_CONTEXT_SIZE, RECOMMENDED_OLLAMA_CONTEXT_SIZE
    )
    ollama_chat_model_options = {
        "temperature": chat_temp,
        "top_p": chat_top_p,
        "num_predict": CHAT_MODEL_MAX_TOKENS,
        "num_ctx": ollama_chat_context_size,
        "repeat_penalty": CHAT_MODEL_REPEAT_PENALTY,
        "keep_alive": ollama_chat_keep_alive,
    }
    if chat_provider == "openai":
        openai_chat_model = options.get(
            CONF_OPENAI_CHAT_MODEL, RECOMMENDED_OPENAI_CHAT_MODEL
        )
        chat_model = (_head_model("chat", openai_provider) or NullChat()).with_config(
            config={
                "configurable": {
                    "model_name": openai_chat_model,
                    "temperature": chat_temp,
                    "top_p": chat_top_p,
                    **openai_api_configurable(openai_chat_model),
                    **_chat_thinking_for_model("openai", openai_chat_model),
                }
            }
        )
    elif chat_provider == "openai_compatible":
        openai_compatible_chat_model = options.get(
            CONF_OPENAI_COMPATIBLE_CHAT_MODEL,
            RECOMMENDED_OPENAI_COMPATIBLE_CHAT_MODEL,
        )
        chat_model = (
            _head_model("chat", openai_compatible_provider) or NullChat()
        ).with_config(
            config={
                "configurable": {
                    "model_name": openai_compatible_chat_model,
                    "temperature": chat_temp,
                    **_top_p_if_set(chat_top_p_setting),
                    **_chat_thinking_for_model(
                        "openai_compatible", openai_compatible_chat_model
                    ),
                }
            }
        )
    elif chat_provider == "gemini":
        gemini_chat_model = options.get(
            CONF_GEMINI_CHAT_MODEL, RECOMMENDED_GEMINI_CHAT_MODEL
        )
        chat_model = (_head_model("chat", gemini_provider) or NullChat()).with_config(
            config={
                "configurable": {
                    "model": gemini_served_model(gemini_chat_model),
                    **gemini_sampling_configurable(
                        model=gemini_chat_model,
                        temperature=chat_temp,
                        top_p=chat_top_p,
                        recommended_temperature=RECOMMENDED_CHAT_MODEL_TEMPERATURE,
                    ),
                    **_chat_thinking_for_model("gemini", gemini_chat_model),
                }
            }
        )
    elif chat_provider == "anthropic":
        anthropic_chat_model = options.get(
            CONF_ANTHROPIC_CHAT_MODEL, RECOMMENDED_ANTHROPIC_CHAT_MODEL
        )
        chat_model = (
            _head_model("chat", anthropic_provider) or NullChat()
        ).with_config(
            config={
                "configurable": {
                    "model": anthropic_chat_model,
                    "temperature": chat_temp,
                    **_chat_thinking_for_model("anthropic", anthropic_chat_model),
                }
            }
        )
    else:
        ollama_chat_model = options.get(
            CONF_OLLAMA_CHAT_MODEL, RECOMMENDED_OLLAMA_CHAT_MODEL
        )
        rf_chat = reasoning_field(
            model=ollama_chat_model, enabled=ollama_reasoning, base_url=ollama_chat_url
        )
        ollama_chat_model_options = {**ollama_chat_model_options, **rf_chat}
        chat_model = (chat_ollama_provider or NullChat()).with_config(
            config={
                "configurable": {
                    "model": ollama_chat_model,
                    "temperature": chat_temp,
                    "top_p": chat_top_p,
                    "num_predict": CHAT_MODEL_MAX_TOKENS,
                    "num_ctx": ollama_chat_context_size,
                    "repeat_penalty": CHAT_MODEL_REPEAT_PENALTY,
                    "keep_alive": ollama_chat_keep_alive,
                    **rf_chat,
                }
            }
        )

    # VLM
    vlm_provider = options.get(CONF_VLM_PROVIDER, RECOMMENDED_VLM_PROVIDER)
    vlm_temp = options.get(CONF_VLM_TEMPERATURE, RECOMMENDED_VLM_TEMPERATURE)
    vlm_top_p_setting = options.get(CONF_VLM_TOP_P)
    vlm_top_p = options.get(CONF_VLM_TOP_P, VLM_TOP_P)
    if vlm_provider == "openai":
        openai_vlm = options.get(CONF_OPENAI_VLM, RECOMMENDED_OPENAI_VLM)
        vision_model = (_head_model("vlm", openai_provider) or NullChat()).with_config(
            config={
                "configurable": {
                    "model_name": openai_vlm,
                    "temperature": vlm_temp,
                    "top_p": vlm_top_p,
                    **openai_api_configurable(openai_vlm),
                }
            }
        )
    elif vlm_provider == "openai_compatible":
        vision_model = (
            _head_model("vlm", openai_compatible_provider) or NullChat()
        ).with_config(
            config={
                "configurable": {
                    "model_name": options.get(
                        CONF_OPENAI_COMPATIBLE_VLM, RECOMMENDED_OPENAI_COMPATIBLE_VLM
                    ),
                    "temperature": vlm_temp,
                    **_top_p_if_set(vlm_top_p_setting),
                }
            }
        )
    elif vlm_provider == "gemini":
        gemini_vlm = options.get(CONF_GEMINI_VLM, RECOMMENDED_GEMINI_VLM)
        vision_model = (_head_model("vlm", gemini_provider) or NullChat()).with_config(
            config={
                "configurable": {
                    "model": gemini_served_model(gemini_vlm),
                    **gemini_sampling_configurable(
                        model=gemini_vlm,
                        temperature=vlm_temp,
                        top_p=vlm_top_p,
                        recommended_temperature=RECOMMENDED_VLM_TEMPERATURE,
                    ),
                }
            }
        )
    elif vlm_provider == "anthropic":
        vision_model = (
            _head_model("vlm", anthropic_provider) or NullChat()
        ).with_config(
            config={
                "configurable": {
                    "model": options.get(CONF_ANTHROPIC_VLM, RECOMMENDED_ANTHROPIC_VLM),
                    "temperature": vlm_temp,
                }
            }
        )
    else:
        ollama_vlm = options.get(CONF_OLLAMA_VLM, RECOMMENDED_OLLAMA_VLM)
        rf_vlm = reasoning_field(
            model=ollama_vlm, enabled=ollama_reasoning, base_url=ollama_vlm_url
        )
        vision_model = (vlm_ollama_provider or NullChat()).with_config(
            config={
                "configurable": {
                    "model": ollama_vlm,
                    "temperature": vlm_temp,
                    "top_p": vlm_top_p,
                    "num_predict": VLM_NUM_PREDICT,
                    "num_ctx": options.get(
                        CONF_OLLAMA_VLM_CONTEXT_SIZE, RECOMMENDED_OLLAMA_CONTEXT_SIZE
                    ),
                    "repeat_penalty": VLM_REPEAT_PENALTY,
                    "mirostat": VLM_MIRO_STAT,
                    "keep_alive": options.get(
                        CONF_OLLAMA_VLM_KEEPALIVE, RECOMMENDED_OLLAMA_VLM_KEEPALIVE
                    ),
                    **rf_vlm,
                }
            }
        )

    # SUMMARIZATION
    sum_provider = options.get(
        CONF_SUMMARIZATION_MODEL_PROVIDER, RECOMMENDED_SUMMARIZATION_MODEL_PROVIDER
    )
    sum_temp = options.get(
        CONF_SUMMARIZATION_MODEL_TEMPERATURE,
        RECOMMENDED_SUMMARIZATION_MODEL_TEMPERATURE,
    )
    sum_top_p_setting = options.get(CONF_SUMMARIZATION_MODEL_TOP_P)
    sum_top_p = options.get(CONF_SUMMARIZATION_MODEL_TOP_P, SUMMARIZATION_MODEL_TOP_P)
    if sum_provider == "openai":
        openai_sum_model = options.get(
            CONF_OPENAI_SUMMARIZATION_MODEL, RECOMMENDED_OPENAI_SUMMARIZATION_MODEL
        )
        summarization_model = (
            _head_model("summarization", openai_provider) or NullChat()
        ).with_config(
            config={
                "configurable": {
                    "model_name": openai_sum_model,
                    "temperature": sum_temp,
                    "top_p": sum_top_p,
                    **openai_api_configurable(openai_sum_model),
                }
            }
        )
    elif sum_provider == "openai_compatible":
        summarization_model = (
            _head_model("summarization", openai_compatible_provider) or NullChat()
        ).with_config(
            config={
                "configurable": {
                    "model_name": options.get(
                        CONF_OPENAI_COMPATIBLE_SUMMARIZATION_MODEL,
                        RECOMMENDED_OPENAI_COMPATIBLE_SUMMARIZATION_MODEL,
                    ),
                    "temperature": sum_temp,
                    **_top_p_if_set(sum_top_p_setting),
                }
            }
        )
    elif sum_provider == "gemini":
        gemini_sum_model = options.get(
            CONF_GEMINI_SUMMARIZATION_MODEL,
            RECOMMENDED_GEMINI_SUMMARIZATION_MODEL,
        )
        summarization_model = (
            _head_model("summarization", gemini_provider) or NullChat()
        ).with_config(
            config={
                "configurable": {
                    "model": gemini_served_model(gemini_sum_model),
                    **gemini_sampling_configurable(
                        model=gemini_sum_model,
                        temperature=sum_temp,
                        top_p=sum_top_p,
                        recommended_temperature=(
                            RECOMMENDED_SUMMARIZATION_MODEL_TEMPERATURE
                        ),
                    ),
                }
            }
        )
    elif sum_provider == "anthropic":
        summarization_model = (
            _head_model("summarization", anthropic_provider) or NullChat()
        ).with_config(
            config={
                "configurable": {
                    "model": options.get(
                        CONF_ANTHROPIC_SUMMARIZATION_MODEL,
                        RECOMMENDED_ANTHROPIC_SUMMARIZATION_MODEL,
                    ),
                    "temperature": sum_temp,
                }
            }
        )
    else:
        ollama_summarization_model = options.get(
            CONF_OLLAMA_SUMMARIZATION_MODEL,
            RECOMMENDED_OLLAMA_SUMMARIZATION_MODEL,
        )
        rf_summarization = reasoning_field(
            model=ollama_summarization_model,
            enabled=ollama_reasoning,
            base_url=ollama_sum_url,
        )
        summarization_model = (summarization_ollama_provider or NullChat()).with_config(
            config={
                "configurable": {
                    "model": ollama_summarization_model,
                    "temperature": sum_temp,
                    "top_p": sum_top_p,
                    "num_predict": SUMMARIZATION_MODEL_PREDICT,
                    "num_ctx": options.get(
                        CONF_OLLAMA_SUMMARIZATION_CONTEXT_SIZE,
                        RECOMMENDED_OLLAMA_CONTEXT_SIZE,
                    ),
                    "repeat_penalty": SUMMARIZATION_MODEL_REPEAT_PENALTY,
                    "mirostat": SUMMARIZATION_MIRO_STAT,
                    "keep_alive": options.get(
                        CONF_OLLAMA_SUMMARIZATION_KEEPALIVE,
                        RECOMMENDED_OLLAMA_SUMMARIZATION_KEEPALIVE,
                    ),
                    **rf_summarization,
                }
            }
        )

    # SENTINEL (#866): only when a "Sentinel Model" feature is set up (the
    # resolver then writes the provider key); otherwise Sentinel's triage,
    # discovery and explanations run on the chat model, as before.
    sentinel_provider = options.get(CONF_SENTINEL_MODEL_PROVIDER)
    sentinel_model: Any = None
    sentinel_temp = options.get(
        CONF_SENTINEL_MODEL_TEMPERATURE, RECOMMENDED_SENTINEL_MODEL_TEMPERATURE
    )
    sentinel_top_p_setting = options.get(CONF_SENTINEL_MODEL_TOP_P)
    sentinel_top_p = options.get(CONF_SENTINEL_MODEL_TOP_P, SENTINEL_MODEL_TOP_P)
    if sentinel_provider == "openai":
        openai_sentinel_model = options.get(
            CONF_OPENAI_SENTINEL_MODEL, RECOMMENDED_OPENAI_SENTINEL_MODEL
        )
        sentinel_model = (
            _head_model("sentinel", openai_provider) or NullChat()
        ).with_config(
            config={
                "configurable": {
                    "model_name": openai_sentinel_model,
                    "temperature": sentinel_temp,
                    "top_p": sentinel_top_p,
                    **openai_api_configurable(openai_sentinel_model),
                }
            }
        )
    elif sentinel_provider == "openai_compatible":
        sentinel_model = (
            _head_model("sentinel", openai_compatible_provider) or NullChat()
        ).with_config(
            config={
                "configurable": {
                    "model_name": options.get(
                        CONF_OPENAI_COMPATIBLE_SENTINEL_MODEL,
                        RECOMMENDED_OPENAI_COMPATIBLE_SENTINEL_MODEL,
                    ),
                    "temperature": sentinel_temp,
                    **_top_p_if_set(sentinel_top_p_setting),
                }
            }
        )
    elif sentinel_provider == "gemini":
        gemini_sentinel_model = options.get(
            CONF_GEMINI_SENTINEL_MODEL, RECOMMENDED_GEMINI_SENTINEL_MODEL
        )
        sentinel_model = (
            _head_model("sentinel", gemini_provider) or NullChat()
        ).with_config(
            config={
                "configurable": {
                    "model": gemini_served_model(gemini_sentinel_model),
                    **gemini_sampling_configurable(
                        model=gemini_sentinel_model,
                        temperature=sentinel_temp,
                        top_p=sentinel_top_p,
                        recommended_temperature=RECOMMENDED_SENTINEL_MODEL_TEMPERATURE,
                    ),
                }
            }
        )
    elif sentinel_provider == "anthropic":
        sentinel_model = (
            _head_model("sentinel", anthropic_provider) or NullChat()
        ).with_config(
            config={
                "configurable": {
                    "model": options.get(
                        CONF_ANTHROPIC_SENTINEL_MODEL,
                        RECOMMENDED_ANTHROPIC_SENTINEL_MODEL,
                    ),
                    "temperature": sentinel_temp,
                }
            }
        )
    elif sentinel_provider == "ollama":
        ollama_sentinel_model = options.get(
            CONF_OLLAMA_SENTINEL_MODEL, RECOMMENDED_OLLAMA_SENTINEL_MODEL
        )
        sentinel_model = (sentinel_ollama_provider or NullChat()).with_config(
            config={
                "configurable": {
                    "model": ollama_sentinel_model,
                    "temperature": sentinel_temp,
                    "top_p": sentinel_top_p,
                    "num_predict": SENTINEL_MODEL_PREDICT,
                    "num_ctx": options.get(
                        CONF_OLLAMA_SENTINEL_CONTEXT_SIZE,
                        RECOMMENDED_OLLAMA_CONTEXT_SIZE,
                    ),
                    "repeat_penalty": SENTINEL_MODEL_REPEAT_PENALTY,
                    "mirostat": SENTINEL_MIRO_STAT,
                    "keep_alive": options.get(
                        CONF_OLLAMA_SENTINEL_KEEPALIVE,
                        RECOMMENDED_OLLAMA_SENTINEL_KEEPALIVE,
                    ),
                    **reasoning_field(
                        model=ollama_sentinel_model,
                        enabled=ollama_reasoning,
                        base_url=ollama_sentinel_url,
                    ),
                }
            }
        )

    def _fallback_model_name(provider: ModelProviderConfig, category: str) -> Any:
        """Return the model name to use for a fallback provider/category."""
        settings = provider.data.get("settings", {})
        spec = MODEL_CATEGORY_SPECS.get(category, {})
        return settings.get(f"{category}_model") or spec.get(
            "recommended_models", {}
        ).get(provider.provider_type)

    def _category_top_p(category: str) -> float | None:
        """Return the top-p value for chat-like categories."""
        if category == "chat":
            return chat_top_p
        if category == "vlm":
            return vlm_top_p
        if category == "summarization":
            return sum_top_p
        if category == "sentinel":
            return sentinel_top_p
        return None

    def _category_top_p_setting(category: str) -> float | None:
        """Return the top-p the user set for a category; None when left empty."""
        return {
            "chat": chat_top_p_setting,
            "vlm": vlm_top_p_setting,
            "summarization": sum_top_p_setting,
            "sentinel": sentinel_top_p_setting,
        }.get(category)

    def _configured_cloud_model(
        model: Any,
        provider: ModelProviderConfig,
        category: str,
        model_name: Any,
        temperature: Any,
    ) -> Any:
        """Configure a cloud fallback model for its provider/category."""
        model_key = (
            "model_name"
            if provider.provider_type in ("openai", "openai_compatible")
            else "model"
        )
        # Google answers a deprecated Gemini ID with its replacement; send that
        # name so the client applies the served model's handling (#1109).
        sent_name = (
            gemini_served_model(model_name)
            if provider.provider_type == "gemini" and model_name
            else model_name
        )
        config = {model_key: sent_name, "temperature": temperature}
        # An OpenAI-compatible server applies the model's own top_p default.
        top_p = _category_top_p(category)
        if provider.provider_type == "openai_compatible":
            config.update(_top_p_if_set(_category_top_p_setting(category)))
        elif top_p is not None:
            config["top_p"] = top_p
        if provider.provider_type == "openai":
            config.update(openai_api_configurable(model_name))
        if provider.provider_type == "gemini":
            spec = MODEL_CATEGORY_SPECS.get(category, {})
            config.update(
                gemini_sampling_configurable(
                    model=model_name,
                    temperature=temperature,
                    top_p=top_p,
                    recommended_temperature=spec.get("recommended_temperature"),
                )
            )
        if category == "chat":
            config.update(
                _chat_thinking_for_model(
                    provider.provider_type, model_name, default_to_flat=False
                )
            )
        return model.with_config(config={"configurable": config})

    def _configured_ollama_model(
        model: Any,
        provider: ModelProviderConfig,
        category: str,
        model_name: Any,
        temperature: Any,
    ) -> Any:
        """Configure an Ollama fallback model for its category."""
        settings = provider.data.get("settings", {})
        reasoning_enabled = settings.get("reasoning", ollama_reasoning)
        if category == "chat":
            remembered = chat_reasoning_by_model.get(str(model_name))
            if isinstance(remembered, Mapping) and "reasoning" in remembered:
                reasoning_enabled = remembered["reasoning"]
        rf_fallback = reasoning_field(
            model=str(model_name),
            enabled=reasoning_enabled,
            base_url=_ollama_provider_url(provider),
        )
        config = {
            "model": model_name,
            "temperature": temperature,
            **rf_fallback,
        }
        if category == "chat":
            config.update(
                {
                    "top_p": chat_top_p,
                    "num_predict": CHAT_MODEL_MAX_TOKENS,
                    "num_ctx": settings.get(
                        "chat_context", RECOMMENDED_OLLAMA_CONTEXT_SIZE
                    ),
                    "repeat_penalty": CHAT_MODEL_REPEAT_PENALTY,
                    "keep_alive": settings.get(
                        "chat_keepalive", RECOMMENDED_OLLAMA_CHAT_KEEPALIVE
                    ),
                }
            )
        elif category == "vlm":
            config.update(
                {
                    "top_p": vlm_top_p,
                    "num_predict": VLM_NUM_PREDICT,
                    "num_ctx": settings.get(
                        "vlm_context", RECOMMENDED_OLLAMA_CONTEXT_SIZE
                    ),
                    "repeat_penalty": VLM_REPEAT_PENALTY,
                    "mirostat": VLM_MIRO_STAT,
                    "keep_alive": settings.get(
                        "vlm_keepalive", RECOMMENDED_OLLAMA_VLM_KEEPALIVE
                    ),
                }
            )
        elif category == "summarization":
            config.update(
                {
                    "top_p": sum_top_p,
                    "num_predict": SUMMARIZATION_MODEL_PREDICT,
                    "num_ctx": settings.get(
                        "summarization_context", RECOMMENDED_OLLAMA_CONTEXT_SIZE
                    ),
                    "repeat_penalty": SUMMARIZATION_MODEL_REPEAT_PENALTY,
                    "mirostat": SUMMARIZATION_MIRO_STAT,
                    "keep_alive": settings.get(
                        "summarization_keepalive",
                        RECOMMENDED_OLLAMA_SUMMARIZATION_KEEPALIVE,
                    ),
                }
            )
        elif category == "sentinel":
            config.update(
                {
                    "top_p": sentinel_top_p,
                    "num_predict": SENTINEL_MODEL_PREDICT,
                    "num_ctx": settings.get(
                        "sentinel_context", RECOMMENDED_OLLAMA_CONTEXT_SIZE
                    ),
                    "repeat_penalty": SENTINEL_MODEL_REPEAT_PENALTY,
                    "mirostat": SENTINEL_MIRO_STAT,
                    "keep_alive": settings.get(
                        "sentinel_keepalive", RECOMMENDED_OLLAMA_SENTINEL_KEEPALIVE
                    ),
                }
            )
        return model.with_config(config={"configurable": config})

    def _with_primary_settings(
        provider: ModelProviderConfig,
        category: str,
        primary: ModelProviderConfig,
        primary_model: Any,
    ) -> ModelProviderConfig:
        """
        Return the provider, filling unset settings from the primary's model.

        A model provider added in the UI stores only how to reach it, so as a
        fallback it ran the provider type's recommended model at the
        recommended context size: a second Ollama server was asked for a model
        it may not have, with a context that may not fit (#1022). A fallback of
        the primary's type runs the primary's model instead, and for Ollama its
        context size and keep-alive. Settings the provider stores itself (a
        legacy provider's) still come first. The primary's model is read from
        its bound config, which a placeholder for a primary down at setup
        keeps too (`NullChat.with_config`).
        """
        # An OpenAI-compatible server's models are its own: another server
        # need not serve the primary's (#1022 review).
        if (
            provider.provider_type != primary.provider_type
            or provider.provider_type == "openai_compatible"
        ):
            return provider
        config = getattr(primary_model, "config", None)
        configurable = (
            config.get("configurable") if isinstance(config, Mapping) else None
        )
        if not isinstance(configurable, Mapping):
            return provider
        inherited: dict[str, Any] = {}
        model_name = configurable.get("model_name") or configurable.get("model")
        # A fine-tuned OpenAI or tuned Gemini model belongs to one account, so
        # another account keeps its recommended model (#1022 review).
        if model_name and not str(model_name).startswith(_ACCOUNT_MODEL_PREFIXES):
            inherited[f"{category}_model"] = model_name
        if provider.provider_type == "ollama":
            for key, setting in (("num_ctx", "context"), ("keep_alive", "keepalive")):
                if configurable.get(key) is not None:
                    inherited[f"{category}_{setting}"] = configurable[key]
        if not inherited:
            return provider
        settings = provider.data.get("settings", {})
        # Only an inherited key replaces an empty stored value; the provider's
        # other settings stay exactly as stored.
        merged = {
            **settings,
            **{k: v for k, v in inherited.items() if settings.get(k) in (None, "")},
        }
        return replace(provider, data={**provider.data, "settings": merged})

    def _configured_model_for_provider(
        provider: ModelProviderConfig,
        category: str,
        primary: tuple[ModelProviderConfig, Any] | None = None,
    ) -> Any:
        """Return a category-configured model instance for a fallback provider."""
        model = _model_instance_for_provider(provider)
        if model is None:
            return None
        if primary is not None:
            provider = _with_primary_settings(provider, category, *primary)

        model_name = _fallback_model_name(provider, category)
        spec = MODEL_CATEGORY_SPECS.get(category, {})
        temp_key = spec.get("temperature_key")
        temperature = options.get(temp_key) if temp_key else None
        if temperature is None:
            temperature = spec.get("recommended_temperature")

        if provider.provider_type in (
            "openai",
            "openai_compatible",
            "gemini",
        ):
            return _configured_cloud_model(
                model, provider, category, model_name, temperature
            )
        if provider.provider_type == "anthropic":
            anthropic_config = {"model": model_name, "temperature": temperature}
            if category == "chat":
                anthropic_config.update(
                    _chat_thinking_for_model(
                        "anthropic", model_name, default_to_flat=False
                    )
                )
            return model.with_config(config={"configurable": anthropic_config})
        if provider.provider_type == "ollama":
            return _configured_ollama_model(
                model, provider, category, model_name, temperature
            )
        return model

    def _is_unavailable_model(model: Any) -> bool:
        """Return True for placeholder models that should not block fallback."""
        return isinstance(model, NullChat)

    def _append_available_model(
        chain: list[tuple[Any, str, str]],
        model: Any,
        deployment: str,
        provider_id: str,
        category: str,
    ) -> None:
        """Append a model to a fallback chain if it is usable."""
        if _is_unavailable_model(model):
            LOGGER.debug(
                "Skipping unavailable %s model for fallback provider %s.",
                category,
                provider_id,
            )
            return
        chain.append((model, deployment, provider_id))

    def _breaker_for(
        chain: list[Any], breaker: CircuitBreaker
    ) -> CircuitBreaker | None:
        """
        Return the breaker for a chain, or None for a lone provider.

        A breaker only helps by skipping to another provider; on a lone one
        it would refuse calls for its whole cooldown after the server is back.
        """
        return breaker if len(chain) > 1 else None

    def _finalize_model_chain(
        category: str,
        chain: list[tuple[Any, str, str]],
        configured_providers: list[ModelProviderConfig],
        unavailable_model: Any,
        wrapper_factory: Any,
    ) -> Any:
        """Finalize fallback chain and update effective deployment metadata."""
        primary_provider = configured_providers[0]
        if not chain:
            configured = [
                f"{provider.entry_id}:{provider.deployment}"
                for provider in configured_providers
            ]
            if len(configured_providers) <= 1:
                LOGGER.debug(
                    "No configured fallback for %s; primary provider %s is "
                    "unavailable and will remain the placeholder model until "
                    "the integration is reloaded.",
                    category,
                    primary_provider.entry_id,
                )
            else:
                LOGGER.warning(
                    "No available %s model providers in resolved fallback chain %s; "
                    "keeping unavailable primary provider %s. Check fallback "
                    "provider health and %s capability.",
                    category,
                    configured,
                    primary_provider.entry_id,
                    category,
                )
            return unavailable_model

        _active_model, active_deployment, active_provider_id = chain[0]
        model_deployments[category] = active_deployment
        chain_servers[category] = frozenset(
            _provider_server(provider_id)
            for _model, deployment, provider_id in chain
            if is_edge_deployment(deployment)
        )
        if active_provider_id != primary_provider.entry_id:
            LOGGER.warning(
                "Fallback selected at setup for %s: primary provider %s was "
                "unavailable; using provider %s (deployment=%s). The primary is "
                "re-checked in the background, and Home Generative Agent "
                "reloads to switch back once it answers.",
                category,
                primary_provider.entry_id,
                active_provider_id,
                active_deployment,
            )
            setup_model_fallbacks.append(
                (
                    category,
                    primary_provider.entry_id,
                    active_provider_id,
                    active_deployment,
                )
            )

        # A single provider is wrapped too, so a stall is detected, shown and
        # failed fast even with no fallback to go to (#828).
        return wrapper_factory(chain)

    return RoleModels(
        append_available_model=_append_available_model,
        breaker_for=_breaker_for,
        configured_model_for_provider=_configured_model_for_provider,
        finalize_model_chain=_finalize_model_chain,
        chat_model=chat_model,
        chat_provider=chat_provider,
        ollama_chat_model_options=ollama_chat_model_options,
        sentinel_model=sentinel_model,
        sentinel_provider=sentinel_provider,
        sum_provider=sum_provider,
        summarization_model=summarization_model,
        vision_model=vision_model,
        vlm_provider=vlm_provider,
    )
