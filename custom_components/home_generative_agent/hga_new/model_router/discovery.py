"""Check the free-tier reserves against what each provider actually lists."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from .defaults import opencode_free_specs, openrouter_free_specs

if TYPE_CHECKING:
    from .router import ModelRouter

LOGGER = logging.getLogger(__name__)


async def discover_reserve_models(
    router: ModelRouter, adapters: dict[str, Any]
) -> None:
    """
    Check each reserve's models against the provider's own list.

    Model ids of free tiers change, so a configured id the provider no longer
    lists is switched off, and OpenRouter's free models are added. A provider
    that cannot be reached is left as configured: its calls fail over anyway.
    """
    for provider, adapter in adapters.items():
        if provider == "opencode":
            try:
                router.add_specs(opencode_free_specs(await adapter.list_models()))
            except Exception as err:  # noqa: BLE001 - discovery never breaks setup
                LOGGER.warning("HGA NEW: cannot list OpenCode models: %s", err)
            continue
        if provider == "freellmapi":
            continue  # FreeLLMAPI names routes ("auto"), not models it lists
        try:
            models = await adapter.list_models()
        except Exception as err:  # noqa: BLE001 - discovery must never break setup
            LOGGER.warning("HGA NEW: cannot list %s models: %s", provider, err)
            continue
        if provider == "openrouter":
            router.add_specs(openrouter_free_specs(models))
            continue
        disabled = router.apply_model_list(provider, models)
        if disabled:
            LOGGER.warning(
                "HGA NEW: %s no longer lists %s; switched off", provider, disabled
            )
