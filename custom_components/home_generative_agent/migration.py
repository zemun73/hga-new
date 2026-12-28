"""Config entry migrations."""

from __future__ import annotations

import logging
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from homeassistant.config_entries import (
    ConfigEntry,
    ConfigSubentry,
)
from homeassistant.const import (
    CONF_API_KEY,
    CONF_HOST,
    CONF_LLM_HASS_API,
    CONF_PASSWORD,
    CONF_PORT,
    CONF_USERNAME,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers import llm

from .agent.helpers import normalize_llm_api_value
from .const import (
    CONF_CHAT_MODEL_PROVIDER,
    CONF_CHAT_MODEL_TEMPERATURE,
    CONF_DB_NAME,
    CONF_DB_PARAMS,
    CONF_DB_URI,
    CONF_EMBEDDING_MODEL_PROVIDER,
    CONF_EXPLAIN_ENABLED,
    CONF_FEATURE_MODEL,
    CONF_FEATURE_MODEL_CONTEXT_SIZE,
    CONF_FEATURE_MODEL_KEEPALIVE,
    CONF_FEATURE_MODEL_NAME,
    CONF_FEATURE_MODEL_REASONING,
    CONF_FEATURE_MODEL_TEMPERATURE,
    CONF_GEMINI_API_KEY,
    CONF_GEMINI_CHAT_MODEL,
    CONF_GEMINI_EMBEDDING_MODEL,
    CONF_GEMINI_SUMMARIZATION_MODEL,
    CONF_GEMINI_VLM,
    CONF_OLLAMA_CHAT_CONTEXT_SIZE,
    CONF_OLLAMA_CHAT_KEEPALIVE,
    CONF_OLLAMA_CHAT_MODEL,
    CONF_OLLAMA_CHAT_URL,
    CONF_OLLAMA_EMBEDDING_MODEL,
    CONF_OLLAMA_REASONING,
    CONF_OLLAMA_SUMMARIZATION_CONTEXT_SIZE,
    CONF_OLLAMA_SUMMARIZATION_KEEPALIVE,
    CONF_OLLAMA_SUMMARIZATION_MODEL,
    CONF_OLLAMA_SUMMARIZATION_URL,
    CONF_OLLAMA_URL,
    CONF_OLLAMA_VLM,
    CONF_OLLAMA_VLM_CONTEXT_SIZE,
    CONF_OLLAMA_VLM_KEEPALIVE,
    CONF_OLLAMA_VLM_URL,
    CONF_OPENAI_CHAT_MODEL,
    CONF_OPENAI_EMBEDDING_MODEL,
    CONF_OPENAI_SUMMARIZATION_MODEL,
    CONF_OPENAI_VLM,
    CONF_SENTINEL_COOLDOWN_MINUTES,
    CONF_SENTINEL_DISCOVERY_ENABLED,
    CONF_SENTINEL_DISCOVERY_INTERVAL_SECONDS,
    CONF_SENTINEL_DISCOVERY_MAX_RECORDS,
    CONF_SENTINEL_ENABLED,
    CONF_SENTINEL_ENTITY_COOLDOWN_MINUTES,
    CONF_SENTINEL_INTERVAL_SECONDS,
    CONF_SENTINEL_PENDING_PROMPT_TTL_MINUTES,
    CONF_SUMMARIZATION_MODEL_PROVIDER,
    CONF_SUMMARIZATION_MODEL_TEMPERATURE,
    CONF_VLM_PROVIDER,
    CONF_VLM_TEMPERATURE,
    CONFIG_ENTRY_MINOR_VERSION,
    CONFIG_ENTRY_VERSION,
    DEFAULT_FEATURE_TYPES,
    FEATURE_CATEGORY_MAP,
    FEATURE_NAMES,
    MODEL_CATEGORY_SPECS,
    RECOMMENDED_DB_HOST,
    RECOMMENDED_DB_NAME,
    RECOMMENDED_DB_PARAMS,
    RECOMMENDED_DB_PASSWORD,
    RECOMMENDED_DB_PORT,
    RECOMMENDED_DB_USERNAME,
    RECOMMENDED_EXPLAIN_ENABLED,
    RECOMMENDED_SENTINEL_COOLDOWN_MINUTES,
    RECOMMENDED_SENTINEL_DISCOVERY_ENABLED,
    RECOMMENDED_SENTINEL_DISCOVERY_INTERVAL_SECONDS,
    RECOMMENDED_SENTINEL_DISCOVERY_MAX_RECORDS,
    RECOMMENDED_SENTINEL_ENABLED,
    RECOMMENDED_SENTINEL_ENTITY_COOLDOWN_MINUTES,
    RECOMMENDED_SENTINEL_INTERVAL_SECONDS,
    RECOMMENDED_SENTINEL_PENDING_PROMPT_TTL_MINUTES,
    SUBENTRY_TYPE_DATABASE,
    SUBENTRY_TYPE_FEATURE,
    SUBENTRY_TYPE_MODEL_PROVIDER,
    SUBENTRY_TYPE_SENTINEL,
)
from .core.db_utils import parse_postgres_uri
from .core.subentry_resolver import (
    legacy_feature_configs,
    legacy_model_provider_configs,
)

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant


LOGGER = logging.getLogger(__name__)


def _default_feature_payload(feature_type: str) -> dict[str, Any]:
    return {
        "feature_type": feature_type,
        "name": FEATURE_NAMES.get(feature_type, feature_type),
        "model_provider_id": None,
        CONF_FEATURE_MODEL: {},
        "config": {},
    }


def _ensure_default_feature_subentries(hass: HomeAssistant, entry: ConfigEntry) -> None:
    for feature_type in DEFAULT_FEATURE_TYPES:
        exists = any(
            s.subentry_type == SUBENTRY_TYPE_FEATURE
            and s.data.get("feature_type") == feature_type
            for s in entry.subentries.values()
        )
        if exists:
            continue
        payload = _default_feature_payload(feature_type)
        subentry = ConfigSubentry(
            subentry_type=SUBENTRY_TYPE_FEATURE,
            title=FEATURE_NAMES.get(feature_type, feature_type),
            unique_id=f"{entry.entry_id}_{feature_type}",
            data=MappingProxyType(payload),
        )
        hass.config_entries.async_add_subentry(entry, subentry)


async def async_migrate_entry(hass: HomeAssistant, config_entry: ConfigEntry) -> bool:  # noqa: C901, PLR0912, PLR0915
    """
    Migrate config entry to the latest version.

    - v1 -> v2: move CONF_DB_URI into a database subentry.
    - v2 -> v3: create model provider + feature subentries from legacy options.
    - v3 -> v4: move model settings into feature subentries and trim options.
    - v4 -> v5: move sentinel settings into a sentinel subentry.
    - v5 -> v6: store CONF_LLM_HASS_API as a list.
    - v6.1 -> v6.2: make entry.options name the CONF_LLM_HASS_API selection
      that runs: copy one held only in entry.data, restore one an older
      v5 -> v6 step masked with [], and write the Assist default where none
      is named, warning when it replaces a stored empty choice.
    """
    current_version = config_entry.version or 1
    current_minor = config_entry.minor_version or 1
    # A pre-v6 "none" seen by the v5 -> v6 step is a known No control choice;
    # the v6.2 step must not restore a data selection over it.
    explicit_no_control = False
    new_data = dict(config_entry.data)
    new_options = dict(config_entry.options)
    merged_options = {**new_data, **new_options}

    if current_version < 2:  # noqa: PLR2004
        LOGGER.info(
            "Migrating %s config entry %s -> v2",
            config_entry.domain,
            config_entry.entry_id,
        )

        db_uri = new_data.pop(CONF_DB_URI, None) or new_options.pop(CONF_DB_URI, None)

        if db_uri:
            parsed = parse_postgres_uri(db_uri)

            db_subentry_data = {
                CONF_USERNAME: parsed.get("username") or RECOMMENDED_DB_USERNAME,
                CONF_PASSWORD: parsed.get("password") or RECOMMENDED_DB_PASSWORD,
                CONF_HOST: parsed.get("host") or RECOMMENDED_DB_HOST,
                CONF_PORT: parsed.get("port") or RECOMMENDED_DB_PORT,
                CONF_DB_NAME: parsed.get("dbname") or RECOMMENDED_DB_NAME,
                CONF_DB_PARAMS: parsed.get("params") or RECOMMENDED_DB_PARAMS,
            }

            if any(
                s.subentry_type == SUBENTRY_TYPE_DATABASE
                for s in config_entry.subentries.values()
            ):
                LOGGER.debug(
                    "Database subentry already exists for entry %s, skipping creation",
                    config_entry.entry_id,
                )
            else:
                try:
                    subentry = ConfigSubentry(
                        subentry_type=SUBENTRY_TYPE_DATABASE,
                        title="Database",
                        unique_id=f"{config_entry.entry_id}_database",
                        data=MappingProxyType(db_subentry_data),
                    )
                    hass.config_entries.async_add_subentry(config_entry, subentry)
                    LOGGER.info(
                        "Created database subentry for entry %s",
                        config_entry.entry_id,
                    )
                except Exception:
                    LOGGER.exception(
                        "Migration failed for entry %s during database creation",
                        config_entry.entry_id,
                    )
                    return False
        current_version = 2
        merged_options = {**new_data, **new_options}

    if current_version < 3:  # noqa: PLR2004
        LOGGER.info(
            "Migrating %s config entry %s -> v%s",
            config_entry.domain,
            config_entry.entry_id,
            3,
        )

        existing_provider_subentries = [
            s
            for s in config_entry.subentries.values()
            if s.subentry_type == SUBENTRY_TYPE_MODEL_PROVIDER
        ]
        providers = legacy_model_provider_configs(config_entry, merged_options)
        if not existing_provider_subentries:
            for provider in providers.values():
                try:
                    hass.config_entries.async_add_subentry(
                        config_entry,
                        ConfigSubentry(
                            subentry_type=SUBENTRY_TYPE_MODEL_PROVIDER,
                            title=provider.name,
                            unique_id=provider.entry_id,
                            data=MappingProxyType(
                                {
                                    "provider_type": provider.provider_type,
                                    "capabilities": sorted(provider.capabilities),
                                    "settings": provider.data.get("settings", {}),
                                    "name": provider.name,
                                }
                            ),
                        ),
                    )
                except Exception:
                    LOGGER.exception(
                        "Failed to create model provider subentry for %s",
                        provider.name,
                    )

        provider_id_by_type: dict[str, str] = {}
        for subentry in config_entry.subentries.values():
            if subentry.subentry_type != SUBENTRY_TYPE_MODEL_PROVIDER:
                continue
            provider_type = subentry.data.get("provider_type")
            if provider_type and provider_type not in provider_id_by_type:
                provider_id_by_type[provider_type] = subentry.subentry_id

        existing_features = [
            s
            for s in config_entry.subentries.values()
            if s.subentry_type == SUBENTRY_TYPE_FEATURE
        ]
        if not existing_features and provider_id_by_type:
            features = legacy_feature_configs(config_entry, providers, merged_options)
            provider_lookup = {p.entry_id: p for p in providers.values()}
            for feature in features.values():
                provider = provider_lookup.get(feature.model_provider_id or "")
                provider_id = (
                    provider_id_by_type.get(provider.provider_type)
                    if provider
                    else None
                )
                if not provider_id:
                    continue
                try:
                    hass.config_entries.async_add_subentry(
                        config_entry,
                        ConfigSubentry(
                            subentry_type=SUBENTRY_TYPE_FEATURE,
                            title=feature.name,
                            unique_id=f"{config_entry.entry_id}_{feature.feature_type}",
                            data=MappingProxyType(
                                {
                                    "feature_type": feature.feature_type,
                                    "model_provider_id": provider_id,
                                    "name": feature.name,
                                    CONF_FEATURE_MODEL: feature.model,
                                    "config": feature.config,
                                }
                            ),
                        ),
                    )
                except Exception:
                    LOGGER.exception(
                        "Failed to create feature subentry %s", feature.feature_type
                    )
        current_version = 3

    if current_version < CONFIG_ENTRY_VERSION:
        LOGGER.info(
            "Migrating %s config entry %s -> v%s",
            config_entry.domain,
            config_entry.entry_id,
            CONFIG_ENTRY_VERSION,
        )

    if current_version < 6:  # noqa: PLR2004
        provider_settings: dict[str, dict[str, Any]] = {}
        provider_types: dict[str, str] = {}
        for subentry in config_entry.subentries.values():
            if subentry.subentry_type != SUBENTRY_TYPE_MODEL_PROVIDER:
                continue
            settings = dict(subentry.data.get("settings", {}))
            provider_settings[subentry.subentry_id] = settings
            provider_types[subentry.subentry_id] = subentry.data.get(
                "provider_type", "ollama"
            )

        for subentry in list(config_entry.subentries.values()):
            if subentry.subentry_type != SUBENTRY_TYPE_FEATURE:
                continue
            feature_type = subentry.data.get("feature_type")
            category = (
                FEATURE_CATEGORY_MAP.get(feature_type)
                if isinstance(feature_type, str)
                else None
            )
            model_data = dict(subentry.data.get(CONF_FEATURE_MODEL, {}))
            if not model_data:
                provider_id = subentry.data.get("model_provider_id")
                provider_type = provider_types.get(provider_id or "", "ollama")
                settings = provider_settings.get(provider_id or "", {})
                spec = MODEL_CATEGORY_SPECS.get(category or "", {})
                model_name = spec.get("recommended_models", {}).get(provider_type)
                if category and provider_type in {"ollama", "openai", "gemini"}:
                    model_name = settings.get(f"{category}_model") or model_name

                if model_name:
                    model_data[CONF_FEATURE_MODEL_NAME] = model_name
                temp_key = spec.get("temperature_key")
                if temp_key and merged_options.get(temp_key) is not None:
                    model_data[CONF_FEATURE_MODEL_TEMPERATURE] = merged_options.get(
                        temp_key
                    )
                if provider_type == "ollama" and category:
                    keepalive_key = f"{category}_keepalive"
                    context_key = f"{category}_context"
                    if settings.get(keepalive_key) is not None:
                        model_data[CONF_FEATURE_MODEL_KEEPALIVE] = settings.get(
                            keepalive_key
                        )
                    if settings.get(context_key) is not None:
                        model_data[CONF_FEATURE_MODEL_CONTEXT_SIZE] = settings.get(
                            context_key
                        )
                    if category == "chat" and settings.get("reasoning") is not None:
                        model_data[CONF_FEATURE_MODEL_REASONING] = settings.get(
                            "reasoning"
                        )

            updated = dict(subentry.data)
            updated[CONF_FEATURE_MODEL] = model_data
            updated.setdefault("config", {})
            hass.config_entries.async_update_subentry(  # type: ignore[attr-defined]
                config_entry,
                subentry,
                data=MappingProxyType(updated),
                title=subentry.title,
            )

        for subentry in list(config_entry.subentries.values()):
            if subentry.subentry_type != SUBENTRY_TYPE_MODEL_PROVIDER:
                continue
            settings = dict(subentry.data.get("settings", {}))
            base_url = (
                settings.get("base_url")
                or settings.get("chat_url")
                or settings.get("vlm_url")
            )
            trimmed_settings = {}
            if base_url:
                trimmed_settings["base_url"] = base_url
            if api_key := settings.get("api_key"):
                trimmed_settings["api_key"] = api_key
            updated = dict(subentry.data)
            updated["settings"] = trimmed_settings
            hass.config_entries.async_update_subentry(  # type: ignore[attr-defined]
                config_entry,
                subentry,
                data=MappingProxyType(updated),
                title=subentry.title,
            )

        _ensure_default_feature_subentries(hass, config_entry)

        for key in (
            CONF_API_KEY,
            CONF_GEMINI_API_KEY,
            CONF_OLLAMA_URL,
            CONF_OLLAMA_CHAT_URL,
            CONF_OLLAMA_VLM_URL,
            CONF_OLLAMA_SUMMARIZATION_URL,
            CONF_CHAT_MODEL_PROVIDER,
            CONF_VLM_PROVIDER,
            CONF_SUMMARIZATION_MODEL_PROVIDER,
            CONF_EMBEDDING_MODEL_PROVIDER,
            CONF_CHAT_MODEL_TEMPERATURE,
            CONF_VLM_TEMPERATURE,
            CONF_SUMMARIZATION_MODEL_TEMPERATURE,
            CONF_OLLAMA_CHAT_MODEL,
            CONF_OPENAI_CHAT_MODEL,
            CONF_GEMINI_CHAT_MODEL,
            CONF_OLLAMA_VLM,
            CONF_OPENAI_VLM,
            CONF_GEMINI_VLM,
            CONF_OLLAMA_SUMMARIZATION_MODEL,
            CONF_OPENAI_SUMMARIZATION_MODEL,
            CONF_GEMINI_SUMMARIZATION_MODEL,
            CONF_OLLAMA_EMBEDDING_MODEL,
            CONF_OPENAI_EMBEDDING_MODEL,
            CONF_GEMINI_EMBEDDING_MODEL,
            CONF_OLLAMA_CHAT_KEEPALIVE,
            CONF_OLLAMA_VLM_KEEPALIVE,
            CONF_OLLAMA_SUMMARIZATION_KEEPALIVE,
            CONF_OLLAMA_CHAT_CONTEXT_SIZE,
            CONF_OLLAMA_VLM_CONTEXT_SIZE,
            CONF_OLLAMA_SUMMARIZATION_CONTEXT_SIZE,
            CONF_OLLAMA_REASONING,
        ):
            new_options.pop(key, None)

        sentinel_subentry_exists = any(
            s.subentry_type == SUBENTRY_TYPE_SENTINEL
            for s in config_entry.subentries.values()
        )
        if not sentinel_subentry_exists:
            sentinel_data = {
                CONF_SENTINEL_ENABLED: merged_options.get(
                    CONF_SENTINEL_ENABLED, RECOMMENDED_SENTINEL_ENABLED
                ),
                CONF_SENTINEL_INTERVAL_SECONDS: merged_options.get(
                    CONF_SENTINEL_INTERVAL_SECONDS,
                    RECOMMENDED_SENTINEL_INTERVAL_SECONDS,
                ),
                CONF_SENTINEL_COOLDOWN_MINUTES: merged_options.get(
                    CONF_SENTINEL_COOLDOWN_MINUTES,
                    RECOMMENDED_SENTINEL_COOLDOWN_MINUTES,
                ),
                CONF_SENTINEL_ENTITY_COOLDOWN_MINUTES: merged_options.get(
                    CONF_SENTINEL_ENTITY_COOLDOWN_MINUTES,
                    RECOMMENDED_SENTINEL_ENTITY_COOLDOWN_MINUTES,
                ),
                CONF_SENTINEL_PENDING_PROMPT_TTL_MINUTES: merged_options.get(
                    CONF_SENTINEL_PENDING_PROMPT_TTL_MINUTES,
                    RECOMMENDED_SENTINEL_PENDING_PROMPT_TTL_MINUTES,
                ),
                CONF_SENTINEL_DISCOVERY_ENABLED: merged_options.get(
                    CONF_SENTINEL_DISCOVERY_ENABLED,
                    RECOMMENDED_SENTINEL_DISCOVERY_ENABLED,
                ),
                CONF_SENTINEL_DISCOVERY_INTERVAL_SECONDS: merged_options.get(
                    CONF_SENTINEL_DISCOVERY_INTERVAL_SECONDS,
                    RECOMMENDED_SENTINEL_DISCOVERY_INTERVAL_SECONDS,
                ),
                CONF_SENTINEL_DISCOVERY_MAX_RECORDS: merged_options.get(
                    CONF_SENTINEL_DISCOVERY_MAX_RECORDS,
                    RECOMMENDED_SENTINEL_DISCOVERY_MAX_RECORDS,
                ),
                CONF_EXPLAIN_ENABLED: merged_options.get(
                    CONF_EXPLAIN_ENABLED, RECOMMENDED_EXPLAIN_ENABLED
                ),
            }
            hass.config_entries.async_add_subentry(
                config_entry,
                ConfigSubentry(
                    subentry_type=SUBENTRY_TYPE_SENTINEL,
                    title="Sentinel",
                    unique_id=f"{config_entry.entry_id}_sentinel",
                    data=MappingProxyType(sentinel_data),
                ),
            )

        for key in (
            CONF_SENTINEL_ENABLED,
            CONF_SENTINEL_INTERVAL_SECONDS,
            CONF_SENTINEL_COOLDOWN_MINUTES,
            CONF_SENTINEL_ENTITY_COOLDOWN_MINUTES,
            CONF_SENTINEL_PENDING_PROMPT_TTL_MINUTES,
            CONF_SENTINEL_DISCOVERY_ENABLED,
            CONF_SENTINEL_DISCOVERY_INTERVAL_SECONDS,
            CONF_SENTINEL_DISCOVERY_MAX_RECORDS,
            CONF_EXPLAIN_ENABLED,
        ):
            new_options.pop(key, None)

        current_version = 5

        # v5 -> v6: normalize CONF_LLM_HASS_API from a string to a list.
        # "none" sentinel and absent key both become [] (no APIs); the v6.2
        # step below then replaces that [] with the Assist default (#949).
        # Runtime lays entry.options over entry.data, so read the selection
        # the same way: an options [] written for a key held only in data
        # would mask that selection (issue #998).
        api_val = {**new_data, **new_options}.get(CONF_LLM_HASS_API)
        explicit_no_control = api_val == "none"
        if isinstance(api_val, str):
            new_options[CONF_LLM_HASS_API] = [] if api_val == "none" else [api_val]
        elif api_val is None:
            new_options[CONF_LLM_HASS_API] = []
        current_version = 6
        # An older major's minor number says nothing about v6's steps.
        current_minor = 1

    # v6.1 -> v6.2: an absent CONF_LLM_HASS_API meant "the Assist default",
    # because the options flow deleted the key when the user deselected every
    # API, and a stored [] failed every conversation with "No LLM APIs could
    # be loaded" (issue #949). Where neither options nor data names an API,
    # both become the Assist default that the absent key was already running;
    # a selection held in data is copied into options or restored over a
    # masking [] (issue #998). The form now refuses an empty selection, so
    # the key always names what runs. A minor bump, so an older release still
    # loads the entry.
    if (current_version, current_minor) < (
        CONFIG_ENTRY_VERSION,
        CONFIG_ENTRY_MINOR_VERSION,
    ):
        # Runtime options lay entry.options over entry.data, so a selection
        # still in data is the one that runs.
        # A pre-v6 "none" is the No control choice, not an API id.
        merged = {**new_data, **new_options}
        merged_val = merged.get(CONF_LLM_HASS_API)
        running_apis = (
            [] if merged_val == "none" else normalize_llm_api_value(merged_val)
        )
        data_val = new_data.get(CONF_LLM_HASS_API)
        data_apis = [] if data_val == "none" else normalize_llm_api_value(data_val)
        if not running_apis and data_apis and not explicit_no_control:
            # The pre-v6.2 v5 -> v6 step read options alone and wrote [] there,
            # masking a selection held in data; restore what the user picked
            # rather than Assist and a "turned off" warning (issue #998).
            LOGGER.info(
                "Restored the LLM API selection %s held in the data of %s, "
                "which an earlier upgrade had hidden behind an empty one",
                data_apis,
                config_entry.title,
            )
            new_options[CONF_LLM_HASS_API] = data_apis
        elif not running_apis:
            if CONF_LLM_HASS_API in merged:
                # A stored empty choice, in options or data, including a
                # pre-v6 "No control": the user turned control off, so say
                # it is back on.
                LOGGER.warning(
                    "Home Assistant control (LLM API) was turned off for %s, "
                    "which failed every conversation; it is now set to Assist. "
                    "Choose the LLM APIs the agent may use under Control Home "
                    "Assistant in the options (issue #949)",
                    config_entry.title,
                )
            new_options[CONF_LLM_HASS_API] = [llm.LLM_API_ASSIST]
        elif CONF_LLM_HASS_API not in new_options:
            # The options form reads entry.options alone, so it would show
            # the Assist default and its next save would write that over the
            # selection held in data (issue #998).
            new_options[CONF_LLM_HASS_API] = running_apis

    if (config_entry.version, config_entry.minor_version) < (
        CONFIG_ENTRY_VERSION,
        CONFIG_ENTRY_MINOR_VERSION,
    ):
        try:
            hass.config_entries.async_update_entry(
                config_entry,
                data=new_data,
                options=new_options,
                version=CONFIG_ENTRY_VERSION,
                minor_version=CONFIG_ENTRY_MINOR_VERSION,
            )
        except Exception:
            LOGGER.exception(
                "Failed to update config entry %s during migration",
                config_entry.entry_id,
            )
            return False

    return True
