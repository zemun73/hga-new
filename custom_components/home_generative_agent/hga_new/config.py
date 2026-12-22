"""Configuration keys and defaults for the HGA NEW subentry."""

from __future__ import annotations

from typing import Any

SUBENTRY_TYPE_HGA_NEW = "hga_new"

CONF_OPENCODE_URL = "opencode_url"
CONF_OPENCODE_PASSWORD = "opencode_password"  # noqa: S105 - option key, not a secret
CONF_PRIMARY_MODEL = "primary_model"
CONF_FALLBACK_MODEL = "fallback_model"
CONF_MAX_ACTIONS_PER_HOUR = "max_actions_per_hour"
CONF_SKIP_CONNECTION_TEST = "skip_connection_test"
# Off by default: keep memories that leave the active set in hga_archive/.
CONF_MEMORY_ARCHIVE = "memory_archive"
CONF_MEMORY_ARCHIVE_CHAT = "memory_archive_chat"
# Empty: off. Address of a local Ollama with BGE-M3, for search by meaning.
CONF_MEMORY_MEANING_URL = "memory_meaning_url"

# Optional free-tier reserves: a provider is routed only when its key is set.
CONF_RESERVE_GEMINI_KEY = "reserve_gemini_key"
CONF_RESERVE_GROQ_KEY = "reserve_groq_key"
CONF_RESERVE_OPENROUTER_KEY = "reserve_openrouter_key"
RESERVE_KEY_FIELDS: dict[str, str] = {
    "gemini": CONF_RESERVE_GEMINI_KEY,
    "groq": CONF_RESERVE_GROQ_KEY,
    "openrouter": CONF_RESERVE_OPENROUTER_KEY,
}
# FreeLLMAPI (the user's own OpenAI-compatible router of free providers).
# It is an address plus a key, and two model names: "auto" for quick answers
# and a stronger one (a named chain, e.g. "auto:smart") for planning.
CONF_FREELLMAPI_URL = "freellmapi_url"
CONF_FREELLMAPI_KEY = "freellmapi_key"
CONF_FREELLMAPI_PLAN_MODEL = "freellmapi_plan_model"
FREELLMAPI_PROVIDER = "freellmapi"
DEFAULT_FREELLMAPI_MODEL = "auto"
# Typed into a key field when reconfiguring: removes the stored key.
CLEAR_KEY_MARK = "-"
# Every key field of the subentry: stored as typed, never shown again.
SECRET_KEY_FIELDS: tuple[str, ...] = (*RESERVE_KEY_FIELDS.values(), CONF_FREELLMAPI_KEY)


def reserve_keys(data: dict[str, Any]) -> dict[str, str]:
    """Return the free-tier reserve providers that have a key, with the key."""
    out: dict[str, str] = {}
    for provider, conf_key in RESERVE_KEY_FIELDS.items():
        key = str(data.get(conf_key) or "").strip()
        if key and key != CLEAR_KEY_MARK:
            out[provider] = key
    return out


def freellmapi_settings(data: dict[str, Any]) -> tuple[str, str, str] | None:
    """Return (base URL, key, planning model) when FreeLLMAPI is set up."""
    url = str(data.get(CONF_FREELLMAPI_URL) or "").strip().rstrip("/")
    key = str(data.get(CONF_FREELLMAPI_KEY) or "").strip()
    if not url or not key or key == CLEAR_KEY_MARK:
        return None
    plan = str(data.get(CONF_FREELLMAPI_PLAN_MODEL) or "").strip()
    return url, key, plan or DEFAULT_FREELLMAPI_MODEL


DEFAULT_PRIMARY_MODEL = "iceman-free"
DEFAULT_FALLBACK_MODEL = "big-pickle"
DEFAULT_MAX_ACTIONS_PER_HOUR = 30
MAX_ACTIONS_PER_HOUR_LIMIT = 200

STATE_STORAGE_KEY = "home_generative_agent.hga_new_state"
STATE_STORAGE_VERSION = 1

SERVICE_ICEMAN_RUN = "hga_iceman_run"
SERVICE_SCENE = "hga_scene"
SERVICE_APPROVE = "hga_approve"
SERVICE_REJECT = "hga_reject"
SERVICE_KILL_SWITCH = "hga_kill_switch"
SERVICE_SET_MODE = "hga_set_mode"
SERVICE_STATUS = "hga_status"
SERVICE_OPENCODE_MODELS = "hga_opencode_models"
SERVICE_OPENCODE_PROBE = "hga_opencode_probe"
SERVICE_AI_SELFTEST = "hga_ai_selftest"

# Environmental Intelligence (all optional entity ids)
CONF_ENV_PM25 = "env_pm25"
CONF_ENV_OUTDOOR_PM25 = "env_outdoor_pm25"
CONF_ENV_TEMPERATURE = "env_temperature"
CONF_ENV_HUMIDITY = "env_humidity"
CONF_ENV_PURIFIER = "env_purifier"
CONF_ENV_PURIFIER_OWNER = "env_purifier_owner"
CONF_ENV_PURIFIER_LEASE = "env_purifier_lease"
CONF_ENV_HUMIDIFIER = "env_humidifier"
CONF_ENV_HUMIDIFIER_OWNER = "env_humidifier_owner"
CONF_ENV_HUMIDIFIER_LEASE = "env_humidifier_lease"
CONF_ENV_CLIMATE = "env_climate"
CONF_ENV_CLIMATE_OWNER = "env_climate_owner"
CONF_ENV_CLIMATE_LEASE = "env_climate_lease"
CONF_ENV_OUTDOOR_TEMPERATURE = "env_outdoor_temperature"
CONF_ENV_HUMIDIFIER_LEVEL = "env_humidifier_level"
CONF_ENV_AWAY = "env_away"
ENV_FIELDS = (
    CONF_ENV_PM25,
    CONF_ENV_OUTDOOR_PM25,
    CONF_ENV_TEMPERATURE,
    CONF_ENV_HUMIDITY,
    CONF_ENV_PURIFIER,
    CONF_ENV_PURIFIER_OWNER,
    CONF_ENV_PURIFIER_LEASE,
    CONF_ENV_HUMIDIFIER,
    CONF_ENV_HUMIDIFIER_OWNER,
    CONF_ENV_HUMIDIFIER_LEASE,
    CONF_ENV_CLIMATE,
    CONF_ENV_CLIMATE_OWNER,
    CONF_ENV_CLIMATE_LEASE,
    CONF_ENV_OUTDOOR_TEMPERATURE,
    CONF_ENV_HUMIDIFIER_LEVEL,
    CONF_ENV_AWAY,
)
SERVICE_ENVIRONMENT = "hga_environment"
SERVICE_RULES = "hga_rules"
SERVICE_MEMORY = "hga_memory"
SERVICE_BRAIN = "hga_brain"
SERVICE_MCP = "hga_mcp"
SERVICE_TASKS = "hga_tasks"
SERVICE_HEALTH = "hga_health"
SERVICE_PLAN = "hga_plan"
SERVICE_QUALITY = "hga_quality"
SERVICE_MEMORY_BACKUP = "hga_memory_backup"
SERVICE_NEWS = "hga_news"
SERVICE_NIGHT = "hga_night"
SERVICE_TV_APP = "hga_tv_app"
SERVICE_REFS = "hga_refs"
SERVICE_REPORT_PREVIEW = "hga_report_preview"
SERVICE_SHADOW = "hga_shadow"
SERVICE_LOGIC = "hga_logic"
SERVICE_MUSIC = "hga_music"
SERVICE_MUSIC_STATUS = "hga_music_status"
SERVICE_MUSIC_SEARCH = "hga_music_search"
