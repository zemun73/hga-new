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

# Optional free-tier reserves: a provider is routed only when its key is set.
CONF_RESERVE_GEMINI_KEY = "reserve_gemini_key"
CONF_RESERVE_GROQ_KEY = "reserve_groq_key"
CONF_RESERVE_OPENROUTER_KEY = "reserve_openrouter_key"
RESERVE_KEY_FIELDS: dict[str, str] = {
    "gemini": CONF_RESERVE_GEMINI_KEY,
    "groq": CONF_RESERVE_GROQ_KEY,
    "openrouter": CONF_RESERVE_OPENROUTER_KEY,
}
# Typed into a key field when reconfiguring: removes the stored key.
CLEAR_KEY_MARK = "-"


def reserve_keys(data: dict[str, Any]) -> dict[str, str]:
    """Return the free-tier reserve providers that have a key, with the key."""
    out: dict[str, str] = {}
    for provider, conf_key in RESERVE_KEY_FIELDS.items():
        key = str(data.get(conf_key) or "").strip()
        if key and key != CLEAR_KEY_MARK:
            out[provider] = key
    return out


DEFAULT_PRIMARY_MODEL = "iceman-free"
DEFAULT_FALLBACK_MODEL = "big-pickle"
DEFAULT_MAX_ACTIONS_PER_HOUR = 30
MAX_ACTIONS_PER_HOUR_LIMIT = 200

STATE_STORAGE_KEY = "home_generative_agent.hga_new_state"
STATE_STORAGE_VERSION = 1

SERVICE_ICEMAN_RUN = "hga_iceman_run"
SERVICE_APPROVE = "hga_approve"
SERVICE_REJECT = "hga_reject"
SERVICE_KILL_SWITCH = "hga_kill_switch"
SERVICE_SET_MODE = "hga_set_mode"
SERVICE_STATUS = "hga_status"
SERVICE_OPENCODE_MODELS = "hga_opencode_models"
SERVICE_OPENCODE_PROBE = "hga_opencode_probe"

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
SERVICE_REFS = "hga_refs"
SERVICE_REPORT_PREVIEW = "hga_report_preview"
SERVICE_SHADOW = "hga_shadow"
SERVICE_LOGIC = "hga_logic"
SERVICE_MUSIC = "hga_music"
SERVICE_MUSIC_STATUS = "hga_music_status"
SERVICE_MUSIC_SEARCH = "hga_music_search"
