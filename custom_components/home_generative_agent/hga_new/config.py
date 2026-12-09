"""Configuration keys and defaults for the HGA NEW subentry."""

from __future__ import annotations

SUBENTRY_TYPE_HGA_NEW = "hga_new"

CONF_OPENCODE_URL = "opencode_url"
CONF_OPENCODE_PASSWORD = "opencode_password"  # noqa: S105 - option key, not a secret
CONF_PRIMARY_MODEL = "primary_model"
CONF_FALLBACK_MODEL = "fallback_model"
CONF_MAX_ACTIONS_PER_HOUR = "max_actions_per_hour"
CONF_SKIP_CONNECTION_TEST = "skip_connection_test"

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
