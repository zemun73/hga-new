"""HGA NEW subentry flow: connect ICEMAN to the OpenCode app."""

from __future__ import annotations

from typing import Any

import voluptuous as vol
from homeassistant.config_entries import (
    SOURCE_RECONFIGURE,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.selector import (
    BooleanSelector,
    EntitySelector,
    EntitySelectorConfig,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)

from ..hga_new.config import (  # noqa: TID252
    CLEAR_KEY_MARK,
    CONF_FALLBACK_MODEL,
    CONF_FREELLMAPI_PLAN_MODEL,
    CONF_FREELLMAPI_URL,
    CONF_MAX_ACTIONS_PER_HOUR,
    CONF_MEMORY_ARCHIVE,
    CONF_MEMORY_ARCHIVE_CHAT,
    CONF_MEMORY_MEANING_URL,
    CONF_OPENCODE_PASSWORD,
    CONF_OPENCODE_URL,
    CONF_PRIMARY_MODEL,
    CONF_SKIP_CONNECTION_TEST,
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_FREELLMAPI_MODEL,
    DEFAULT_MAX_ACTIONS_PER_HOUR,
    DEFAULT_PRIMARY_MODEL,
    ENV_FIELDS,
    MAX_ACTIONS_PER_HOUR_LIMIT,
    SECRET_KEY_FIELDS,
    SUBENTRY_TYPE_HGA_NEW,
)
from ..hga_new.iceman import OpenCodeClient  # noqa: TID252
from ..hga_new.model_router import (  # noqa: TID252
    AiohttpTransport,
    AuthError,
    ProviderError,
)

TITLE = "HGA NEW (ICEMAN / OpenCode)"
_ENV_DOMAINS: dict[str, list[str]] = {
    "env_pm25": ["sensor"],
    "env_outdoor_pm25": ["sensor"],
    "env_temperature": ["sensor"],
    "env_humidity": ["sensor"],
    "env_purifier": ["fan"],
    "env_purifier_owner": ["input_boolean"],
    "env_purifier_lease": ["input_boolean"],
    "env_humidifier": ["humidifier"],
    "env_humidifier_owner": ["input_boolean"],
    "env_humidifier_lease": ["input_boolean"],
    "env_climate": ["climate"],
    "env_climate_owner": ["input_boolean"],
    "env_climate_lease": ["input_boolean"],
    "env_outdoor_temperature": ["sensor"],
    "env_humidifier_level": ["select"],
    "env_away": ["input_boolean"],
}
_MIN_PASSWORD = 16  # the OpenCode app requires 16-256 characters


def _schema(defaults: dict[str, Any], *, has_password: bool) -> vol.Schema:
    pw_key = (
        vol.Optional(CONF_OPENCODE_PASSWORD)
        if has_password
        else vol.Required(CONF_OPENCODE_PASSWORD)
    )
    return vol.Schema(
        {
            vol.Required(
                CONF_OPENCODE_URL, default=defaults.get(CONF_OPENCODE_URL, "")
            ): TextSelector(TextSelectorConfig(type=TextSelectorType.URL)),
            pw_key: TextSelector(TextSelectorConfig(type=TextSelectorType.PASSWORD)),
            vol.Required(
                CONF_PRIMARY_MODEL,
                default=defaults.get(CONF_PRIMARY_MODEL, DEFAULT_PRIMARY_MODEL),
            ): TextSelector(),
            vol.Optional(
                CONF_FALLBACK_MODEL,
                default=defaults.get(CONF_FALLBACK_MODEL, DEFAULT_FALLBACK_MODEL),
            ): TextSelector(),
            **{
                vol.Optional(conf_key): TextSelector(
                    TextSelectorConfig(type=TextSelectorType.PASSWORD)
                )
                for conf_key in SECRET_KEY_FIELDS
            },
            vol.Optional(
                CONF_FREELLMAPI_URL,
                description={"suggested_value": defaults.get(CONF_FREELLMAPI_URL)},
            ): TextSelector(TextSelectorConfig(type=TextSelectorType.URL)),
            vol.Optional(
                CONF_FREELLMAPI_PLAN_MODEL,
                default=defaults.get(
                    CONF_FREELLMAPI_PLAN_MODEL, DEFAULT_FREELLMAPI_MODEL
                ),
            ): TextSelector(),
            vol.Required(
                CONF_MAX_ACTIONS_PER_HOUR,
                default=defaults.get(
                    CONF_MAX_ACTIONS_PER_HOUR, DEFAULT_MAX_ACTIONS_PER_HOUR
                ),
            ): NumberSelector(
                NumberSelectorConfig(
                    min=1,
                    max=MAX_ACTIONS_PER_HOUR_LIMIT,
                    step=1,
                    mode=NumberSelectorMode.BOX,
                )
            ),
            **{
                vol.Optional(
                    key, description={"suggested_value": defaults.get(key)}
                ): EntitySelector(EntitySelectorConfig(domain=_ENV_DOMAINS[key]))
                for key in ENV_FIELDS
            },
            vol.Optional(
                CONF_MEMORY_ARCHIVE,
                default=bool(defaults.get(CONF_MEMORY_ARCHIVE, False)),
            ): BooleanSelector(),
            vol.Optional(
                CONF_MEMORY_ARCHIVE_CHAT,
                default=bool(defaults.get(CONF_MEMORY_ARCHIVE_CHAT, False)),
            ): BooleanSelector(),
            vol.Optional(
                CONF_MEMORY_MEANING_URL,
                description={
                    "suggested_value": defaults.get(CONF_MEMORY_MEANING_URL, "")
                },
            ): TextSelector(TextSelectorConfig(type=TextSelectorType.URL)),
            vol.Optional(CONF_SKIP_CONNECTION_TEST, default=False): BooleanSelector(),
        }
    )


def _merge_reserve_keys(
    data: dict[str, Any], user_input: dict[str, Any], stored: dict[str, Any]
) -> None:
    """Typed key replaces, empty keeps the stored one, "-" removes it."""
    for conf_key in SECRET_KEY_FIELDS:
        typed = str(user_input.get(conf_key) or "").strip()
        data.pop(conf_key, None)
        if typed == CLEAR_KEY_MARK:
            continue
        if typed:
            data[conf_key] = typed
        elif stored.get(conf_key):
            data[conf_key] = stored[conf_key]


class HgaNewSubentryFlow(ConfigSubentryFlow):
    """Create or reconfigure the single HGA NEW subentry."""

    def _schedule_reload(self) -> None:
        entry = self._get_entry()
        self.hass.async_create_task(
            self.hass.config_entries.async_reload(entry.entry_id)
        )

    def _existing(self) -> Any:
        entry = self._get_entry()
        for sub in entry.subentries.values():
            if sub.subentry_type == SUBENTRY_TYPE_HGA_NEW:
                return sub
        return None

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add HGA NEW (only one per entry)."""
        if self.source != SOURCE_RECONFIGURE and self._existing() is not None:
            return self.async_abort(reason="already_configured")
        return await self._form(user_input, current=None)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Change the connection or models."""
        return await self._form(user_input, current=self._get_reconfigure_subentry())

    async def _form(
        self, user_input: dict[str, Any] | None, current: Any
    ) -> SubentryFlowResult:
        errors: dict[str, str] = {}
        stored = dict(current.data) if current is not None else {}
        if user_input is not None:
            data = {**stored, **user_input}
            for key in ENV_FIELDS:  # a cleared entity field is absent
                data[key] = user_input.get(key) or None
            data[CONF_MEMORY_MEANING_URL] = str(
                user_input.get(CONF_MEMORY_MEANING_URL) or ""
            ).strip()
            data[CONF_OPENCODE_URL] = str(data[CONF_OPENCODE_URL]).strip().rstrip("/")
            data[CONF_MAX_ACTIONS_PER_HOUR] = int(data[CONF_MAX_ACTIONS_PER_HOUR])
            if not user_input.get(CONF_OPENCODE_PASSWORD):
                data[CONF_OPENCODE_PASSWORD] = stored.get(CONF_OPENCODE_PASSWORD, "")
            _merge_reserve_keys(data, user_input, stored)
            skip = bool(data.pop(CONF_SKIP_CONNECTION_TEST, False))
            if not data[CONF_OPENCODE_URL].startswith(("http://", "https://")):
                errors[CONF_OPENCODE_URL] = "invalid_url"
            elif len(data[CONF_OPENCODE_PASSWORD]) < _MIN_PASSWORD:
                errors[CONF_OPENCODE_PASSWORD] = "password_too_short"
            elif not skip:
                errors.update(await self._test(data))
            if not errors:
                self._schedule_reload()
                if current is None:
                    return self.async_create_entry(title=TITLE, data=data)
                return self.async_update_and_abort(
                    self._get_entry(), current, data=data, title=TITLE
                )
        defaults = {**stored, **(user_input or {})}
        defaults.pop(CONF_OPENCODE_PASSWORD, None)  # never echo the password
        for conf_key in SECRET_KEY_FIELDS:
            defaults.pop(conf_key, None)  # nor any reserve or router key
        return self.async_show_form(
            step_id="reconfigure" if current is not None else "user",
            data_schema=_schema(defaults, has_password=bool(stored)),
            errors=errors,
        )

    async def _test(self, data: dict[str, Any]) -> dict[str, str]:
        client = OpenCodeClient(
            data[CONF_OPENCODE_URL],
            data[CONF_OPENCODE_PASSWORD],
            AiohttpTransport(async_get_clientsession(self.hass)),
        )
        try:
            await client.info()
        except AuthError:
            return {"base": "invalid_auth"}
        except ProviderError:
            return {"base": "cannot_connect"}
        return {}
