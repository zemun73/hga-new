"""What more than one group of services uses."""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.exceptions import HomeAssistantError

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, ServiceCall

    from .environment.policy import AirPolicy
    from .memory import (
        MemoryStore,
    )


DOMAIN = "home_generative_agent"


GRACE_MODES = ("off", "shadow", "enforce")


def remember_rules(memory: MemoryStore, policy: AirPolicy, *, source: str) -> None:
    """Keep the house rules as semantic memory (one replaceable entry each)."""
    values = policy.to_dict()
    for group, keys in _RULE_GROUPS.items():
        data = {k: values[k] for k in keys}
        memory.remember(
            "semantic",
            f"Pravila kuće ({group}): "
            + ", ".join(f"{k}={v}" for k, v in data.items()),
            source=source,
            tags=["rules", group],
            data=data,
            confidence=1.0,
            key=f"rules-{group}",
            skip_same=True,
        )


async def _require_admin(hass: HomeAssistant, call: ServiceCall, what: str) -> str:
    user_id = call.context.user_id
    if not user_id:
        msg = f"{what} requires an authenticated admin user."
        raise HomeAssistantError(msg)
    user = await hass.auth.async_get_user(user_id)
    if user is None or not user.is_admin:
        msg = f"{what} is restricted to admin users."
        raise HomeAssistantError(msg)
    return user.name or user.id


_RULE_GROUPS = {
    "purifier": ("bands", "off_below", "probe_interval_s", "hysteresis"),
    "humidifier": ("humidity_off_at", "humidity_levels"),
    "climate": (
        "heat_thresholds",
        "heat_threshold_coldest",
        "heat_off_at",
        "heat_setpoint",
        "away_temperature",
    ),
    "alert": ("pm_alert_above", "pm_alert_rearm_below"),
}
