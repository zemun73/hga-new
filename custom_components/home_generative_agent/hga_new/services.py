"""
Every Home Assistant service of HGA NEW, registered in groups.

The handlers live in ``services_control``, ``services_memory``,
``services_media`` and ``services_system``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from homeassistant.core import SupportsResponse
from homeassistant.exceptions import HomeAssistantError

if TYPE_CHECKING:
    from collections.abc import Callable

    import voluptuous as vol
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant, ServiceCall

    from .runtime import HgaNewRuntime
from . import services_control, services_media, services_memory, services_system
from .services_common import DOMAIN, GRACE_MODES, remember_rules

__all__ = ["GRACE_MODES", "_register_services", "remember_rules"]


def _register_services(
    hass: HomeAssistant, entry: ConfigEntry, holder: dict[str, HgaNewRuntime | None]
) -> None:
    def runtime() -> HgaNewRuntime:
        rt = holder["rt"]
        if rt is None:
            msg = (
                "HGA NEW is not set up: add the 'HGA NEW (ICEMAN)' entry under "
                "Home Generative Agent in Settings > Devices & services."
            )
            raise HomeAssistantError(msg)
        return rt

    def reg(
        name: str,
        handler: Callable[[ServiceCall], Any],
        schema: vol.Schema,
        response: SupportsResponse = SupportsResponse.NONE,
    ) -> None:
        hass.services.async_register(
            DOMAIN, name, handler, schema=schema, supports_response=response
        )
        entry.async_on_unload(lambda: hass.services.async_remove(DOMAIN, name))

    for group in (services_control, services_memory, services_media, services_system):
        group.register(hass, runtime, reg)
