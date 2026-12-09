"""The HGA NEW status sensor (first piece of the Control Center)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from homeassistant.components.sensor import SensorDeviceClass, SensorEntity
from homeassistant.const import EntityCategory

if TYPE_CHECKING:
    from .runtime import HgaNewRuntime

_MAX_LISTED_APPROVALS = 10


class HgaNewStatusSensor(SensorEntity):
    """State: observe / execute / stopped; attributes: models, quota, tasks."""

    _attr_has_entity_name = True
    _attr_name = "HGA NEW status"
    _attr_device_class = SensorDeviceClass.ENUM
    _attr_options: ClassVar[list[str]] = ["observe", "execute", "stopped"]
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_should_poll = False
    _attr_icon = "mdi:brain"

    def __init__(self, runtime: HgaNewRuntime, entry_id: str) -> None:
        """Bind to the runtime of one config entry."""
        self._rt = runtime
        self._attr_unique_id = f"{entry_id}_hga_new_status"

    async def async_added_to_hass(self) -> None:
        """Update on every runtime change."""
        self._rt.listeners.append(self.async_write_ha_state)
        self.async_on_remove(
            lambda: self._rt.listeners.remove(self.async_write_ha_state)
        )

    @property
    def native_value(self) -> str:
        """Return the mode."""
        if self._rt.gateway.killed:
            return "stopped"
        return "execute" if self._rt.gateway.execute_enabled else "observe"

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return monitoring data (no secrets)."""
        status = self._rt.status()
        pending = status["pending_approvals"]
        return {
            "models": status["models"],
            "quota": status["quota"],
            "pending_approvals": len(pending),
            "pending": pending[:_MAX_LISTED_APPROVALS],
            "last_task": status["last_task"],
        }


class HgaNewEnvironmentSensor(SensorEntity):
    """Indoor PM2.5 as HGA NEW sees it, with the decision in attributes."""

    _attr_has_entity_name = True
    _attr_name = "HGA NEW air"
    _attr_should_poll = False
    _attr_icon = "mdi:air-filter"
    _attr_native_unit_of_measurement = "µg/m³"

    def __init__(self, runtime: HgaNewRuntime, entry_id: str) -> None:
        """Bind to the runtime's environment engine."""
        self._rt = runtime
        self._attr_unique_id = f"{entry_id}_hga_new_air"

    async def async_added_to_hass(self) -> None:
        """Update after every evaluation."""
        self._rt.listeners.append(self.async_write_ha_state)
        self.async_on_remove(
            lambda: self._rt.listeners.remove(self.async_write_ha_state)
        )

    @property
    def native_value(self) -> float | None:
        """Return indoor PM2.5."""
        env = self._rt.environment
        return env.last.pm25 if env and env.last else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return the last decision."""
        env = self._rt.environment
        return env.last.as_dict() if env and env.last else {}
