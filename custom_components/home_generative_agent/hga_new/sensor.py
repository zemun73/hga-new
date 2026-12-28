"""The HGA NEW status sensor (first piece of the Control Center)."""

# pyright: reportIncompatibleVariableOverride=false
from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, Any, ClassVar

from homeassistant.components.sensor import SensorDeviceClass, SensorEntity
from homeassistant.const import EntityCategory

from .nano.lead import UNTIL

if TYPE_CHECKING:
    from .runtime import HgaNewRuntime

_MAX_LISTED_APPROVALS = 10
_MAX_LISTED_WOULD_BLOCK = 10
SCAN_INTERVAL = timedelta(seconds=60)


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


class HgaNewHouseSensor(SensorEntity):
    """What is going on in the house, and what the history says about the air."""

    _attr_has_entity_name = True
    _attr_name = "HGA NEW house"
    _attr_should_poll = False
    _attr_icon = "mdi:home-search"

    def __init__(self, runtime: HgaNewRuntime, entry_id: str) -> None:
        """Bind to the runtime's house model."""
        self._rt = runtime
        self._attr_unique_id = f"{entry_id}_hga_new_house"

    async def async_added_to_hass(self) -> None:
        """Update after every new picture."""
        self._rt.listeners.append(self.async_write_ha_state)
        self.async_on_remove(
            lambda: self._rt.listeners.remove(self.async_write_ha_state)
        )

    @property
    def native_value(self) -> str | None:
        """Return the activity."""
        model = self._rt.house_model
        return model.picture.activity if model else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return the whole picture and the findings."""
        model = self._rt.house_model
        return model.as_dict() if model else {}


class HgaNewHealthSensor(SensorEntity):
    """Health Supervisor verdict: ok / degraded / failing, with components."""

    _attr_has_entity_name = True
    _attr_name = "HGA NEW health"
    _attr_should_poll = True
    _attr_icon = "mdi:heart-pulse"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(self, runtime: HgaNewRuntime, entry_id: str) -> None:
        """Bind to the runtime of one config entry."""
        self._rt = runtime
        self._attr_unique_id = f"{entry_id}_hga_new_health"

    @property
    def native_value(self) -> str | None:
        """Return the worst component level."""
        sup = self._rt.health
        return sup.overall().value if sup else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return per-component levels and the task engine's numbers."""
        sup = self._rt.health
        attrs: dict[str, Any] = {
            "components": (
                {n: c.level.value for n, c in sup.checks.items()} if sup else {}
            ),
        }
        if self._rt.tasks:
            metrics = self._rt.tasks.metrics()
            attrs["queue_depth"] = metrics["queue_depth"]
            attrs["workers"] = metrics["workers"]
            attrs["uptime_s"] = metrics["uptime_s"]
        return attrs


class HgaNewNanoSensor(SensorEntity):
    """What Nano noticed, and where it disagreed with the rules."""

    _attr_has_entity_name = True
    _attr_name = "HGA NEW nano journal"
    _attr_should_poll = True
    _attr_icon = "mdi:eye-outline"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(self, runtime: HgaNewRuntime, entry_id: str) -> None:
        """Bind to the runtime of one config entry."""
        self._rt = runtime
        self._attr_unique_id = f"{entry_id}_hga_new_nano"

    @property
    def native_value(self) -> int | None:
        """Return how many events are in the journal."""
        return len(self._rt.nano.journal) if self._rt.nano else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return the tallies and the newest entries."""
        watch = self._rt.nano
        if watch is None:
            return {}
        lamps = self._rt.nano_lights
        extra = (
            {"lights": {**lamps.counts, "last": lamps.journal[-10:]}} if lamps else {}
        )
        until = self.hass.states.get(UNTIL)
        parts = {"air": self._rt.environment, "lamps": self._rt.lights}
        extra["leads"] = {
            "until": until.state if until else None,
            **{k: list(v.nano_log.entries)[-10:] for k, v in parts.items() if v},
        }
        extra["outcomes"] = {
            k: v.nano_guard.as_dict(v.guard_now()) for k, v in parts.items() if v
        }
        return {**watch.counts, "last": watch.journal[-10:], **extra}


class HgaNewShadowSensor(SensorEntity):
    """How many calls of the old paths the Gateway would have blocked."""

    _attr_has_entity_name = True
    _attr_name = "HGA NEW shadow would-block"
    _attr_should_poll = True
    _attr_icon = "mdi:shield-search"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(self, runtime: HgaNewRuntime, entry_id: str) -> None:
        """Bind to the runtime of one config entry."""
        self._rt = runtime
        self._attr_unique_id = f"{entry_id}_hga_new_shadow"

    @property
    def native_value(self) -> int | None:
        """Return the number of recent would-block cases."""
        sh = self._rt.shadow
        return len(sh.summary()["would_block"]) if sh else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return modes, per-origin counts and the latest cases."""
        sh = self._rt.shadow
        if not sh:
            return {}
        summary = sh.summary()
        return {
            "modes": summary["modes"],
            "counts": summary["counts"],
            "checked": sum(sum(v.values()) for v in summary["counts"].values()),
            "latest": summary["would_block"][-_MAX_LISTED_WOULD_BLOCK:],
        }


class HgaNewLightSensor(SensorEntity):
    """What the brain decided about the room lamps, and why."""

    _attr_has_entity_name = True
    _attr_name = "HGA NEW lights"
    _attr_should_poll = False
    _attr_icon = "mdi:lightbulb-auto"

    def __init__(self, runtime: HgaNewRuntime, entry_id: str) -> None:
        """Bind to the runtime's light engine."""
        self._rt = runtime
        self._attr_unique_id = f"{entry_id}_hga_new_lights"

    async def async_added_to_hass(self) -> None:
        """Update after every evaluation."""
        self._rt.listeners.append(self.async_write_ha_state)
        self.async_on_remove(
            lambda: self._rt.listeners.remove(self.async_write_ha_state)
        )

    @property
    def native_value(self) -> str | None:
        """Return the last action: on, off or none."""
        last = self._rt.lights.last if self._rt.lights else None
        return last.action if last else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return the reasoning, thresholds, lamps and what was learned."""
        last = self._rt.lights.last if self._rt.lights else None
        return last.as_dict() if last else {}


class HgaNewKitchenSensor(SensorEntity):
    """What the brain decided about the kitchen light group, and why."""

    _attr_has_entity_name = True
    _attr_name = "HGA NEW kitchen light"
    _attr_should_poll = False
    _attr_icon = "mdi:ceiling-light-multiple"

    def __init__(self, runtime: HgaNewRuntime, entry_id: str) -> None:
        """Bind to the runtime's kitchen engine."""
        self._rt = runtime
        self._attr_unique_id = f"{entry_id}_hga_new_kitchen"

    async def async_added_to_hass(self) -> None:
        """Update after every evaluation."""
        self._rt.listeners.append(self.async_write_ha_state)
        self.async_on_remove(
            lambda: self._rt.listeners.remove(self.async_write_ha_state)
        )

    @property
    def native_value(self) -> str | None:
        """Return the last action: on, off, dim or none."""
        last = self._rt.kitchen.last if self._rt.kitchen else None
        return last.action if last else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return the reasoning, bulbs, look and what was learned."""
        last = self._rt.kitchen.last if self._rt.kitchen else None
        return last.as_dict() if last else {}
