"""
Home Assistant adapter: the one place the brain reads the house from.

Read only. Agents ask it for states, areas and services instead of reaching
into ``hass`` themselves, so what the brain "knows" about the house is one
sanitized view (no tokens, no huge attributes). Anything that changes the
house goes through the Tool Gateway, never through this adapter.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, State

_KEEP = (
    "friendly_name",
    "unit_of_measurement",
    "device_class",
    "temperature",
    "current_temperature",
    "humidity",
    "percentage",
    "preset_mode",
    "volume_level",
    "media_title",
    "hvac_mode",
    "hvac_action",
    "brightness",
)
_UNKNOWN = {"unknown", "unavailable"}


def _view(state: State) -> dict[str, Any]:
    attrs = {k: state.attributes[k] for k in _KEEP if k in state.attributes}
    return {"entity_id": state.entity_id, "state": state.state, **attrs}


class HomeAssistantAdapter:
    """Sanitized read access to the house."""

    def __init__(self, hass: HomeAssistant) -> None:
        """Bind to Home Assistant."""
        self._hass = hass

    def state(self, entity_id: str) -> dict[str, Any] | None:
        """Return one entity's view, or None when it does not exist."""
        st = self._hass.states.get(entity_id)
        return _view(st) if st else None

    def number(self, entity_id: str | None) -> float | None:
        """Return a numeric state, or None when missing or not a number."""
        st = self._hass.states.get(entity_id) if entity_id else None
        if st is None or st.state in _UNKNOWN:
            return None
        try:
            return float(st.state)
        except ValueError:
            return None

    def entities(
        self, domain: str, *, available_only: bool = False
    ) -> list[dict[str, Any]]:
        """Return the views of every entity of a domain."""
        out = [_view(s) for s in self._hass.states.async_all(domain)]
        if available_only:
            out = [e for e in out if e["state"] not in _UNKNOWN]
        return sorted(out, key=lambda e: e["entity_id"])

    def areas(self) -> list[dict[str, Any]]:
        """Return areas with the entity ids placed in them."""
        from homeassistant.helpers import (  # noqa: PLC0415
            area_registry as ar,
        )
        from homeassistant.helpers import (  # noqa: PLC0415
            device_registry as dr,
        )
        from homeassistant.helpers import (  # noqa: PLC0415
            entity_registry as er,
        )

        ents = er.async_get(self._hass)
        devs = dr.async_get(self._hass)
        out = []
        for area in ar.async_get(self._hass).async_list_areas():
            ids = {e.entity_id for e in er.async_entries_for_area(ents, area.id)}
            # An entity with no room of its own is in the room of its device.
            for device in dr.async_entries_for_area(devs, area.id):
                for entry in er.async_entries_for_device(ents, device.id):
                    if entry.area_id in (None, area.id):
                        ids.add(entry.entity_id)
            out.append({"area_id": area.id, "name": area.name, "entities": sorted(ids)})
        return sorted(out, key=lambda a: a["name"])

    def has_service(self, domain: str, service: str) -> bool:
        """Return whether a service exists right now."""
        return self._hass.services.has_service(domain, service)

    def snapshot(self, entity_ids: list[str]) -> dict[str, Any]:
        """Return views of the listed entities; missing ones are named, not invented."""
        found = {}
        missing = []
        for eid in entity_ids:
            view = self.state(eid)
            if view is None:
                missing.append(eid)
            else:
                found[eid] = view
        return {"entities": found, "missing": missing}
