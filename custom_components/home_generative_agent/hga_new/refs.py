"""
Broken references: automations and scripts that point at an entity that is gone.

Renaming a device or an entity in Home Assistant leaves every automation that
used the old id quietly broken (the trigger never fires, the action fails).
This looks at what Home Assistant itself says each automation and script
refers to and lists the entities that exist neither in the state machine nor in
the entity registry. It only reads; it never edits anything. An entity that is
merely unavailable or disabled is *not* reported: it still exists.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from homeassistant.components.automation import entities_in_automation
from homeassistant.components.script import entities_in_script
from homeassistant.helpers import entity_registry as er

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

LOGGER = logging.getLogger(__name__)
MAX_LISTED = 50


def _exists(hass: HomeAssistant, registry: er.EntityRegistry, eid: str) -> bool:
    return hass.states.get(eid) is not None or registry.async_get(eid) is not None


def scan(hass: HomeAssistant) -> list[dict[str, Any]]:
    """Return the automations/scripts with references to entities that do not exist."""
    registry = er.async_get(hass)
    found: list[dict[str, Any]] = []
    for domain, refs_of in (
        ("automation", entities_in_automation),
        ("script", entities_in_script),
    ):
        for state in hass.states.async_all(domain):
            try:
                refs = refs_of(hass, state.entity_id)
            except Exception:  # noqa: BLE001  # a broken one must not stop the scan
                LOGGER.debug("Cannot read references of %s", state.entity_id)
                continue
            missing = sorted(
                {
                    r
                    for r in refs
                    if isinstance(r, str)
                    and "." in r
                    and "*" not in r
                    and not _exists(hass, registry, r)
                }
            )
            if missing:
                found.append(
                    {
                        "owner": state.entity_id,
                        "name": state.attributes.get("friendly_name")
                        or state.entity_id,
                        "missing": missing,
                    }
                )
    found.sort(key=lambda x: x["owner"])
    return found[:MAX_LISTED]
