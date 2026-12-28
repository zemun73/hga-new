"""
What the existing automations already do with an entity (read only).

Home Assistant knows which automations mention an entity. The brain does not
take them over and does not copy them: it reads them as context. An enabled
automation that mentions a target means "somebody already runs this", so the
logic engine defers; a recently triggered one means "right now". Their
conditions are shown with whether they hold at this moment, for the simple
state and numeric conditions; anything more complex is reported as unknown
rather than guessed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

from homeassistant.components.automation import automations_with_entity
from homeassistant.components.automation.const import DATA_COMPONENT

if TYPE_CHECKING:
    from collections.abc import Iterable

    from homeassistant.core import HomeAssistant

LOGGER = logging.getLogger(__name__)
RECENT_S = 120.0


@dataclass(slots=True)
class AutomationInfo:
    """One automation that mentions an entity."""

    entity_id: str
    name: str
    enabled: bool
    last_triggered: float | None = None
    running: int = 0
    recent: bool = False
    conditions: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe summary."""
        return {
            "automation": self.entity_id,
            "name": self.name,
            "enabled": self.enabled,
            "recently_triggered": self.recent,
            "running": self.running,
            "conditions": self.conditions,
        }


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _condition_holds(hass: HomeAssistant, cond: dict[str, Any]) -> bool | None:  # noqa: PLR0911
    """Return whether a simple condition holds now, or None when we cannot say."""
    kind = cond.get("condition")
    entities = [str(e) for e in _as_list(cond.get("entity_id"))]
    if not entities:
        return None
    states = [hass.states.get(e) for e in entities]
    if any(s is None for s in states):
        return None
    if kind == "state":
        want = {str(x) for x in _as_list(cond.get("state"))}
        return all(s.state in want for s in states if s is not None)  # type: ignore[union-attr]
    if kind == "numeric_state":
        try:
            values = [float(s.state) for s in states if s is not None]
        except ValueError:
            return None
        above, below = cond.get("above"), cond.get("below")
        if not isinstance(above, (int, float, type(None))) or not isinstance(
            below, (int, float, type(None))
        ):
            return None  # a helper entity instead of a number: not guessed
        return all(
            (above is None or v > above) and (below is None or v < below)
            for v in values
        )
    return None


def _conditions(hass: HomeAssistant, raw: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for cond in _as_list(raw.get("conditions", raw.get("condition"))):
        if not isinstance(cond, dict):
            continue
        out.append(
            {
                "type": cond.get("condition", "?"),
                "entities": [str(e) for e in _as_list(cond.get("entity_id"))],
                "holds": _condition_holds(hass, cond),
            }
        )
    return out


def automations_for(
    hass: HomeAssistant,
    entity_id: str,
    *,
    now: float,
    ignore: Iterable[str] = (),
) -> list[AutomationInfo]:
    """Return the automations that mention ``entity_id`` (except ``ignore``)."""
    skip = set(ignore)
    infos: list[AutomationInfo] = []
    try:
        ids = automations_with_entity(hass, entity_id)
    except Exception:  # an odd automation must never stop a decision
        LOGGER.exception("could not list automations for %s", entity_id)
        return infos
    component = hass.data.get(DATA_COMPONENT)
    for aid in ids:
        if aid in skip:
            continue
        st = hass.states.get(aid)
        entity = component.get_entity(aid) if component is not None else None
        raw = getattr(entity, "raw_config", None) or {}
        last = st.attributes.get("last_triggered") if st else None
        last_ts = last.timestamp() if isinstance(last, datetime) else None
        infos.append(
            AutomationInfo(
                entity_id=aid,
                name=(st.attributes.get("friendly_name") if st else None) or aid,
                enabled=bool(st and st.state == "on"),
                last_triggered=last_ts,
                running=int(st.attributes.get("current", 0) or 0) if st else 0,
                recent=last_ts is not None and 0 <= now - last_ts < RECENT_S,
                conditions=_conditions(hass, raw),
            )
        )
    return infos
