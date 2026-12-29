"""
What was changed after Nano decided: the examples it learns from.

Nano does not learn while it runs. Each time a device it just decided about is
changed by someone else, the line it saw, what it said and what happened are
kept on disk. What the brain changes again by itself is left out. They are still
candidates: an automation can also be the one that changed the device, so they
are read through before a new training.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from homeassistant.const import EVENT_STATE_CHANGED
from homeassistant.core import callback
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

if TYPE_CHECKING:
    from homeassistant.core import CALLBACK_TYPE, Event, HomeAssistant, State

STORAGE_KEY = "home_generative_agent.hga_new_nano_corrections"
SETTLE_S = 60.0  # changes this soon are Nano's own call arriving
WINDOW_S = 1800.0
KEEP = 500
_ATTRS = ("brightness", "percentage", "temperature", "fan_mode", "volume_level")
_GONE = {"unavailable", "unknown"}


def _what(state: State) -> dict[str, Any]:
    """Return the parts of a state that somebody can change."""
    found = {k: state.attributes[k] for k in _ATTRS if k in state.attributes}
    return {"state": state.state, **found}


class NanoCorrections:
    """Watch each device Nano decided about and keep what was changed after."""

    def __init__(self, hass: HomeAssistant) -> None:
        """Start with nothing watched."""
        self._hass = hass
        self._store: Store = Store(hass, 1, STORAGE_KEY)
        self._watched: dict[str, tuple[float, str, str]] = {}
        self.entries: list[dict[str, Any]] = []

    async def async_load(self) -> None:
        """Keep what was collected before a restart."""
        data = await self._store.async_load()
        if isinstance(data, dict):
            self.entries = [*data.get("entries", []), *self.entries][-KEEP:]

    def async_listen(self) -> CALLBACK_TYPE:
        """Hear the changes of the watched devices."""
        return self._hass.bus.async_listen(EVENT_STATE_CHANGED, self._changed)

    def note(self, entity: str, saw: str, said: str) -> None:
        """Watch a device Nano has just decided about."""
        self._watched[entity] = (dt_util.utcnow().timestamp(), saw, said)

    def on_own_call(self, entities: list[str]) -> None:
        """Stop watching what the brain changes again by itself."""
        now = dt_util.utcnow().timestamp()
        for entity in entities:
            watched = self._watched.get(entity)
            # a call right after the decision only carries that decision out
            if watched is not None and now - watched[0] >= SETTLE_S:
                del self._watched[entity]

    @callback
    def _changed(self, event: Event) -> None:
        entity = event.data.get("entity_id", "")
        watched = self._watched.get(entity)
        if watched is None:
            return
        old, new = event.data.get("old_state"), event.data.get("new_state")
        if old is None or new is None or {old.state, new.state} & _GONE:
            return
        at, saw, said = watched
        age = dt_util.utcnow().timestamp() - at
        if age > WINDOW_S:
            del self._watched[entity]
            return
        before, after = _what(old), _what(new)
        if age < SETTLE_S or before == after:
            return
        del self._watched[entity]
        self.entries.append(
            {
                "at": dt_util.now().isoformat(timespec="seconds"),
                "entity": entity,
                "saw": saw,
                "nano": said,
                "before": before,
                "after": after,
                "by_user": event.context.user_id is not None,
            }
        )
        del self.entries[:-KEEP]
        self._store.async_delay_save(lambda: {"entries": self.entries}, 5)
