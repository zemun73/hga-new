"""
What was changed after Nano decided: the examples it learns from.

Nano does not learn while it runs. Each time a device it just decided about is
changed by someone else, the line it saw, what it said and what happened are
kept on disk. What the brain or an automation changes is left out, and so is a
player that only stops between two songs: a stop counts when it lasts. They are
still candidates and are read through before a new training.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from homeassistant.const import EVENT_STATE_CHANGED
from homeassistant.core import callback
from homeassistant.helpers.event import async_call_later
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

if TYPE_CHECKING:
    from homeassistant.core import CALLBACK_TYPE, Event, HomeAssistant, State

STORAGE_KEY = "home_generative_agent.hga_new_nano_corrections"
SETTLE_S = 60.0  # changes this soon are Nano's own call arriving
WINDOW_S = 1800.0
KEEP = 500
LASTS_S = 45.0  # a player that stops for less is between two songs
_ATTRS = ("brightness", "percentage", "temperature", "fan_mode", "volume_level")
_GONE = {"unavailable", "unknown"}


def _what(state: State) -> dict[str, Any]:
    """Return the parts of a state that somebody can change."""
    found = {k: state.attributes[k] for k in _ATTRS if k in state.attributes}
    return {"state": state.state, **found}


def by_automation(event: Event[Any]) -> bool:
    """Return whether an automation made this change, not a person."""
    return event.context.parent_id is not None and event.context.user_id is None


def _between_songs(entry: dict[str, Any]) -> bool:
    """Return whether an old entry is only a player's own change of state."""
    return (
        str(entry.get("entity", "")).startswith("media_player.")
        and not entry.get("by_user")
        and not entry.get("lasted")
        and (entry.get("before") or {}).get("state")
        != (entry.get("after") or {}).get("state")
    )


class NanoCorrections:
    """Watch each device Nano decided about and keep what was changed after."""

    def __init__(self, hass: HomeAssistant) -> None:
        """Start with nothing watched."""
        self._hass = hass
        self._store: Store = Store(hass, 1, STORAGE_KEY)
        self._watched: dict[str, tuple[float, str, str]] = {}
        self._waiting: dict[str, CALLBACK_TYPE] = {}
        self.entries: list[dict[str, Any]] = []

    async def async_load(self) -> None:
        """Keep what was collected before a restart."""
        data = await self._store.async_load()
        if isinstance(data, dict):
            kept = [e for e in data.get("entries", []) if not _between_songs(e)]
            self.entries = [*kept, *self.entries][-KEEP:]

    def async_listen(self) -> CALLBACK_TYPE:
        """Hear the changes of the watched devices."""
        stop = self._hass.bus.async_listen(EVENT_STATE_CHANGED, self._changed)

        @callback
        def end() -> None:
            stop()
            for cancel in self._waiting.values():
                cancel()
            self._waiting.clear()

        return end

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
    def _changed(self, event: Event[Any]) -> None:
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
        if age < SETTLE_S or before == after or by_automation(event):
            return
        entry = {
            "at": dt_util.now().isoformat(timespec="seconds"),
            "entity": entity,
            "saw": saw,
            "nano": said,
            "before": before,
            "after": after,
            "by_user": event.context.user_id is not None,
        }
        if _between_songs(entry):
            self._wait(entry)
            return
        del self._watched[entity]
        self._keep(entry)

    @callback
    def _wait(self, entry: dict[str, Any]) -> None:
        """Keep a player's change only if it is still so a little later."""
        entity = entry["entity"]
        if entity in self._waiting:
            return

        @callback
        def look(_: Any) -> None:
            self._waiting.pop(entity, None)
            now = self._hass.states.get(entity)
            if (
                now is None
                or now.state != entry["after"]["state"]
                or entity not in self._watched
            ):
                return
            del self._watched[entity]
            self._keep({**entry, "lasted": True})

        self._waiting[entity] = async_call_later(self._hass, LASTS_S, look)

    @callback
    def _keep(self, entry: dict[str, Any]) -> None:
        self.entries.append(entry)
        del self.entries[:-KEEP]
        self._store.async_delay_save(lambda: {"entries": self.entries}, 5)
