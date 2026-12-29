"""
Is anybody home: a phone that loses its place for a moment has not left.

A phone's location can jump and report "not_home" for under a minute; on
2026-12-29 that put the living room lamps out with the user in the flat. The
home is empty only once every person has been away for five minutes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.util import dt as dt_util

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, State

AWAY_AFTER_S = 300.0


def still_home(person: State) -> bool:
    """Return whether this person is home, or has only just stopped being."""
    if person.state == "home":
        return True
    gone_for = (dt_util.utcnow() - person.last_changed).total_seconds()
    return gone_for < AWAY_AFTER_S


def anybody_home(hass: HomeAssistant) -> bool:
    """Return whether somebody is home (a home without persons counts as yes)."""
    people = hass.states.async_all("person")
    return not people or any(still_home(p) for p in people)
