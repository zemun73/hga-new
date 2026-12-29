"""A phone that loses its place for a moment has not left home."""

from __future__ import annotations

from datetime import timedelta

from homeassistant.util import dt as dt_util

from custom_components.home_generative_agent.hga_new.home import anybody_home


async def test_only_a_lasting_absence_empties_the_home(hass, freezer) -> None:
    assert anybody_home(hass)  # no persons at all
    hass.states.async_set("person.x", "not_home")
    assert anybody_home(hass)
    freezer.tick(timedelta(seconds=301))
    assert not anybody_home(hass)
    hass.states.async_set("person.x", "home")
    freezer.move_to(dt_util.utcnow() + timedelta(hours=1))
    assert anybody_home(hass)
