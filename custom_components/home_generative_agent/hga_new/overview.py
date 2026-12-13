"""
One sentence about the house: "kako je kuća".

Read-only. It puts together what the engines already know (air and
temperature, lamps, away mode, distance, faults, today's energy) in the same
order every time, and says what it could not read instead of guessing.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from .memory.semantic import fold
from .orchestrator import BrainReply

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

WORDS = re.compile(
    r"\b(kako je (kuca|kod kuce|u kuci)|pregled kuce|stanje kuce|"
    r"sta ima novo|kakva je situacija|situacija (u )?(kuci|kod kuce)|"
    r"a kuca|ima li nesto( sto)?( treba)? da znam|ima li novosti|"
    r"sta (treba )?da znam)\b"
)


class OverviewAgent:
    """Answers the house summary from the engines' last readings."""

    def __init__(
        self,
        hass: HomeAssistant,
        env_last: Callable[[], Any],
        lights_last: Callable[[], Any],
        extras: Callable[[], dict[str, Any]],
    ) -> None:
        """``extras`` returns distance_km, faults (names) and energy lines."""
        self._hass = hass
        self._env = env_last
        self._lights = lights_last
        self._extras = extras

    def wants(self, text: str) -> bool:
        """Return whether the sentence asks for the house summary."""
        return WORDS.search(fold(text)) is not None

    async def run(self, _text: str) -> BrainReply:
        """Return the summary."""
        env, lights, ex = self._env(), self._lights(), self._extras()
        parts: list[str] = []
        if env is not None:
            parts.append(
                f"Unutra {env.temperature:g} °C, vlažnost {env.humidity:g}%, "
                f"PM2.5 {env.pm25:g}."
                if None not in (env.temperature, env.humidity, env.pm25)
                else "Senzori sobe trenutno nisu čitljivi."
            )
            out_t = getattr(env, "outdoor_temperature", None)
            if out_t is not None:
                parts.append(f"Napolju {out_t:g} °C.")
            if env.away:
                parts.append("Odsustvo je uključeno.")
        else:
            parts.append("Nemam očitavanje sobe.")
        on = [
            s.attributes.get("friendly_name", s.entity_id)
            for s in self._hass.states.async_all("light")
            if s.state == "on"
        ]
        parts.append(
            f"Upaljena svetla: {', '.join(on[:4])}."
            if on
            else "Nijedno svetlo ne gori."
        )
        if lights is not None and getattr(lights, "lux", None) is not None:
            parts.append(f"Osvetljenje {lights.lux:g} lx.")
        if ex.get("tv"):
            parts.append(str(ex["tv"]))
        km = ex.get("distance_km")
        if km is not None:
            parts.append(f"Udaljen si {km:g} km.")
        faults = ex.get("faults") or []
        parts.append(
            f"Kvar: {', '.join(faults[:3])}."
            if faults
            else "Nema prijavljenih kvarova."
        )
        parts.extend(
            f"{line[:1].upper()}{line[1:]}".rstrip(".") + "."
            for line in ex.get("energy", [])[:1]
        )
        return BrainReply(
            handled=True,
            text=" ".join(parts) + " Nisam ništa pokrenuo.",
            agent="overview",
            data={"overview": True, "acted": False},
        )
