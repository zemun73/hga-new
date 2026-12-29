"""
The television: its state, and switching it OFF after a yes.

Reading is free ("da li je televizor upaljen"). The only action is
``media_player.turn_off`` on an entity whose device class is ``tv``; it is
proposed with Da/Ne buttons and runs through the Tool Gateway like every other
step. Switching it ON is not offered: over the network a Samsung set often
cannot be woken reliably, so the brain says so instead of pretending.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from .devices import dev
from .memory.semantic import fold
from .orchestrator import BrainReply

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, State

_TV = re.compile(r"\b(televizor\w*|tevizor\w*|tv|tv-?a|tv-?u)\b")
_OFF = re.compile(r"\b(ugasi|ugasiti|iskljuci|iskljucim|skini|zatvori)\b")
_ON = re.compile(r"\b(upali|ukljuci|palim|ukljucim)\b")
_ASK = re.compile(
    r"\b(da li|dal|jel|je li|kako|status|stanje|upaljen\w*|ukljucen\w*|"
    r"ugasen\w*|iskljucen\w*|radi|gleda\w*|ima li)\b"
)
_SOUND = re.compile(r"\b(ton|tona|tonu|zvuk\w*|mute|mjut\w*)\b")
_DOWN = {"unavailable", "unknown"}
# The view of the set that also lists and opens its apps. While another
# integration shows the same set, it steps back so nothing is done twice.
APPS_VIEW = frozenset({dev("media_player.samsung_tv_smart")})


def tv_sets(hass: HomeAssistant) -> list[State]:
    """Return the televisions, each set once."""
    sets = [
        s
        for s in hass.states.async_all("media_player")
        if s.attributes.get("device_class") == "tv"
    ]
    others = [s for s in sets if s.entity_id not in APPS_VIEW]
    return others if any(s.state not in _DOWN for s in others) else sets


def find_tv(hass: HomeAssistant) -> State | None:
    """Return the television (device class tv), preferring one that works."""
    sets = tv_sets(hass)
    sets.sort(key=lambda s: s.state in _DOWN)
    return sets[0] if sets else None


def tv_line(hass: HomeAssistant) -> str | None:
    """Return a short sentence about the television when it is on (for the overview)."""
    tv = find_tv(hass)
    if tv is None or tv.state in _DOWN or tv.state == "off":
        return None
    return "Televizor je uključen."


class TvAgent:
    """Answers about the television and proposes switching it off."""

    def __init__(self, hass: HomeAssistant) -> None:
        """Keep the hass handle."""
        self._hass = hass

    def wants(self, text: str) -> bool:
        """Return whether the sentence is about the television."""
        t = fold(text)
        if _SOUND.search(t):
            return False  # "ugasi ton na televizoru" is not switching the set off
        return bool(_TV.search(t)) and bool(
            _OFF.search(t) or _ON.search(t) or _ASK.search(t)
        )

    async def run(self, text: str) -> BrainReply:
        """Answer, or propose the one step the brain may take."""
        t = fold(text)
        tv = find_tv(self._hass)
        if tv is None:
            return BrainReply(
                handled=True, text="Televizor nisam našao u kući.", ok=False
            )
        name = tv.attributes.get("friendly_name", tv.entity_id)
        if tv.state in _DOWN:
            return BrainReply(
                handled=True,
                text=f"{name}: trenutno nije dostupan, ne vidim njegovo stanje.",
                agent="tv",
                data={"acted": False},
            )
        if _OFF.search(t):
            return self._off(tv, name)
        if _ON.search(t) and not _ASK.search(t):
            return BrainReply(
                handled=True,
                text=(
                    "Paljenje televizora ne radim: preko mreže se Samsung ne budi "
                    "pouzdano. Ugasiti ga mogu."
                ),
                agent="tv",
                data={"acted": False},
            )
        return BrainReply(
            handled=True,
            text=self._state_text(tv, name) + " Nisam ništa pokrenuo.",
            agent="tv",
            data={"acted": False},
        )

    @staticmethod
    def _state_text(tv: State, name: str) -> str:
        if tv.state == "off":
            return f"{name} je ugašen."
        source = tv.attributes.get("source")
        extra = f", izvor {source}" if source else ""
        return f"{name} je uključen{extra}."

    @staticmethod
    def _off(tv: State, name: str) -> BrainReply:
        if tv.state == "off":
            return BrainReply(
                handled=True,
                text=f"{name} je već ugašen.",
                agent="tv",
                data={"acted": False},
            )
        proposal: dict[str, Any] = {
            "agent": "tv",
            "domain": "media_player",
            "service": "turn_off",
            "entity_ids": [tv.entity_id],
            "data": {},
            "summary": "Ugasiti televizor",
        }
        return BrainReply(
            handled=True,
            text=f"{name} je uključen. Mogu da ga ugasim.",
            agent="tv",
            asked=True,
            data={"acted": False, "proposal": proposal},
        )
