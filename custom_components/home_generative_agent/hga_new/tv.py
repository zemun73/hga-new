"""
The television: its state, switching it ON at a word, OFF after a yes.

Reading is free ("da li je televizor upaljen"). OFF is ``media_player.turn_off``
on an entity whose device class is ``tv``, proposed with Da/Ne buttons. ON runs
the house's own wake-up script and nothing else: no lights, no scene. Both go
through the Tool Gateway. A two-word sentence whose verb the speech-to-text
spoiled ("Kupane televizor") counts as ON while the set is off.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from .devices import dev
from .heard import nearest_verb
from .memory.semantic import fold
from .orchestrator import BrainReply
from .types import (
    AgentIdentity,
    PermissionLevel,
    ToolCall,
    new_task_id,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, State

    from .gateway.gateway import ToolGateway

_TV = re.compile(r"\b(televizor\w*|tevizor\w*|tv|tv-?a|tv-?u)\b")
_OFF = re.compile(r"\b(ugasi|ugasiti|iskljuci|iskljucim|skini|zatvori)\b")
_ON = re.compile(r"\b(upali|ukljuci|palim|ukljucim)\b")
_ASK = re.compile(
    r"\b(da li|dal|jel|je li|kako|status|stanje|upaljen\w*|ukljucen\w*|"
    r"ugasen\w*|iskljucen\w*|radi|gleda\w*|ima li)\b"
)
_SOUND = re.compile(r"\b(ton|tona|tonu|zvuk\w*|mute|mjut\w*)\b")
# "upali televizor (u sobi, molim te)": anything more is another request
_POLITE = re.compile(
    r"\b(molim|te|vas|mi|nam|sada|odmah|opet|ponovo|samsung|u|dnevnoj|sobi|hej|ej|"
    r"da|mozes|mozete|li)\b"
)
TV_ON_SCRIPT = dev("script.samsung_tv_ukljuci")  # wakes the set over the network
AGENT_ID = "tv"
_DOWN = {"unavailable", "unknown"}
# The view of the set that also lists and opens its apps. While another
# integration shows the same set, it steps back so nothing is done twice.
APPS_VIEW = frozenset({dev("media_player.samsung_tv_smart")})


def is_on_command(text: str) -> bool:
    """Return whether the sentence asks for the set to go on, and only that."""
    t = fold(text)
    if not (_TV.search(t) and _ON.search(t)):
        return False
    rest = _POLITE.sub(" ", _ON.sub(" ", _TV.sub(" ", t)))
    return not re.search(r"\w", rest)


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
    """Answers about the television, switches it on, proposes switching it off."""

    def __init__(self, hass: HomeAssistant, gateway: ToolGateway | None = None) -> None:
        """Keep the handles."""
        self._hass = hass
        self._gateway = gateway

    def _spoiled_on(self, t: str) -> bool:
        """Return whether "Kupane televizor" is a spoiled "upali televizor"."""
        words = re.findall(r"\w+", t)
        if len(words) != 2 or not _TV.fullmatch(words[1]):  # noqa: PLR2004
            return False
        tv = find_tv(self._hass)
        if tv is None or (tv.state != "off" and tv.state not in _DOWN):
            return False
        return nearest_verb(words[0]) in {"upali", "ukljuci"}

    def wants(self, text: str) -> bool:
        """Return whether the sentence is about the television."""
        t = fold(text)
        if _SOUND.search(t):
            return False  # "ugasi ton na televizoru" is not switching the set off
        if not _TV.search(t):
            return False
        return (
            is_on_command(t)
            or bool(_OFF.search(t))
            or (bool(_ASK.search(t)) and not _ON.search(t))
            or self._spoiled_on(t)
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
        if is_on_command(t) or self._spoiled_on(t):
            return await self._on(tv, name)
        if tv.state in _DOWN:
            return BrainReply(
                handled=True,
                text=f"{name}: trenutno nije dostupan, ne vidim njegovo stanje.",
                agent="tv",
                data={"acted": False},
            )
        if _OFF.search(t):
            return self._off(tv, name)
        return BrainReply(
            handled=True,
            text=self._state_text(tv, name) + " Nisam ništa pokrenuo.",
            agent="tv",
            data={"acted": False},
        )

    async def _on(self, tv: State, name: str) -> BrainReply:
        """Wake the set with the house's own script, and do nothing else."""
        if tv.state != "off" and tv.state not in _DOWN:
            return BrainReply(
                handled=True,
                text=f"{name} je već uključen.",
                agent="tv",
                data={"acted": False},
            )
        if self._gateway is None or self._hass.states.get(TV_ON_SCRIPT) is None:
            return BrainReply(
                handled=True,
                text="Ne mogu da upalim televizor: nema skripte za paljenje.",
                agent="tv",
                ok=False,
                data={"acted": False},
            )
        res = await self._gateway.async_execute(
            AgentIdentity(AGENT_ID, PermissionLevel.CONTROLLED_EXECUTION),
            ToolCall(
                "script",
                "turn_on",
                [TV_ON_SCRIPT],
                task_id=new_task_id(),
                reason="Glasovna naredba: upali televizor",
            ),
        )
        ok = res.ok  # not in observe mode: nothing was sent
        return BrainReply(
            handled=True,
            text="Palim televizor." if ok else "Televizor nisam uspeo da upalim.",
            agent="tv",
            ok=ok,
            data={"acted": ok},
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
