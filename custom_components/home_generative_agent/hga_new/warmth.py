"""
"Hladno mi je": the person says the room is cold and the AC starts heating.

The user asked for this on 2026-12-29: no question, no proposal. Only a whole
short sentence counts, because the Echo also hears the television: "napolju je
hladno", "nije hladno" or a line from a film must not switch anything.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .logic.climate import CLIMATE, INDOOR, OUTDOOR
from .music.models import fold
from .orchestrator import BrainReply
from .types import (
    AgentIdentity,
    ExecutionOutcome,
    PermissionLevel,
    ToolCall,
    new_task_id,
)

if TYPE_CHECKING:
    from typing import Any

    from homeassistant.core import HomeAssistant

    from .gateway import ToolGateway

WARMTH_AGENT = AgentIdentity("warmth", PermissionLevel.CONTROLLED_EXECUTION)
TARGET = 23.0
FAN = "auto"
TOO_WARM_OUTSIDE = 25.0
_BAD = {"unknown", "unavailable"}

# Words that may stand around the sentence without changing what it says.
_FILLER = re.compile(
    r"\b(nano|iceman|joj|jao|au+|uf+|uh+|e|pa|bre|brate|bas|malo|nesto|strasno|"
    r"jako|mnogo|vala|stvarno|meni|ovde|unutra|u (dnevnoj )?(sobi|stanu|kuci)|"
    r"(upali|ukljuci) (klimu|grejanje))\b"
)
_COLD = frozenset(
    {
        "hladno",
        "hladno je",
        "je hladno",
        "hladno mi je",
        "mi je hladno",
        "zima je",
        "je zima",
        "zima mi je",
        "mi je zima",
        "ledeno je",
        "zebem",
        "smrzavam se",
        "smrzoh se",
        "smrznuh se",
        "smrznut sam",
        "mrznem se",
        "mrzne me",
    }
)


def is_cold(text: str) -> bool:
    """Return whether the whole sentence says that it is cold here."""
    return " ".join(_FILLER.sub(" ", fold(text)).split()) in _COLD


class Warmth:
    """Start the heating, through the Gateway, on a spoken "hladno mi je"."""

    def __init__(self, hass: HomeAssistant, gateway: ToolGateway) -> None:
        """Keep the house and the only door to it."""
        self._hass = hass
        self._gateway = gateway

    async def run(self, _text: str) -> BrainReply:
        """Heat to 23; above 25 outside only stop the cooling."""
        climate = self._hass.states.get(CLIMATE)
        if climate is None or climate.state in _BAD:
            return BrainReply(handled=True, text="Klima nije dostupna.", ok=False)
        outdoor = self._number(OUTDOOR)
        if outdoor is not None and outdoor > TOO_WARM_OUTSIDE:
            if climate.state != "cool":
                return BrainReply(
                    handled=True,
                    text=f"Napolju je {outdoor:g} stepeni, pa ne palim grejanje.",
                )
            ok = await self._send("set_hvac_mode", {"hvac_mode": "off"})
            return self._reply(ok, "Gasim hlađenje.")
        # The AC is an IR one with an assumed state: "heat" in the house may be
        # "off" on the wall, so the command is always sent. A warmer target that
        # is already set stays.
        current = climate.attributes.get("temperature")
        target = TARGET
        if climate.state == "heat" and isinstance(current, (int, float)):
            target = max(TARGET, float(current))
        ok = await self._send("set_hvac_mode", {"hvac_mode": "heat"})
        if ok:
            ok = await self._send("set_temperature", {"temperature": target})
            # The mode and the temperature matter; a refused fan is not a failure.
            await self._send("set_fan_mode", {"fan_mode": FAN})
        indoor = self._number(INDOOR)
        room = f" U sobi je {indoor:g}." if indoor is not None else ""
        return self._reply(ok, f"Palim grejanje na {target:g}.{room}")

    async def _send(self, service: str, data: dict[str, Any]) -> bool:
        out = await self._gateway.async_execute(
            WARMTH_AGENT,
            ToolCall(
                "climate",
                service,
                [CLIMATE],
                data,
                task_id=new_task_id(),
                reason="Hladno mi je",
            ),
        )
        return out.outcome in (
            ExecutionOutcome.VERIFIED,
            ExecutionOutcome.EXECUTED,
            ExecutionOutcome.DUPLICATE,  # the same command a moment ago
        )

    def _number(self, entity_id: str) -> float | None:
        state = self._hass.states.get(entity_id)
        try:
            return float(state.state) if state is not None else None
        except ValueError:
            return None

    @staticmethod
    def _reply(ok: bool, text: str) -> BrainReply:  # noqa: FBT001
        if not ok:
            return BrainReply(
                handled=True, text="Nisam uspeo da upravljam klimom.", ok=False
            )
        return BrainReply(handled=True, text=text)
