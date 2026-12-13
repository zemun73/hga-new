"""
"Isključi odsustvo kad se približim na 10 km": arm it for today.

Your sentence arms the one automatic step the brain may take about the away
mode: when you cross to within 10 km of home it switches the away mode OFF
(never on), through the Tool Gateway, once. The arming ends at midnight or
after that one use, whichever comes first. It is your sentence that arms it, so
it never arms itself.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from homeassistant.util import dt as dt_util

from .memory.semantic import fold
from .orchestrator import BrainReply

if TYPE_CHECKING:
    from collections.abc import Callable

OFF = re.compile(r"\b(iskljuci|ugasi|skini)\b")
AWAY = re.compile(r"\bodsustv\w*\b")
ARRIVE = re.compile(r"\b(priblizim|stignem|vratim|dolazim)\w*|\b10 km\b")


class ArrivalAgent:
    """Arms the away-off for today from one sentence."""

    def __init__(self, insight: Callable[[], Any]) -> None:
        """``insight()`` returns the Insight module (or None)."""
        self._insight = insight

    def wants(self, text: str) -> bool:
        """Return whether the sentence asks for the arrival rule."""
        t = fold(text)
        return all(p.search(t) for p in (OFF, AWAY, ARRIVE))

    async def run(self, _text: str) -> BrainReply:
        """Arm it for today and say exactly what will happen."""
        ins = self._insight()
        if ins is None:
            return BrainReply(
                handled=True, text="Modul za prisustvo nije aktivan.", ok=False
            )
        ins.arm(dt_util.now())
        km = ins.distance_km
        where = f" Sada si {km:g} km od kuće." if km is not None else ""
        return BrainReply(
            handled=True,
            text=(
                "Naoružano do ponoći: čim pređeš na 10 km ili manje od kuće, "
                "isključiću Režim odsustva (samo isključivanje, jednom) i javiti ti."
                + where
            ),
            agent="arrival",
            data={"armed": True},
        )
