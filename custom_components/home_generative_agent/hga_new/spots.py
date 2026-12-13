"""
The other lights by name: picture light, hallway, kitchen.

Read-only. "A svetlo slika?" is answered from that engine's last decision (state
and the reason it gave), never by switching anything.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from .memory.semantic import fold
from .orchestrator import BrainReply

if TYPE_CHECKING:
    from collections.abc import Callable

SPOTS: dict[str, tuple[re.Pattern[str], str]] = {
    "picture": (re.compile(r"\b(slik[aeiu]|slici)\b"), "Svetlo slike"),
    "hallway": (re.compile(r"\b(hodnik\w*)\b"), "Hodnik"),
    "kitchen": (re.compile(r"\b(kuhinj\w*)\b"), "Kuhinja"),
}
_LIGHT = re.compile(r"\b(svetl\w*|lamp\w*|osvetlj\w*)\b")


class SpotsAgent:
    """Answers about one named light from its engine's last decision."""

    def __init__(self, last: Callable[[str], Any]) -> None:
        """``last(name)`` returns that engine's latest decision or None."""
        self._last = last

    def which(self, text: str) -> str | None:
        """Return the spot a sentence asks about (needs a light word or a bare name)."""
        t = fold(text)
        for key, (pattern, _label) in SPOTS.items():
            if pattern.search(t) and (key == "picture" or _LIGHT.search(t)):
                return key
        return None

    def wants(self, text: str) -> bool:
        """Return whether the sentence asks about one of the named lights."""
        return self.which(text) is not None

    async def run(self, text: str) -> BrainReply:
        """Return the state of that light and why the engine left it so."""
        key = self.which(text) or "picture"
        label = SPOTS[key][1]
        d = self._last(key)
        if d is None:
            return BrainReply(
                handled=True, text=f"{label}: još nemam očitavanje.", ok=False
            )
        state = getattr(d, "state", None)
        if state is None and key == "kitchen":
            state = "upaljeno" if getattr(d, "lights_on", False) else "ugašeno"
        names = {"on": "upaljeno", "off": "ugašeno"}
        shown = names.get(str(state), str(state) if state else "stanje nepoznato")
        why = f" Razlog: {d.reasons[0]}." if d.reasons else ""
        return BrainReply(
            handled=True,
            text=f"{label}: {shown}.{why} Nisam ništa pokrenuo.",
            agent="spots",
            data={"spot": key, "acted": False},
        )
