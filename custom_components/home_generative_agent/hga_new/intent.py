"""
Intent guess: a sentence nobody routed, matched to one the brain knows.

Only runs last. When an unrouted sentence is very close to a known one, the
brain asks "Misliš na …? da/ne" and, on a yes, answers that known sentence.
Nothing is acted on a guess; the answer is the same read-only answer you would
get by typing the known sentence.
"""

from __future__ import annotations

from .memory.semantic import similarity
from .orchestrator import BrainReply

KNOWN = (
    "hladno mi je",
    "vruce mi je",
    "zagusljivo je",
    "suvo mi je",
    "mrak je",
    "blesti mi svetlo",
    "ostavio sam svetlo upaljeno",
    "koliko sam daleko od kuce",
    "kako je kuca",
    "kakav je vazduh",
)
THRESHOLD = 0.75


class IntentGuess:
    """Last agent: close-enough sentences become a question with da/ne."""

    def best(self, text: str) -> str | None:
        """Return the known sentence this one is closest to, or None."""
        scored = [(similarity(k, text), k) for k in KNOWN]
        score, phrase = max(scored)
        return phrase if score >= THRESHOLD else None

    def wants(self, text: str) -> bool:
        """Return whether the sentence is close to a known one."""
        return self.best(text) is not None

    async def run(self, text: str) -> BrainReply:
        """Ask whether the guess is right; the Telegram yes runs it."""
        phrase = self.best(text)
        if phrase is None:
            return BrainReply(handled=False)
        return BrainReply(
            handled=True,
            text=f"Misliš na „{phrase}“? Odgovori da ili ne.",
            agent="intent",
            asked=True,
            data={"guess": phrase, "proposal": {"agent": "intent", "reask": phrase}},
        )
