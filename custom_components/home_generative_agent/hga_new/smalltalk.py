"""
Greetings and the time of day, answered by a rule and never by a model.

"Dobro jutro", "dobar dan" and "koliko je sati" were sent to the language
model, which used quota and several seconds to say what a clock knows. The
greeting is matched to the hour of the day, not to the words the user chose.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from homeassistant.util import dt as dt_util

from .memory.semantic import fold
from .orchestrator import BrainReply

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Callable

_GREETING = re.compile(
    r"^((?:alexa|aleksa) |dakomanda |iceman )?"
    r"(dobro jutro|dobar dan|dobro vece|dobra vece|zdravo|cao|ej|hej|zdravo iceman)"
    r"( (?:alexa|aleksa)| iceman)?$"
)
_TIME = re.compile(
    r"^((?:alexa|aleksa) )?(koliko je (sati|casova|sada sati|sad sati)|"
    r"koje je (sada |sad )?vreme|koliko je sat|koji je sat|"
    r"koliko je vreme)( (?:alexa|aleksa))?$"
)


def _tidy(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", fold(text).lower()).strip()


def greeting_for(now: dt.datetime) -> str:
    """Return the answer to a greeting for this hour."""
    hour = now.hour
    if hour < 5 or hour >= 22:  # noqa: PLR2004
        return "Dobro veče. Kako mogu da ti pomognem?"
    if hour < 11:  # noqa: PLR2004
        return "Dobro jutro. Kako mogu da ti pomognem?"
    if hour < 18:  # noqa: PLR2004
        return "Dobar dan. Kako mogu da ti pomognem?"
    return "Dobro veče. Kako mogu da ti pomognem?"


def time_line(now: dt.datetime) -> str:
    """Return the time as a person says it."""
    return f"Trenutno je {now.hour} časova i {now.minute} minuta."


class SmallTalkAgent:
    """Greets and tells the time."""

    def __init__(self, clock: Callable[[], dt.datetime] | None = None) -> None:
        """``clock`` returns the local time; the tests move it."""
        self._now = clock or dt_util.now

    def wants(self, text: str) -> bool:
        """Return whether the sentence is only a greeting or a time question."""
        tidy = _tidy(text)
        return bool(_GREETING.match(tidy) or _TIME.match(tidy))

    async def run(self, text: str) -> BrainReply:
        """Answer from the clock."""
        tidy = _tidy(text)
        now = self._now()
        said = time_line(now) if _TIME.match(tidy) else greeting_for(now)
        return BrainReply(handled=True, text=said, ok=True, agent="smalltalk")
