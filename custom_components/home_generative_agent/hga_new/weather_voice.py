"""
The weather, answered at once and without a language model.

"Kakvo će vreme biti sutra", "hoće li padati kiša", "prognoza": the forecast is
read from Home Assistant's own weather entity and said in one or two short
sentences. Read only. A sentence it does not understand is left to the model.
"""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Any

from homeassistant.util import dt as dt_util

from .memory.semantic import fold
from .orchestrator import BrainReply
from .speech_sr import degrees_word, number_words

if TYPE_CHECKING:
    from datetime import date

    from homeassistant.core import HomeAssistant

CACHE_S = 1800.0
FEW_DAYS = 2  # up to this many are said in full
_BAD = {"unknown", "unavailable", "none", ""}
_WET = {"rainy", "pouring", "lightning-rainy", "snowy-rainy", "hail"}
_SNOW = {"snowy", "snowy-rainy"}
_WORDS = {
    "sunny": "sunčano",
    "clear-night": "vedro",
    "clear": "vedro",
    "partlycloudy": "delimično oblačno",
    "cloudy": "oblačno",
    "rainy": "kišovito",
    "pouring": "jaka kiša",
    "lightning": "grmljavina",
    "lightning-rainy": "grmljavina sa kišom",
    "snowy": "sneg",
    "snowy-rainy": "susnežica",
    "hail": "grad",
    "fog": "magla",
    "windy": "vetrovito",
    "windy-variant": "vetrovito",
    "exceptional": "neuobičajeno vreme",
}
_DAYS = ("ponedelj", "utor", "sred", "cetvrt", "pet", "subot", "nedelj")
_DAY_NAMES = (
    "u ponedeljak",
    "u utorak",
    "u sredu",
    "u četvrtak",
    "u petak",
    "u subotu",
    "u nedelju",
)

_COMMAND = re.compile(
    r"^\s*(?:molim te\s+)?"
    r"(?:pusti|zasviraj|upali|ugasi|podseti|zapamti|dodaj|posalji)\b"
)
_PAST = re.compile(r"\b(?:juce|sinoc|bilo|bila|prosl\w*|padala|padao)\b")
_ASKS = re.compile(
    r"\bprognoz\w*|"
    r"\bkakv\w*\b.*\bvreme\b|"
    r"\bvreme\s+(?:danas|sutra|prekosutra|napolju|za\s+vikend)\b|"
    r"\b(?:hoce li|da li|ima li|bice li|treba li|jel|je li|pada li|kad|kada)\b.*"
    r"\b(?:kis\w*|sneg\w*|kisobran\w*|pljus\w*)"
)


def is_weather_question(text: str) -> bool:
    """Return whether a sentence asks about the weather now or ahead."""
    f = fold(text)
    return bool(_ASKS.search(f)) and not (_COMMAND.search(f) or _PAST.search(f))


def _asked_days(f: str, today: date) -> list[int]:
    """Return which days ahead are asked about (0 is today)."""
    if re.search(r"\bprekosutra\b", f):
        return [2]
    if re.search(r"\bsutra\b", f):
        return [1]
    if re.search(r"\bvikend\w*\b", f):
        ahead = (5 - today.weekday()) % 7
        return [0] if today.weekday() == 6 else [ahead, ahead + 1]  # noqa: PLR2004
    if re.search(r"\b(?:naredni\w*|sledeci\w*|dana|nedelju dana)\b", f):
        return [0, 1, 2, 3, 4]
    for n, stem in enumerate(_DAYS):
        if re.search(rf"\bu {stem}\w*\b", f):
            return [(n - today.weekday()) % 7]
    return [0]


def _day_name(ahead: int, today: date) -> str:
    near = {0: "danas", 1: "sutra", 2: "prekosutra"}
    return near.get(ahead) or _DAY_NAMES[(today.weekday() + ahead) % 7]


def _degrees(value: Any) -> str:
    n = round(float(value))
    return f"{number_words(n)} {degrees_word(n)}"


def _line(day: dict[str, Any], name: str, *, short: bool) -> str:
    sky = _WORDS.get(str(day.get("condition")), str(day.get("condition")))
    high, low = day.get("temperature"), day.get("templow")
    out = f"{name} {sky}"
    if high is not None:
        out += f", do {number_words(round(float(high))) if short else _degrees(high)}"
    if low is not None and not short:
        out += f", najniža {number_words(round(float(low)))}"
    return out


def compose(text: str, forecast: list[dict[str, Any]], today: date) -> str | None:
    """Return the spoken answer, or None when the days asked for are missing."""
    f = fold(text)
    by_date: dict[date, dict[str, Any]] = {}
    for row in forecast:
        when = dt_util.parse_datetime(str(row.get("datetime") or ""))
        if when is not None:
            by_date[dt_util.as_local(when).date()] = row
    picked = [
        (ahead, row)
        for ahead in _asked_days(f, today)
        for d, row in by_date.items()
        if (d - today).days == ahead
    ]
    if not picked:
        return None
    many = len(picked) > FEW_DAYS
    lines = [_line(row, _day_name(ahead, today), short=many) for ahead, row in picked]
    body = "; ".join(lines) if many else ". ".join(x[0].upper() + x[1:] for x in lines)
    if re.search(r"\bprognoz\w*|\bkakv\w*", f):
        return body[0].upper() + body[1:] + "."
    kinds = _SNOW if "sneg" in f else _WET | _SNOW
    hit = any(
        str(row.get("condition")) in kinds or float(row.get("precipitation") or 0) >= 1
        for _, row in picked
    )
    return ("Da. " if hit else "Ne. ") + body[0].upper() + body[1:] + "."


class WeatherVoice:
    """Answers from the forecast, kept for half an hour."""

    def __init__(self, hass: HomeAssistant) -> None:
        """Nothing is read until somebody asks."""
        self._hass = hass
        self._forecast: list[dict[str, Any]] = []
        self._at: float | None = None

    def _entity(self) -> str | None:
        for st in self._hass.states.async_all("weather"):
            if st.state.lower() not in _BAD:
                return st.entity_id
        return None

    def wants(self, text: str) -> bool:
        """Return whether this is a weather question it can try to answer."""
        return is_weather_question(text) and self._entity() is not None

    async def _fetch(self, entity_id: str) -> list[dict[str, Any]]:
        if self._at is not None and time.monotonic() - self._at < CACHE_S:
            return self._forecast
        res = await self._hass.services.async_call(
            "weather",
            "get_forecasts",
            {"entity_id": entity_id, "type": "daily"},
            blocking=True,
            return_response=True,
        )
        row = res.get(entity_id) if isinstance(res, dict) else None
        found = row.get("forecast") if isinstance(row, dict) else None
        if isinstance(found, list) and found:
            self._forecast = [x for x in found if isinstance(x, dict)]
            self._at = time.monotonic()
        return self._forecast

    async def run(self, text: str) -> BrainReply:
        """Answer, or leave the sentence to the model."""
        entity = self._entity()
        if entity is None:
            return BrainReply(handled=False)
        said = compose(text, await self._fetch(entity), dt_util.now().date())
        if said is None:
            return BrainReply(handled=False)
        return BrainReply(handled=True, text=said)


__all__ = ["WeatherVoice", "compose", "is_weather_question"]
