"""
Situation agent: a sentence about you becomes a conclusion, never an action.

"Hladno mi je", "mrak je", "smrdi" say nothing to do, but they say something
true: the person is cold, the room is dark, the air is bad. This agent reads
the sentence as a fact about the person, checks it against what the house
measures, and answers with the conclusion and the smallest step it *would*
take. It only reads: nothing here calls a service, so a sentence can never
switch a device. A later release may let a confirmed step go through the
Tool Gateway; this one answers.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from homeassistant.util.location import distance as _distance_m

from .devices import dev
from .music.models import fold
from .orchestrator import BrainReply

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

COLD_BELOW = 22.0
HOT_ABOVE = 25.0
DRY_BELOW = 40.0
BAD_AIR = 35.0
DARK_BELOW = 10.0
BRIGHT_ABOVE = 40.0
AWAY_NOTE = "Odsustvo je uključeno, pa motor sada ne reaguje na sobu."

_PATTERNS: dict[str, re.Pattern[str]] = {
    "cold": re.compile(
        r"\b(hladno mi je|hladno je|zima mi je|ledeno je|zebem|"
        r"smrzavam( se)?|mrzne me)\b"
    ),
    "hot": re.compile(
        r"\b(vruce mi je|toplo mi je|prevruce( je)?|vruce je|pece me|znojim se)\b"
    ),
    "stuffy": re.compile(
        r"\b(zagusljivo|vazduh je lose|vazduh je los|smrdi|zadah|kijam|kasljem|"
        r"tesko mi je disati)\b"
    ),
    "dry": re.compile(
        r"\b(suvo mi je|suvo je|suv vazduh|suvo grlo|grlo me (skrebe|sece))\b"
    ),
    "dark": re.compile(
        r"\b(mrak je|mracno je|tamno je|ne vidim (nista|dobro)|slabo vidim|"
        r"nista se ne vidi)\b"
    ),
    "bright": re.compile(
        r"\b(blesti|presvetlo|previse svetla|jako svetlo|svetlo mi smeta)\b"
    ),
    "left_on": re.compile(
        r"\b(jesam li ostavio|sta je upaljeno|da li je nesto upaljeno|"
        r"ostavio sam upaljeno)\b"
    ),
    "distance": re.compile(
        r"\b(koliko sam (daleko|udaljen)|koliko km (sam )?(od kuce|daleko)|"
        r"koliko sam od kuce)\b"
    ),
    "leaving": re.compile(
        r"\b(odlazim|izlazim|krecem na posao|idem na posao|idem od kuce|"
        r"izasao sam)\b"
    ),
}


def classify(text: str) -> str | None:
    """Return the kind of situation a sentence states, or ``None``."""
    f = fold(text)
    for kind, pattern in _PATTERNS.items():
        if pattern.search(f):
            return kind
    return None


def _num(value: float | None, unit: str) -> str | None:
    return f"{value:g} {unit}" if value is not None else None


PURIFIER = dev("fan.zhimi_mb5_e4cb_air_purifier")
HUMIDIFIER = dev("humidifier.deerma_jsq2w_fd7c_humidifier")


def _step(
    domain: str,
    service: str,
    entity_ids: list[str],
    summary: str,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return one proposed Gateway call (waits for a yes in Telegram)."""
    return {
        "agent": "situation",
        "domain": domain,
        "service": service,
        "entity_ids": entity_ids,
        "data": data or {},
        "summary": summary,
    }


def _meters(hass: Any, lat: float, lon: float) -> float | None:
    """Return the metres from the configured home to a point."""
    return _distance_m(hass.config.latitude, hass.config.longitude, lat, lon)


class SituationAgent:
    """Turn "mi je hladno" into a checked conclusion; read-only."""

    def __init__(
        self,
        hass: HomeAssistant,
        env_last: Callable[[], Any],
        lights_last: Callable[[], Any],
        grounding: Any = None,
    ) -> None:
        """``env_last``/``lights_last`` return the engines' latest decisions."""
        self._grounding = grounding
        self._hass = hass
        self._env = env_last
        self._lights = lights_last

    def wants(self, text: str) -> bool:
        """Return whether the sentence states a situation."""
        return classify(text) is not None

    async def run(self, text: str) -> BrainReply:
        """Answer with the conclusion; ``acted`` is always False."""
        kind = classify(text) or ""
        env = self._env()
        handlers = {
            "cold": self._cold,
            "hot": self._hot,
            "stuffy": self._stuffy,
            "dry": self._dry,
            "dark": self._dark,
            "bright": self._bright,
            "left_on": self._left_on,
            "leaving": self._leaving,
            "distance": self._distance,
        }
        needs_env = kind in {"cold", "hot", "stuffy", "dry"}
        if needs_env and env is None:
            return BrainReply(handled=True, text="Još nemam očitavanje sobe.", ok=False)
        text_out = handlers[kind](env)
        away = bool(getattr(env, "away", False))
        if (needs_env or kind in {"dark", "bright"}) and away:
            text_out = f"{text_out} {AWAY_NOTE}"
        data: dict[str, Any] = {"situation": kind, "acted": False}
        proposal = None if away else self._proposal(kind, env)
        g = self._grounding
        if g is not None:
            note = g.note(kind)
            if note:
                text_out = f"{text_out} {note}"
            if proposal and g.declined(str(proposal["summary"])):
                text_out = f"{text_out} Taj korak ne nudim jer si ga već odbio."
                proposal = None
        if proposal:
            data["proposal"] = proposal
        return BrainReply(handled=True, text=text_out, data=data)

    def _proposal(self, kind: str, env: Any) -> dict[str, Any] | None:
        """Return the one step to offer for a yes, or None (never run here)."""
        if kind == "stuffy":
            pm = getattr(env, "pm25", None)
            if pm is not None and pm > BAD_AIR and self._known(PURIFIER):
                return _step("fan", "turn_on", [PURIFIER], "prečišćivač je pokrenut")
        elif kind == "dry":
            h = getattr(env, "humidity", None)
            if h is not None and h < DRY_BELOW and self._known(HUMIDIFIER):
                return _step(
                    "humidifier", "turn_on", [HUMIDIFIER], "ovlaživač je upaljen"
                )
        elif kind in {"dark", "bright"}:
            return self._light_step(kind)
        elif kind == "left_on":
            on = [
                s.entity_id
                for s in self._hass.states.async_all("light")
                if s.state == "on"
            ]
            if on:
                return _step("light", "turn_off", on, "upaljena svetla su ugašena")
        return None

    def _light_step(self, kind: str) -> dict[str, Any] | None:
        d = self._lights()
        if d is None or d.lux is None:
            return None
        if kind == "dark" and d.lux < DARK_BELOW:
            off = [
                x["entity"]
                for x in d.lamps
                if x.get("entity") and x.get("state") == "off"
            ]
            if off:
                return _step(
                    "light",
                    "turn_on",
                    off[:1],
                    "lampa je upaljena",
                    {"brightness_pct": 40},
                )
        if kind == "bright" and d.lux > BRIGHT_ABOVE:
            on = [
                x["entity"]
                for x in d.lamps
                if x.get("entity") and x.get("state") == "on"
            ]
            if on:
                return _step("light", "turn_off", on, "lampa je ugašena")
        return None

    def _known(self, entity_id: str) -> bool:
        st = self._hass.states.get(entity_id)
        return st is not None and st.state not in {"unavailable", "unknown"}

    @staticmethod
    def _cold(env: Any) -> str:
        t = env.temperature
        if t is None:
            return "Nemam očitavanje temperature, pa ne mogu da proverim."
        if t < COLD_BELOW:
            return (
                f"Zaključak: stvarno je hladno, unutra je {t:g} °C. "
                "Predlog: podići grejanje za 1 °C. Nisam ništa pokrenuo."
            )
        return (
            f"Zaključak: unutra je {t:g} °C, što je dovoljno toplo. "
            "Moguće je da je promaja ili ti je hladno iz drugog razloga. "
            "Predlog: proveri prozore. Nisam ništa pokrenuo."
        )

    @staticmethod
    def _hot(env: Any) -> str:
        t = env.temperature
        if t is None:
            return "Nemam očitavanje temperature, pa ne mogu da proverim."
        if t > HOT_ABOVE:
            return (
                f"Zaključak: stvarno je toplo, unutra je {t:g} °C. "
                "Predlog: spustiti grejanje ili provetriti. Nisam ništa pokrenuo."
            )
        return f"Zaključak: unutra je {t:g} °C, što nije toplo. Nisam ništa pokrenuo."

    @staticmethod
    def _stuffy(env: Any) -> str:
        parts = [
            _num(env.pm25, "µg/m³ PM2.5"),
            _num(env.temperature, "°C"),
            _num(env.humidity, "% vlažnosti"),
        ]
        facts = ", ".join(p for p in parts if p) or "nema očitavanja"
        if env.pm25 is not None and env.pm25 > BAD_AIR:
            return (
                f"Zaključak: vazduh je loš ({facts}). "
                "Predlog: pokrenuti prečišćivač. Nisam ništa pokrenuo."
            )
        return (
            f"Zaključak: vazduh po merenju nije loš ({facts}). "
            "Možda je stajao, pa pomaže provetravanje. Nisam ništa pokrenuo."
        )

    @staticmethod
    def _dry(env: Any) -> str:
        h = env.humidity
        if h is None:
            return "Nemam očitavanje vlažnosti, pa ne mogu da proverim."
        if h < DRY_BELOW:
            return (
                f"Zaključak: vazduh je zaista suv, vlažnost je {h:g} %. "
                "Predlog: pokrenuti ovlaživač. Nisam ništa pokrenuo."
            )
        return f"Zaključak: vlažnost je {h:g} %, što je u redu. Nisam ništa pokrenuo."

    def _dark(self, _env: Any) -> str:
        d = self._lights()
        if d is None or d.lux is None:
            return "Nemam očitavanje osvetljenosti, pa ne mogu da proverim."
        lamps_off = [x for x in d.lamps if x.get("state") == "off"]
        if d.lux < DARK_BELOW and lamps_off:
            return (
                f"Zaključak: stvarno je mračno ({d.lux:g} lx), a lampe su ugašene. "
                "Predlog: upaliti lampu. Nisam ništa pokrenuo."
            )
        return f"Zaključak: osvetljenost je {d.lux:g} lx. Nisam ništa pokrenuo."

    def _bright(self, _env: Any) -> str:
        d = self._lights()
        if d is None or d.lux is None:
            return "Nemam očitavanje osvetljenosti, pa ne mogu da proverim."
        on = [x for x in d.lamps if x.get("state") == "on"]
        if d.lux > BRIGHT_ABOVE and on:
            return (
                f"Zaključak: jako je svetlo ({d.lux:g} lx) i lampe gore. "
                "Predlog: ugasiti lampu. Nisam ništa pokrenuo."
            )
        return f"Zaključak: osvetljenost je {d.lux:g} lx. Nisam ništa pokrenuo."

    def _on_now(self) -> list[str]:
        return [
            st.attributes.get("friendly_name") or st.entity_id
            for st in self._hass.states.async_all("light")
            if st.state == "on"
        ]

    def _left_on(self, _env: Any) -> str:
        lights = self._on_now()
        if not lights:
            return "Nijedno svetlo ne gori. Nisam ništa pokrenuo."
        return (
            f"Upaljena svetla: {', '.join(lights)}. "
            "Predlog: ugasiti ih. Nisam ništa pokrenuo."
        )

    def _distance(self, _env: Any) -> str:
        for p in self._hass.states.async_all("person"):
            lat, lon = p.attributes.get("latitude"), p.attributes.get("longitude")
            if lat is None or lon is None:
                continue
            if p.state == "home":
                return "Kod kuće si. Nisam ništa pokrenuo."
            meters = _meters(self._hass, lat, lon)
            if meters is not None:
                return (
                    f"Udaljen si oko {meters / 1000:.1f} km od kuće. "
                    "Nisam ništa pokrenuo."
                )
        return "Nemam GPS lokaciju telefona, pa ne mogu da izmerim udaljenost."

    def _leaving(self, _env: Any) -> str:
        lights = self._on_now()
        left = f" Gore još {len(lights)} svetla." if lights else ""
        return (
            "Zaključak: izlaziš iz kuće."
            f"{left} Predlog: uključiti Režim odsustva na tabli. "
            "Nisam ništa pokrenuo."
        )
