"""
The air decided by an AI model: purifier speed and humidifier.

Like the climate brain: the model gets the facts (PM2.5 indoors and outdoors and
how it moved, humidity, temperature, what the purifier and humidifier do now,
what it decided last time and what came of it) and decides the purifier speed,
the humidifier (on/off, level) and when to look again. The answer is checked
against what the devices can do, and the engine applies the owner's hard limits
on top (quiet night, a floor for bad air, humidity ceiling) before anything goes
through the Tool Gateway. When the model does not answer, the fixed rules of the
engine decide, as before.
"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from .climate_brain import _grade, _num, ask_json, parse_json_object

_LOGGER = logging.getLogger(__name__)

RECHECK_MIN, RECHECK_MAX, RECHECK_DEFAULT = 10, 30, 15  # minutes
MIN_GAP_S = 600.0  # air changes slowly: a model call every 10 minutes at most
RETRY_S = 600.0
PM_JUMP = 30.0  # µg/m³: look again early
HUMIDITY_JUMP = 5.0
HISTORY_S = 3600.0  # a shorter history keeps each request small
TREND_POINTS = (0, 10, 20, 30, 60)  # minutes back

SYSTEM = (
    "Ti upravljaš kvalitetom vazduha u stanu: prečišćivačem vazduha i "
    "ovlaživačem. Dobijaš činjenice: PM2.5 u stanu i napolju, vlažnost, "
    "temperaturu, šta uređaji trenutno rade, šta mogu (dozvoljene brzine "
    "prečišćivača, nivoi ovlaživača), kretanje PM2.5 i vlažnosti i šta si "
    "poslednji put odlučio i šta se od tada desilo. Razmišljaj logički: prečišćivač "
    "treba da radi jače kad je vazduh u stanu lošiji i da se smanji kad PM2.5 "
    "dugo pada; ako od tvoje odluke PM2.5 ne pada, a trebalo bi, reci to u "
    "'why' i pojačaj. Ako je napolju gore nego unutra, prozori ostaju "
    "zatvoreni. Ovlaživač drži vlažnost udobnom (oko 40 do 45 %), gasi se kad "
    "je dovoljno vlažno i ne radi bez potrebe. Pravila vlasnika koja kod "
    "sprovodi u svakom slučaju: noću (od 22 do 7) prečišćivač ne radi jače od "
    "50 %; kad je vazduh loš, prečišćivač ne ide ispod donje granice; iznad "
    "50 % vlažnosti ovlaživač je ugašen. "
    "Vrati SAMO JSON, bez teksta oko njega:\n"
    '{"purifier_pct": jedna od dozvoljenih brzina ili null,\n'
    ' "humidifier": true|false|null,\n'
    ' "humidifier_level": jedan od ponuđenih nivoa ili null,\n'
    ' "recheck_min": 5-30 (za koliko minuta da te pitam ponovo),\n'
    ' "why": "jedna kratka rečenica na srpskom: šta si video i zašto"}\n'
    "null znači: ne diraj, odlučuju fiksna pravila. Koristi samo ponuđene "
    "vrednosti."
)


@dataclass(frozen=True)
class AirFacts:
    """What is known about the air right now."""

    pm25: float | None
    outdoor_pm25: float | None
    humidity: float | None
    temperature: float | None
    purifier_pct: int | None
    purifier_speeds: tuple[int, ...]
    humidifier_on: bool | None
    humidifier_levels: tuple[str, ...]
    humidifier_level: str | None
    hour: int


@dataclass(frozen=True)
class AirPlan:
    """The checked answer of the model; it stays in force until the next look."""

    purifier_pct: int | None
    humidifier: bool | None
    humidifier_level: str | None
    recheck_min: int
    why: str


def parse_plan(text: str, f: AirFacts) -> AirPlan | None:
    """Return the model's answer checked against what the devices can do."""
    raw = parse_json_object(text)
    if raw is None:
        return None
    speed = _num(raw.get("purifier_pct"))
    purifier = (
        min(f.purifier_speeds, key=lambda s: abs(s - speed))
        if speed is not None and f.purifier_speeds
        else None
    )
    hum = raw.get("humidifier")
    humidifier = hum if isinstance(hum, bool) else None
    level = raw.get("humidifier_level")
    level = level if isinstance(level, str) and level in f.humidifier_levels else None
    rc = _num(raw.get("recheck_min"))
    recheck = (
        round(min(max(rc, RECHECK_MIN), RECHECK_MAX))
        if rc is not None
        else RECHECK_DEFAULT
    )
    why = str(raw.get("why") or "").strip()[:200]
    return AirPlan(purifier, humidifier, level, recheck, why)


class AirBrain:
    """Asks the model about the air, keeps the trend and the standing plan."""

    def __init__(self, router: Any, *, timeout_s: float = 35.0) -> None:
        """Nothing is asked until ``turn``."""
        self._router = router
        self._timeout = timeout_s
        self._history: deque[tuple[float, float | None, float | None]] = deque()
        self._next_at: float | None = None
        self._last_at: float | None = None
        self._last_pm: float | None = None
        self._last_hum: float | None = None
        self._ok_until: float | None = None
        self._busy = False
        self._order: tuple[float, AirFacts, AirPlan] | None = None
        self.plan: AirPlan | None = None
        self.last: dict[str, Any] = {}

    def observe(self, now: float, pm25: float | None, humidity: float | None) -> None:
        """Remember a reading (about once a minute)."""
        h = self._history
        if h and now - h[-1][0] < 50:  # noqa: PLR2004
            return
        h.append((now, pm25, humidity))
        while h and now - h[0][0] > HISTORY_S:
            h.popleft()

    def owns(self, now: float) -> bool:
        """Return whether the model decided recently enough to keep the wheel."""
        return (
            self.plan is not None
            and self._ok_until is not None
            and (now <= self._ok_until)
        )

    def _trend(self, now: float) -> str:
        pts: list[str] = []
        for back in TREND_POINTS:
            want = now - back * 60
            near = min(self._history, key=lambda r: abs(r[0] - want), default=None)
            if near is None or abs(near[0] - want) > 300:  # noqa: PLR2004
                continue
            pm = "?" if near[1] is None else f"{near[1]:g}"
            hum = "?" if near[2] is None else f"{near[2]:g}"
            pts.append(f"pre {back} min: PM2.5 {pm}, vlažnost {hum}")
        return "; ".join(pts) or "nema istorije"

    def _due(self, now: float, f: AirFacts) -> bool:
        if self._next_at is None or self._last_at is None:
            return True
        if now - self._last_at < MIN_GAP_S:
            return False
        if now >= self._next_at:
            return True
        pm, hum = self._last_pm, self._last_hum
        return (
            pm is not None and f.pm25 is not None and abs(f.pm25 - pm) >= PM_JUMP
        ) or (
            hum is not None
            and f.humidity is not None
            and abs(f.humidity - hum) >= HUMIDITY_JUMP
        )

    def messages(self, f: AirFacts, now: float) -> list[dict[str, str]]:
        """Return the question for the model."""

        def g(v: float | None, unit: str = "") -> str:
            return "?" if v is None else f"{v:g}{unit}"

        lines = [
            f"Sat: {f.hour}h.",
            f"PM2.5 u stanu: {g(f.pm25)} µg/m³, napolju: {g(f.outdoor_pm25)} µg/m³.",
            f"Vlažnost: {g(f.humidity, ' %')}. Temperatura: {g(f.temperature, ' °C')}.",
            (
                f"Prečišćivač radi na {g(f.purifier_pct, ' %')}; dozvoljene "
                f"brzine: {', '.join(str(s) for s in f.purifier_speeds)}."
            ),
            (
                f"Ovlaživač: {'radi' if f.humidifier_on else 'ugašen'}, nivo "
                f"{f.humidifier_level or '?'}; ponuđeni nivoi: "
                f"{', '.join(f.humidifier_levels) or 'nema'}."
            ),
            f"Kretanje: {self._trend(now)}.",
        ]
        if self._order is not None:
            at, f0, plan = self._order
            lines.append(
                f"Tvoja poslednja odluka pre {round((now - at) / 60)} min: "
                f"prečišćivač {plan.purifier_pct}, ovlaživač {plan.humidifier}, "
                f"nivo {plan.humidifier_level}; tada PM2.5 {g(f0.pm25)}, vlažnost "
                f"{g(f0.humidity)}, sada PM2.5 {g(f.pm25)}, vlažnost "
                f"{g(f.humidity)}. Razlog tada: {plan.why or '-'}."
            )
        else:
            lines.append("Još nisi ništa odlučio.")
        return [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": "\n".join(lines)
                + "\n\nOdgovori ODMAH samo JSON objektom, bez razmišljanja "
                "naglas i bez objašnjenja oko njega.",
            },
        ]

    async def turn(self, f: AirFacts, now: float) -> bool:
        """Ask the model when it is time; return whether the plan was refreshed."""
        if self._busy or not self._due(now, f):
            return False
        self._busy = True
        try:
            return await self._turn(f, now)
        finally:
            self._busy = False

    async def _turn(self, f: AirFacts, now: float) -> bool:
        self._last_at = now
        self._last_pm, self._last_hum = f.pm25, f.humidity
        routed, err = await ask_json(self._router, self.messages(f, now), self._timeout)
        plan = parse_plan(routed.result.text, f) if routed is not None else None
        if routed is None or plan is None:
            self._next_at = now + RETRY_S
            _LOGGER.warning("Air brain: the model did not answer (%s)", err)
            self.last = {"ok": False, "at": time.time(), "error": err}
            return False
        from .critic import critique  # noqa: PLC0415

        sane, why = await critique(
            self._router,
            facts=self.messages(f, now)[-1]["content"],
            decision=json.dumps(
                {
                    "purifier_pct": plan.purifier_pct,
                    "humidifier": plan.humidifier,
                    "humidifier_level": plan.humidifier_level,
                    "why": plan.why,
                },
                ensure_ascii=False,
            ),
            proposer=routed.model_key,
        )
        _grade(self._router, routed.model_key, good=sane is not False)
        if sane is False:
            self._next_at = now + RETRY_S
            _LOGGER.warning(
                "Air brain: the checker rejected %s's plan (%s)", routed.model_key, why
            )
            self.last = {
                "ok": False,
                "at": time.time(),
                "model": routed.model_key,
                "error": f"proveravač odbacio odluku: {why}",
            }
            return False
        self.plan = plan
        self._order = (now, f, plan)
        self._next_at = now + plan.recheck_min * 60
        self._ok_until = self._next_at + 2 * RETRY_S
        self.last = {
            "ok": True,
            "at": time.time(),
            "model": routed.model_key,
            "why": plan.why,
            "purifier_pct": plan.purifier_pct,
            "humidifier": plan.humidifier,
            "humidifier_level": plan.humidifier_level,
            "recheck_min": plan.recheck_min,
        }
        return True
