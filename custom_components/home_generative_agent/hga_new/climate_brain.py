"""
The climate decided by an AI model, and checked by it afterwards.

The model gets the facts (temperature in the flat, temperature outside, what
the air conditioner is set to, how the room warmed or cooled since, what it was
told to do last time and what came of it) and decides: mode, setpoint, fan
speed and when to look again. Nothing here is a rule such as "below -5 do X":
the reasoning is the model's. What is fixed is only what the device can do
(the modes, the range and the fan speeds it reports) and the check of the
answer against that. Each look is one question; the follow-up ("is the room
getting warmer? then back to the automatic fan") is the next look, which sees
the earlier action and the rise since.

The caller sends the checked plan through the Tool Gateway. When the model does
not answer, the caller falls back to the earlier fixed rules.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import deque
from dataclasses import dataclass
from typing import Any

from .model_router import NoModelAvailableError, ProviderError
from .model_router.router import TaskProfile

_LOGGER = logging.getLogger(__name__)

RECHECK_MIN, RECHECK_MAX, RECHECK_DEFAULT = 10, 60, 20  # minutes
MIN_GAP_S = 900.0  # never ask more often than this
RETRY_S = 900.0  # after a failure
OUTDOOR_JUMP = 3.0  # °C: look again early
INDOOR_JUMP = 1.5
HISTORY_S = 3600.0  # a shorter history keeps each request small
ADVISOR_PREFER = ("iceman",)  # advisers ask the Iceman models first
COMFORT_LOW, COMFORT_HIGH = 23.0, 24.0  # the owner's rule, °C
TREND_POINTS = (0, 15, 30, 60)  # minutes back

SYSTEM = (
    "Ti upravljaš klimom (toplotnom pumpom) u stanu. Dobijaš činjenice: "
    "temperatura u stanu, temperatura napolju, šta je klima trenutno podešena "
    "(režim, zadata temperatura, brzina ventilatora), šta može (režimi, opseg, "
    "brzine), kretanje temperature u stanu poslednja 3 sata i šta si poslednji "
    "put naredio i šta se od tada desilo. Klima se vodi infracrvenim daljincem "
    "i NE javlja pravo stanje, zato je jedini dokaz da radi to da li temperatura "
    "u stanu raste. Presudna je temperatura u stanu. Razmišljaj logički: što je "
    "napolju hladnije, to je stanu teže da se zagreje, pa zadata temperatura i "
    "ventilator moraju biti viši dok se ne zagreje; kad se stan zagreje ili "
    "temperatura u stanu počne da raste, vrati ventilator na auto i ne troši "
    "više nego što treba; ako od tvoje poslednje naredbe nema porasta, a trebalo "
    "bi da ga bude, javi to u 'why' i po potrebi ponovi naredbu ('resend': true). "
    "PRAVILO VLASNIKA, važi uvek i jače je od svega ostalog: optimalna "
    "temperatura u stanu je između 23 i 24 °C. Kad temperatura u stanu dostigne "
    "24 °C ili više, klimu ugasi (hvac_mode off). Kad padne ispod 23 °C, uključi "
    "grejanje (heat) da se vrati u taj opseg; zadata temperatura ne treba da "
    "bude veća nego što je potrebno za to (24, a tek ako je jako hladno napolju "
    "i stan sporo raste, najviše 26). Dok je u opsegu od 23 do 24, ne diraj ako sve "
    "radi. "
    "Ako je sve u redu, ne menjaj ništa. Vrati SAMO JSON, bez teksta oko njega:\n"
    '{"hvac_mode": "heat"|"cool"|"off"|"auto"|"dry"|"fan_only"|null,\n'
    ' "temperature": ceo broj ili null,\n'
    ' "fan_mode": "auto"|"low"|"medium"|"high"|null,\n'
    ' "resend": true|false,\n'
    ' "recheck_min": 10-60 (za koliko minuta da te pitam ponovo),\n'
    ' "why": "jedna kratka rečenica na srpskom: šta si video i zašto"}\n'
    "null znači: ne diraj. Koristi samo ponuđene režime, brzine i opseg."
)


@dataclass(frozen=True)
class Facts:
    """What is known about the climate right now."""

    indoor: float
    outdoor: float
    hvac_mode: str
    setpoint: float | None
    fan_mode: str | None
    hvac_modes: tuple[str, ...]
    fan_modes: tuple[str, ...]
    min_temp: float
    max_temp: float
    hour: int
    humidity: float | None = None


@dataclass(frozen=True)
class Plan:
    """The checked answer of the model."""

    hvac_mode: str | None
    temperature: int | None
    fan_mode: str | None
    resend: bool
    recheck_min: int
    why: str

    @property
    def changes(self) -> bool:
        """Return whether anything is to be sent."""
        return any(
            v is not None for v in (self.hvac_mode, self.temperature, self.fan_mode)
        )


@dataclass
class Turn:
    """One look: idle (not time yet), a plan, or a failure."""

    kind: str  # idle | plan | failed
    plan: Plan | None = None
    model: str | None = None


def _num(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Return the first JSON object in ``text`` (models add words around it)."""
    decoder = json.JSONDecoder()
    text = re.sub(r",\s*([}\]])", r"\1", text or "")  # trailing commas
    start = text.find("{")
    while start != -1:
        try:
            raw, _ = decoder.raw_decode(text, start)
        except ValueError:
            start = text.find("{", start + 1)
            continue
        if isinstance(raw, dict):
            return raw
        start = text.find("{", start + 1)
    return None


def parse_plan(text: str, facts: Facts) -> Plan | None:
    """Return the model's answer checked against what the device can do."""
    raw = parse_json_object(text)
    if raw is None:
        return None
    mode = raw.get("hvac_mode")
    mode = mode if isinstance(mode, str) and mode in facts.hvac_modes else None
    temp = _num(raw.get("temperature"))
    temperature = (
        round(min(max(temp, facts.min_temp), facts.max_temp))
        if temp is not None and mode != "off"
        else None
    )
    fan = raw.get("fan_mode")
    fan = fan if isinstance(fan, str) and fan in facts.fan_modes else None
    rc = _num(raw.get("recheck_min"))
    recheck = (
        round(min(max(rc, RECHECK_MIN), RECHECK_MAX))
        if rc is not None
        else RECHECK_DEFAULT
    )
    why = str(raw.get("why") or "").strip()[:200]
    return Plan(mode, temperature, fan, raw.get("resend") is True, recheck, why)


def _grade(router: Any, key: str, *, good: bool) -> None:
    """Tell the router whether a model's answer was usable (if it keeps grades)."""
    grade = getattr(router, "grade", None)
    if callable(grade):
        grade(key, good=good)


async def ask_json(
    router: Any,
    messages: list[dict[str, str]],
    timeout: float,  # noqa: ASYNC109
    prefer: tuple[str, ...] = ADVISOR_PREFER,
    profiles: tuple[TaskProfile, ...] = (
        TaskProfile.FAST,
        TaskProfile.FAST,
        TaskProfile.PLAN,
    ),
) -> tuple[Any, str]:
    """Ask the quick models, then the planning one: (answer, error)."""
    errs: list[str] = []
    for profile in profiles:
        try:
            routed = await asyncio.wait_for(
                router.complete(
                    profile,
                    messages,
                    max_tokens=2500,
                    prefer=prefer,
                    accept=lambda text: parse_json_object(text) is not None,
                ),
                timeout,
            )
        except (TimeoutError, NoModelAvailableError, ProviderError) as e:
            errs.append(f"{profile}: {type(e).__name__}: {e}")
            continue
        text = routed.result.text or ""
        if parse_json_object(text) is not None:
            return routed, ""
        _grade(router, routed.model_key, good=False)
        snippet = " ".join(text.split())[:300]
        errs.append(f"{profile}: nema JSON od {routed.model_key}: {snippet!r}")
    return None, " | ".join(errs)[:400]


class ClimateBrain:
    """Asks the model, keeps the trend and the last order, paces the questions."""

    def __init__(self, router: Any, *, timeout_s: float = 35.0) -> None:
        """Nothing is asked until ``turn``."""
        self._router = router
        self._timeout = timeout_s
        self._history: deque[tuple[float, float, float]] = deque()
        self._next_at: float | None = None
        self._last_at: float | None = None
        self._last_indoor: float | None = None
        self._last_outdoor: float | None = None
        self._ok_until: float | None = None
        self._busy = False
        self._order: tuple[float, float, Plan, str] | None = None
        self.last: dict[str, Any] = {}

    # -- state -----------------------------------------------------------

    def observe(self, now: float, indoor: float, outdoor: float) -> None:
        """Remember a reading (about once a minute)."""
        h = self._history
        if h and now - h[-1][0] < 50:  # noqa: PLR2004
            return
        h.append((now, indoor, outdoor))
        while h and now - h[0][0] > HISTORY_S:
            h.popleft()

    def owns(self, now: float) -> bool:
        """Return whether the model decided recently enough to keep the wheel."""
        return self._ok_until is not None and now <= self._ok_until

    def record(self, now: float, indoor: float, plan: Plan, result: str) -> None:
        """Remember what was ordered, so the next look can judge the effect."""
        if plan.changes:
            self._order = (now, indoor, plan, result)

    def defer(self, now: float) -> None:
        """Ask again soon: the order could not be sent now."""
        self._next_at = now + MIN_GAP_S

    def _trend(self, now: float) -> str:
        pts: list[str] = []
        for back in TREND_POINTS:
            want = now - back * 60
            near = min(self._history, key=lambda r: abs(r[0] - want), default=None)
            if near is None or abs(near[0] - want) > 420:  # noqa: PLR2004
                continue
            pts.append(f"pre {back} min: unutra {near[1]:g}, napolju {near[2]:g}")
        return "; ".join(pts) or "nema istorije"

    def _due(self, now: float, f: Facts) -> bool:
        if self._next_at is None or self._last_at is None:
            return True
        if now - self._last_at < MIN_GAP_S:
            return False
        if now >= self._next_at:
            return True
        o, i = self._last_outdoor, self._last_indoor
        if i is not None and (
            (i >= COMFORT_LOW > f.indoor) or (i < COMFORT_HIGH <= f.indoor)
        ):
            return True  # the room just left the owner's 23-24 °C band
        return (o is not None and abs(f.outdoor - o) >= OUTDOOR_JUMP) or (
            i is not None and abs(f.indoor - i) >= INDOOR_JUMP
        )

    def messages(self, f: Facts, now: float) -> list[dict[str, str]]:
        """Return the question for the model."""
        lines = [
            f"Sat: {f.hour}h.",
            f"U stanu: {f.indoor:g} °C. Napolju: {f.outdoor:g} °C."
            + (f" Vlažnost: {f.humidity:g} %." if f.humidity is not None else ""),
            (
                f"Klima: režim {f.hvac_mode}, zadato "
                f"{'?' if f.setpoint is None else format(f.setpoint, 'g')} °C, "
                f"ventilator {f.fan_mode}."
            ),
            (
                f"Može: režimi {', '.join(f.hvac_modes)}; zadata od "
                f"{f.min_temp:g} do {f.max_temp:g} °C; ventilator "
                f"{', '.join(f.fan_modes)}."
            ),
            f"Kretanje: {self._trend(now)}.",
        ]
        if self._order is not None:
            at, ind0, plan, res = self._order
            sent = ", ".join(
                f"{k} {v}"
                for k, v in (
                    ("režim", plan.hvac_mode),
                    ("zadato", plan.temperature),
                    ("ventilator", plan.fan_mode),
                )
                if v is not None
            )
            lines.append(
                f"Tvoja poslednja naredba pre {round((now - at) / 60)} min: "
                f"{sent} (ishod: {res}); tada je u stanu bilo {ind0:g} °C, "
                f"sada {f.indoor:g} °C. Razlog tada: {plan.why or '-'}."
            )
        else:
            lines.append("Još nisi ništa naredio.")
        return [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": "\n".join(lines)
                + "\n\nOdgovori ODMAH samo JSON objektom, bez razmišljanja "
                "naglas i bez objašnjenja oko njega.",
            },
        ]

    async def _ask(self, messages: list[dict[str, str]]) -> tuple[Any, str]:
        """Ask the models (see ``ask_json``): (answer, error)."""
        return await ask_json(self._router, messages, self._timeout)

    async def turn(self, f: Facts, now: float) -> Turn:
        """Ask the model when it is time; otherwise stay idle."""
        if self._busy or not self._due(now, f):
            return Turn("idle")
        self._busy = True
        try:
            return await self._turn(f, now)
        finally:
            self._busy = False

    async def _turn(self, f: Facts, now: float) -> Turn:
        self._last_at = now
        self._last_indoor, self._last_outdoor = f.indoor, f.outdoor
        routed, err = await self._ask(self.messages(f, now))
        if routed is None:
            self._next_at = now + RETRY_S
            _LOGGER.warning("Climate brain: the model did not answer (%s)", err)
            self.last = {"ok": False, "at": now, "error": err}
            return Turn("failed")
        plan = parse_plan(routed.result.text, f)
        if plan is None:
            self._next_at = now + RETRY_S
            _LOGGER.warning(
                "Climate brain: unusable answer from %s: %.200s",
                routed.model_key,
                routed.result.text,
            )
            self.last = {
                "ok": False,
                "at": now,
                "model": routed.model_key,
                "error": "neupotrebljiv odgovor",
            }
            return Turn("failed", model=routed.model_key)
        if plan.changes:
            from .critic import critique  # noqa: PLC0415

            sane, why = await critique(
                self._router,
                facts=self.messages(f, now)[-1]["content"],
                decision=json.dumps(
                    {
                        "hvac_mode": plan.hvac_mode,
                        "temperature": plan.temperature,
                        "fan_mode": plan.fan_mode,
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
                    "Climate brain: the checker rejected %s's plan (%s)",
                    routed.model_key,
                    why,
                )
                self.last = {
                    "ok": False,
                    "at": now,
                    "model": routed.model_key,
                    "error": f"proveravač odbacio odluku: {why}",
                }
                return Turn("failed", model=routed.model_key)
        self._next_at = now + plan.recheck_min * 60
        self._ok_until = self._next_at + 2 * RETRY_S
        self.last = {
            "ok": True,
            "at": now,
            "model": routed.model_key,
            "why": plan.why,
            "hvac_mode": plan.hvac_mode,
            "temperature": plan.temperature,
            "fan_mode": plan.fan_mode,
            "recheck_min": plan.recheck_min,
        }
        return Turn("plan", plan, routed.model_key)
