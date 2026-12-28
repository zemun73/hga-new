"""
Room lamps judged by an AI model.

The fixed rules (dark / bright thresholds, quiet hours, hands off after a manual
switch, evening hold) still propose "on" or "off". Before the proposal is carried
out the model sees the whole situation (light level, time, who is home, which
lamps are on, what the rule wants and why) and answers: do it, do it with another
brightness, or not now. The model can only confirm, soften or veto: it never
switches a lamp the rules did not propose, so every hard limit stays in force.
When the model does not answer, the rule's own proposal is carried out.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from .climate_brain import ADVISOR_PREFER, _num, ask_json, parse_json_object

_LOGGER = logging.getLogger(__name__)

LABELS = {
    "on": "PALJENJE",
    "off": "GAŠENJE",
    "brighten": "POJAČAVANJE",
    "dim": "SMANJIVANJE",
}
_BACKGROUND: set[asyncio.Future[Any]] = set()
BACKGROUND_TIMEOUT_S = 40.0  # nobody waits for a background review
QUICK_S = 15.0  # at most this long: ask the fastest model, not the preferred one
MEMO_S = 600.0  # the same question is not asked again within 10 minutes
MIN_BRIGHTNESS = 10

SYSTEM = (
    "Ti odlučuješ o lampama u jednoj prostoriji. Pravilo je već predložilo da se "
    "lampe upale ili ugase. Dobijaš činjenice: osvetljenje u luksima, sat, da li "
    "je neko kod kuće, da li je sunce izašlo, da li gori glavno svetlo, koje su "
    "lampe upaljene, i šta pravilo predlaže i zašto. Razmišljaj logički: ako je "
    "pravilo u pravu, potvrdi; ako situacija govori drugačije (npr. kratkotrajan "
    "oblak ili senka, neko očigledno gleda TV u mraku, kasno je noću pa treba "
    "slabije svetlo), promeni jačinu ili reci da se sada ne radi ništa. Ne možeš "
    "da predložiš ništa što pravilo nije predložilo. "
    "Vrati SAMO JSON, bez teksta oko njega:\n"
    '{"do": true|false, "brightness": 10-100 ili null (samo za paljenje), '
    '"why": "jedna kratka rečenica na srpskom"}'
)


@dataclass(frozen=True)
class LightFacts:
    """What the model is shown."""

    area: str
    lux: float | None
    hour: str
    home: bool
    sun_up: bool
    main_light_on: bool
    lamps: tuple[tuple[str, str], ...]
    action: str  # on | off
    brightness: int | None
    reasons: str


@dataclass(frozen=True)
class LightVerdict:
    """The model's answer, checked."""

    do: bool
    brightness: int | None
    why: str


def parse_verdict(raw: dict[str, Any]) -> LightVerdict | None:
    """Validate the model's answer; ``None`` if it cannot be used."""
    do = raw.get("do")
    if not isinstance(do, bool):
        return None
    b = _num(raw.get("brightness"))
    brightness = None if b is None else round(min(max(b, MIN_BRIGHTNESS), 100))
    why = str(raw.get("why") or "").strip()[:200]
    return LightVerdict(do, brightness, why)


class LightBrain:
    """Asks the model about a proposal of the lamp rules."""

    def __init__(self, router: Any, *, timeout_s: float = 30.0) -> None:
        """Nothing is asked until ``review``."""
        self._router = router
        self._timeout = timeout_s
        self._memo: dict[tuple[str, str], tuple[float, LightVerdict]] = {}
        self._busy = False
        self.last: dict[str, Any] = {}

    def messages(self, f: LightFacts) -> list[dict[str, str]]:
        """Return the question for the model."""
        lamps = ", ".join(f"{e.split('.')[-1]}={s}" for e, s in f.lamps) or "nema"
        user = (
            f"Prostorija: {f.area}. Sat: {f.hour}. Svetlo: "
            f"{'?' if f.lux is None else f'{f.lux:g}'} lx. "
            f"Neko je kod kuće: {'da' if f.home else 'ne'}. "
            f"Sunce izašlo: {'da' if f.sun_up else 'ne'}. "
            f"Glavno svetlo gori: {'da' if f.main_light_on else 'ne'}.\n"
            f"Lampe: {lamps}.\n"
            f"Pravilo predlaže: {LABELS.get(f.action, f.action.upper())}"
            + (f" na {f.brightness} %" if f.brightness else "")
            + f" ({f.reasons}).\n"
            "Odgovori ODMAH samo JSON objektom, bez razmišljanja naglas."
        )
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ]

    async def review(
        self,
        f: LightFacts,
        now: float,
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> LightVerdict | None:
        """Return the model's verdict, or ``None`` (then the rule goes through)."""
        key = (f.area, f.action)
        limit = timeout or self._timeout
        memo = self._memo.get(key)
        if memo is not None and now - memo[0] < MEMO_S:
            return memo[1]
        if self._busy:
            return None
        self._busy = True
        try:
            try:
                routed, err = await asyncio.wait_for(
                    ask_json(
                        self._router,
                        self.messages(f),
                        limit,
                        # a fast answer is needed when someone waits for it
                        prefer=ADVISOR_PREFER if limit > QUICK_S else (),
                    ),
                    limit,
                )
            except TimeoutError:
                routed, err = None, f"model nije odgovorio za {limit:g} s"
            raw = parse_json_object(routed.result.text or "") if routed else None
            verdict = parse_verdict(raw) if raw is not None else None
            if verdict is None:
                self.last = {
                    "ok": False,
                    "area": f.area,
                    "why": err or "odgovor modela se ne može upotrebiti",
                }
                _LOGGER.warning("Light brain: %s", self.last["why"])
                return None
            self._memo[key] = (now, verdict)
            self.last = {
                "ok": True,
                "area": f.area,
                "model": routed.model_key if routed else None,
                "action": f.action,
                "do": verdict.do,
                "brightness": verdict.brightness,
                "why": verdict.why,
            }
            return verdict
        finally:
            self._busy = False


async def vet_plan(  # noqa: PLR0913
    brain: Any,
    plan: Any,
    *,
    area: str,
    lamps: tuple[tuple[str, str], ...],
    lux: float | None = None,
    home: bool = True,
    now: float,
    local_time: Any,
    instant: tuple[str, ...] = (),
) -> None:
    """Let the model confirm or stop a rule's plan (it never adds an action)."""
    facts = LightFacts(
        area=area,
        lux=lux,
        hour=f"{local_time:%H:%M}",
        home=home,
        sun_up=True,
        main_light_on=False,
        lamps=lamps,
        action=plan.action,
        brightness=None,
        reasons="; ".join(plan.reasons),
    )
    if plan.action in instant:
        # Someone just walked in: the light goes on at once. The model looks at it
        # in the background (its opinion is kept in ``brain.last``, not waited for).
        task = asyncio.ensure_future(brain.review(facts, now, BACKGROUND_TIMEOUT_S))
        _BACKGROUND.add(task)
        task.add_done_callback(_BACKGROUND.discard)
        plan.reasons.append("AI proverava u pozadini")
        return
    verdict = await brain.review(facts, now)
    if verdict is None:
        return
    if not verdict.do:
        plan.reasons.append(f"AI: ne sada ({verdict.why})")
        plan.action = "none"
        return
    plan.reasons.append(f"AI potvrdio ({verdict.why})")
