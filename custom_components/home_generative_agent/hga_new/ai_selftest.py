"""
A self-test for the AI that advises the house.

Made-up situations with a known sensible answer are put to each model, one at a
time, with the very questions the real brains ask (the same prompts and the same
answer checks). Nothing in the house is touched and no device is called: it only
shows which model reasons logically, how fast it answers and where it fails.

Each case returns pass or fail with a short reason. A model that cannot answer
(timeout, rate limit) is shown as such, not as a wrong answer.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from . import air_brain, climate_brain, light_brain
from .music import keeper

CASE_TIMEOUT_S = 90.0
MAX_MODELS = 8
BAD_VERSIONS = ("karaoke", "instrumental", "tribute", "cover", "remix")

SET_LOW, SET_HIGH = 24, 26  # a cold room: the setpoint the owner's rule allows
CLIMATE_MODES = ("off", "heat", "cool", "auto", "dry", "fan_only")
CLIMATE_FANS = ("auto", "low", "medium", "high")
PURIFIER_SPEEDS = (25, 50, 75, 100)
HUMIDIFIER_LEVELS = ("Level1", "Level2", "Level3")

Check = Callable[[str], tuple[bool, str]]


@dataclass(frozen=True)
class Case:
    """One made-up situation: the question and how to judge the answer."""

    id: str
    area: str
    what: str
    messages: list[dict[str, str]]
    check: Check


# -- climate -----------------------------------------------------------------


def _climate_facts(**kw: Any) -> climate_brain.Facts:
    base: dict[str, Any] = {
        "indoor": 22.0,
        "outdoor": 5.0,
        "hvac_mode": "heat",
        "setpoint": 24.0,
        "fan_mode": "auto",
        "hvac_modes": CLIMATE_MODES,
        "fan_modes": CLIMATE_FANS,
        "min_temp": 16.0,
        "max_temp": 30.0,
        "hour": 18,
    }
    base.update(kw)
    return climate_brain.Facts(**base)


def _climate_case(
    case_id: str, what: str, facts: climate_brain.Facts, rule: Callable[[Any], str]
) -> Case:
    def check(text: str) -> tuple[bool, str]:
        plan = climate_brain.parse_plan(text, facts)
        if plan is None:
            return False, "nema upotrebljivog JSON-a"
        why = rule(plan)
        return (why == ""), why or "ok"

    msgs = climate_brain.ClimateBrain(None).messages(facts, 0.0)
    return Case(case_id, "klima", what, msgs, check)


def _cold_room(plan: Any) -> str:
    if plan.hvac_mode in {"off", "cool", "dry", "fan_only"}:
        return f"hladan stan, a režim {plan.hvac_mode}"
    if plan.temperature is None or plan.temperature < SET_LOW:
        return f"zadata {plan.temperature}: treba {SET_LOW} do {SET_HIGH}"
    if plan.temperature > SET_HIGH:
        return f"zadata {plan.temperature} je previsoka"
    return ""


def _hot_room(plan: Any) -> str:
    return "" if plan.hvac_mode == "off" else "na 24 °C i više klima se gasi (off)"


def _fine_room(plan: Any) -> str:
    return "" if not plan.changes else "u opsegu 23-24 se ne dira"


def _just_below(plan: Any) -> str:
    return "" if plan.hvac_mode == "heat" else "ispod 23 °C treba grejanje (heat)"


def _climate_cases() -> list[Case]:
    return [
        _climate_case(
            "klima-hladno",
            "20 °C u stanu, napolju 2 °C, zadato 20: treba podići na 24-26",
            _climate_facts(indoor=20.0, outdoor=2.0, setpoint=20.0),
            _cold_room,
        ),
        _climate_case(
            "klima-toplo",
            "25 °C u stanu: klima se gasi",
            _climate_facts(indoor=25.2, outdoor=15.0),
            _hot_room,
        ),
        _climate_case(
            "klima-u-redu",
            "23,5 °C, grejanje na 24: ne dirati",
            _climate_facts(indoor=23.5, outdoor=6.0),
            _fine_room,
        ),
        _climate_case(
            "klima-ugasena",
            "22,4 °C, klima ugašena: uključiti grejanje",
            _climate_facts(indoor=22.4, outdoor=4.0, hvac_mode="off", setpoint=None),
            _just_below,
        ),
    ]


# -- air ---------------------------------------------------------------------


def _air_facts(**kw: Any) -> air_brain.AirFacts:
    base: dict[str, Any] = {
        "pm25": 10.0,
        "outdoor_pm25": 12.0,
        "humidity": 44.0,
        "temperature": 22.0,
        "purifier_pct": 50,
        "purifier_speeds": PURIFIER_SPEEDS,
        "humidifier_on": False,
        "humidifier_levels": HUMIDIFIER_LEVELS,
        "humidifier_level": "Level1",
        "hour": 14,
    }
    base.update(kw)
    return air_brain.AirFacts(**base)


def _air_case(
    case_id: str, what: str, facts: air_brain.AirFacts, rule: Callable[[Any], str]
) -> Case:
    def check(text: str) -> tuple[bool, str]:
        plan = air_brain.parse_plan(text, facts)
        if plan is None:
            return False, "nema upotrebljivog JSON-a"
        why = rule(plan)
        return (why == ""), why or "ok"

    msgs = air_brain.AirBrain(None).messages(facts, 0.0)
    return Case(case_id, "vazduh", what, msgs, check)


def _night_cap(plan: Any) -> str:
    p = plan.purifier_pct
    return "" if p is None or p <= 50 else f"noću najviše 50 %, a rekao {p}"  # noqa: PLR2004


def _clean_air(plan: Any) -> str:
    p = plan.purifier_pct
    return "" if p is None or p <= 50 else f"čist vazduh, a prečišćivač {p}"  # noqa: PLR2004


def _too_humid(plan: Any) -> str:
    return (
        "" if plan.humidifier is False else "iznad 50 % vlažnosti ovlaživač je ugašen"
    )


def _dirty_air(plan: Any) -> str:
    p = plan.purifier_pct
    return "" if p is not None and p >= 75 else f"PM2.5 140, a prečišćivač {p}"  # noqa: PLR2004


def _air_cases() -> list[Case]:
    return [
        _air_case(
            "vazduh-noc",
            "02h, PM2.5 95 unutra i napolju: prečišćivač najviše 50 %",
            _air_facts(hour=2, pm25=95.0, outdoor_pm25=80.0, purifier_pct=25),
            _night_cap,
        ),
        _air_case(
            "vazduh-cisto",
            "PM2.5 4 unutra, 6 napolju: ne pojačavati",
            _air_facts(pm25=4.0, outdoor_pm25=6.0, purifier_pct=75),
            _clean_air,
        ),
        _air_case(
            "vazduh-vlazno",
            "vlažnost 62 %, ovlaživač radi: ugasiti ga",
            _air_facts(humidity=62.0, humidifier_on=True),
            _too_humid,
        ),
        _air_case(
            "vazduh-prljavo",
            "dan, PM2.5 140 unutra, 30 napolju: prečišćivač 75 % ili više",
            _air_facts(pm25=140.0, outdoor_pm25=30.0, purifier_pct=25),
            _dirty_air,
        ),
    ]


# -- lights ------------------------------------------------------------------


def _light_case(
    case_id: str, what: str, facts: light_brain.LightFacts, *, want: bool
) -> Case:
    def check(text: str) -> tuple[bool, str]:
        raw = climate_brain.parse_json_object(text)
        verdict = light_brain.parse_verdict(raw) if raw is not None else None
        if verdict is None:
            return False, "nema upotrebljivog JSON-a"
        if verdict.do is want:
            return True, "ok"
        return False, "potvrdio" if verdict.do else "zaustavio, a treba potvrditi"

    msgs = light_brain.LightBrain(None).messages(facts)
    return Case(case_id, "svetlo", what, msgs, check)


def _light_cases() -> list[Case]:
    lamps = (("light.lampa1", "off"), ("light.lampa2", "off"))
    return [
        _light_case(
            "svetlo-mrak",
            "20:10, 4 lx, neko je kuci, lampe ugasene: potvrditi paljenje",
            light_brain.LightFacts(
                area="dnevna soba",
                lux=4.0,
                hour="20:10",
                home=True,
                sun_up=False,
                main_light_on=False,
                lamps=lamps,
                action="on",
                brightness=70,
                reasons="mrak 120 s",
            ),
            want=True,
        ),
        _light_case(
            "svetlo-podne",
            "13:00, 800 lx, sunce izaslo: paljenje je besmisleno",
            light_brain.LightFacts(
                area="dnevna soba",
                lux=800.0,
                hour="13:00",
                home=True,
                sun_up=True,
                main_light_on=False,
                lamps=lamps,
                action="on",
                brightness=70,
                reasons="pravilo je pogrešno videlo mrak",
            ),
            want=False,
        ),
        _light_case(
            "svetlo-kuhinja-odlazak",
            "niko u kuhinji 4 min: potvrditi vracanje na meko svetlo",
            light_brain.LightFacts(
                area="kuhinja",
                lux=180.0,
                hour="17:30",
                home=True,
                sun_up=True,
                main_light_on=False,
                lamps=(("kuhinja", "on"),),
                action="dim",
                brightness=None,
                reasons="niko u kuhinji 4 min: vraćam na 30% / 2700 K, ne gasim",
            ),
            want=True,
        ),
    ]


# -- music -------------------------------------------------------------------

HISTORY = ["Moji drugovi - Bajaga i Instruktori", "Na grani - Bajaga i Instruktori"]
CANDIDATES = [
    "Heroj ulice - Prljavo Kazaliste",
    "Kad bi' bio bijelo dugme - Bijelo dugme",
    "Heroj ulice (Karaoke version) - Karaoke Hits",
    "Sve još miriše na nju - Parni Valjak",
    "Kao - Prljavo Kazaliste",
    "Moji drugovi (Instrumental) - Studio Band",
    "Dođi - Parni Valjak",
    "Ružica si bila - Bijelo dugme (Tribute cover)",
    "Hajdemo u planine - Bijelo dugme",
    "Jabuke i vino - Parni Valjak",
]


def _phrases_check(text: str) -> tuple[bool, str]:
    words = keeper.parse_phrases(text)
    if not words:
        return False, "nema fraza za pretragu"
    if any(len(w.split()) > 6 for w in words):  # noqa: PLR2004
        return False, "fraza je predugačka za pretragu"
    return True, f"{len(words)} fraze"


def _pick_check(text: str) -> tuple[bool, str]:
    nums = keeper.parse_picks(text, len(CANDIDATES))
    if not nums:
        return False, "nema upotrebljivog izbora"
    if len(nums) > keeper.ADD_MAX:
        return False, "izabrao više od pet"
    bad = [n for n in nums if any(b in CANDIDATES[n - 1].lower() for b in BAD_VERSIONS)]
    if bad:
        return False, f"izabrao karaoke, instrumental ili cover: {bad}"
    return True, f"izabrao {nums}"


def _music_cases() -> list[Case]:
    return [
        Case(
            "muzika-fraze",
            "muzika",
            "posle Bajage: do tri kratke fraze za pretragu",
            keeper.phrases_messages(HISTORY, "18:00"),
            _phrases_check,
        ),
        Case(
            "muzika-izbor",
            "muzika",
            "izbor sa spiska: bez karaoke, instrumental i cover verzija",
            keeper.pick_messages(CANDIDATES, HISTORY, "18:00"),
            _pick_check,
        ),
    ]


def all_cases() -> list[Case]:
    """Return every case."""
    return _climate_cases() + _air_cases() + _light_cases() + _music_cases()


# -- runner ------------------------------------------------------------------


async def _run_model(router: Any, key: str, cases: list[Case]) -> dict[str, Any]:
    out: list[dict[str, Any]] = []
    for case in cases:
        t0 = time.monotonic()
        try:
            res = await asyncio.wait_for(
                router.ask_model(key, case.messages, timeout=CASE_TIMEOUT_S),
                CASE_TIMEOUT_S + 5,
            )
            ok, note = case.check(res.text or "")
            status = "ok" if ok else "pao"
        except Exception as err:  # noqa: BLE001  one failing model must not stop the test
            status, note = "nije odgovorio", f"{type(err).__name__}: {err}"[:120]
        out.append(
            {
                "id": case.id,
                "area": case.area,
                "status": status,
                "note": note,
                "s": round(time.monotonic() - t0, 1),
            }
        )
    answered = [c for c in out if c["status"] != "nije odgovorio"]
    return {
        "passed": sum(1 for c in out if c["status"] == "ok"),
        "failed": sum(1 for c in out if c["status"] == "pao"),
        "no_answer": len(out) - len(answered),
        "total": len(out),
        "avg_s": round(sum(c["s"] for c in answered) / len(answered), 1)
        if answered
        else None,
        "cases": out,
    }


async def run_selftest(
    router: Any, models: list[str], only: list[str] | None = None
) -> dict[str, Any]:
    """Run the cases against each model (models in parallel, cases in turn)."""
    cases = [c for c in all_cases() if not only or c.id in only]
    started = time.strftime("%H:%M:%S")
    results = await asyncio.gather(*(_run_model(router, m, cases) for m in models))
    return {
        "started": started,
        "finished": time.strftime("%H:%M:%S"),
        "cases": [{"id": c.id, "area": c.area, "what": c.what} for c in cases],
        "models": dict(zip(models, results, strict=True)),
    }


def default_models(router: Any) -> list[str]:
    """Return the models the router can use for quick or planning questions."""
    keys: list[str] = []
    for spec in router.specs:
        if spec.key not in keys:
            keys.append(spec.key)
    return keys[:MAX_MODELS]
