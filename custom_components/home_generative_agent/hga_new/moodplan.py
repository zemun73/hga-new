"""
Asking an AI model to dress the house: what is sent, and how the answer is checked.

The model is the one that has the ideas: given a sentence ("napravi božićnu
atmosferu", "veče uz film", "kao u kafiću") and the lamps of the house with
what each can do, it decides colours, brightness and music. It never touches a
device. Its answer is a small JSON plan that is checked here, line by line,
against the lamps that were offered: an unknown lamp, a colour for a lamp that
has none or a number out of range is dropped or clamped, nothing else can get
through. What remains goes to the Tool Gateway like any other command.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

MAX_STEPS = 24
LAYOUT_MAX = 1800
HABITS_MAX = 8
KELVIN_MIN, KELVIN_MAX = 1800, 6500
_COLOR_MODES = frozenset({"hs", "xy", "rgb", "rgbw", "rgbww"})

SYSTEM = (
    "Ti si dizajner atmosfere u pametnoj kući. Dobijaš rečenicu osobe, listu "
    "svetala (soba, ime, šta svako može) i doba dana. Smisli atmosferu koja "
    "odgovara rečenici i vrati SAMO JSON, bez teksta oko njega:\n"
    '{"summary": "jedna kratka rečenica o tome šta si napravio",\n'
    ' "lights": [{"entity_id": "...", "on": true, "brightness_pct": 1-100,\n'
    '             "color": [nijansa 0-360, zasićenost 0-100], "kelvin": 1800-6500}],\n'
    ' "music": "šta da pusti, kratko (npr. božićne pesme) ili null"}\n'
    "Pravila: koristi samo ponuđene entity_id. 'color' samo za svetla koja "
    "mogu boju; 'kelvin' (bela boja) samo za ona koja ga mogu; svetla koja se "
    "samo pale i gase imaju samo on. Ne koristi treptanje ni brze promene, samo "
    "mirna, stalna svetla. Boje rasporedi smisleno po sobama i svetlima, svako "
    "svetlo može imati svoju. Svetla koja ne trebaju atmosferi ugasi ili "
    "izostavi. Ne diraj ništa osim ponuđenih svetala. Ako postoji "
    "'raspored_prostora', koristi ga: gde koje svetlo stoji i odakle se gleda, "
    "pa boje i jačinu rasporedi prostorno (pozadinsko svetlo, akcenat na slici, "
    "dubina prostora), ne nasumično. Dnevna soba i kuhinja su jedan prostor: "
    "svetla u kuhinji se u sceni ne gase, neka budu tiha (oko 30 %). "
    "Ako postoji 'navike_korisnika', to je ono što je korisnik sam ručno "
    "namestio; kad tražena scena to dozvoljava, drži se tih jačina i boja."
)


@dataclass(frozen=True)
class LampInfo:
    """One lamp as the model sees it."""

    entity_id: str
    area: str
    name: str
    state: str
    modes: frozenset[str]
    brightness_pct: int | None = None

    @property
    def colour(self) -> bool:
        """Return whether the lamp can show colours."""
        return bool(self.modes & _COLOR_MODES)

    @property
    def white(self) -> bool:
        """Return whether the lamp has an adjustable white tone."""
        return "color_temp" in self.modes or self.colour

    @property
    def dims(self) -> bool:
        """Return whether the lamp can be dimmed."""
        return bool(self.modes - {"onoff"})


@dataclass
class PlannedStep:
    """One checked call of the model's plan."""

    entity_id: str
    service: str
    data: dict[str, Any] = field(default_factory=dict)
    said: str = ""


@dataclass
class ModelPlan:
    """The checked plan: lamps, a music query and what the model said."""

    steps: list[PlannedStep]
    music: str | None
    summary: str
    dropped: int = 0


def describe(lamp: LampInfo) -> dict[str, Any]:
    """Return what the model is told about one lamp."""
    can = []
    if lamp.colour:
        can.append("boja")
    if lamp.white:
        can.append("bela boja (kelvin)")
    if lamp.dims:
        can.append("jačina")
    if not can:
        can.append("samo upali/ugasi")
    out: dict[str, Any] = {
        "entity_id": lamp.entity_id,
        "soba": lamp.area or "bez sobe",
        "ime": lamp.name,
        "sada": lamp.state,
        "moze": can,
    }
    if lamp.brightness_pct is not None:
        out["jacina_sada"] = lamp.brightness_pct
    return out


def build_messages(
    request: str,
    lamps: list[LampInfo],
    hour: int,
    layout: str = "",
    habits: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return the chat messages for the model."""
    part = (
        "noć"
        if hour >= 22 or hour < 6  # noqa: PLR2004
        else "veče"
        if hour >= 17  # noqa: PLR2004
        else "dan"
    )
    payload = {
        "rečenica": request[:300],
        "doba_dana": f"{part} ({hour}h)",
        "svetla": [describe(lamp) for lamp in lamps],
    }
    if layout:
        payload["raspored_prostora"] = layout[:LAYOUT_MAX]
    if habits:
        payload["navike_korisnika"] = [h[:140] for h in habits[:HABITS_MAX]]
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False)
            + "\n\nOdgovori ODMAH samo JSON objektom, bez razmišljanja "
            "naglas i bez objašnjenja oko njega.",
        },
    ]


def _json(text: str) -> dict[str, Any] | None:
    """Return the first JSON object in a model answer, or None."""
    text = re.sub(r",\s*([}\]])", r"\1", re.sub(r"```(?:json)?", "", text or ""))
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text, start)
        except ValueError:
            start = text.find("{", start + 1)
            continue
        if isinstance(obj, dict) and "lights" in obj:
            return obj
        start = text.find("{", start + 1)
    return None


def _num(value: Any, low: float, high: float) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return max(low, min(high, float(value)))


def _step_for(row: dict[str, Any], lamp: LampInfo) -> PlannedStep | None:
    """Return the checked call for one row of the plan, or None for no call."""
    if row.get("on") is False:
        if lamp.state != "on":
            return None
        return PlannedStep(lamp.entity_id, "turn_off", {}, f"{lamp.name} ugašeno")
    data: dict[str, Any] = {}
    pct = _num(row.get("brightness_pct"), 1, 100)
    if pct is not None and lamp.dims:
        data["brightness_pct"] = round(pct)
    colour = row.get("color")
    if lamp.colour and isinstance(colour, list) and len(colour) == 2:  # noqa: PLR2004
        hue, sat = _num(colour[0], 0, 360), _num(colour[1], 0, 100)
        if hue is not None and sat is not None:
            data["hs_color"] = [hue, sat]
    if "hs_color" not in data:
        kelvin = _num(row.get("kelvin"), KELVIN_MIN, KELVIN_MAX)
        if kelvin is not None and lamp.white:
            data["color_temp_kelvin"] = round(kelvin)
    return PlannedStep(lamp.entity_id, "turn_on", data, lamp.name)


def parse_plan(text: str, lamps: list[LampInfo]) -> ModelPlan | None:
    """Check a model answer against the offered lamps; None when it is unusable."""
    obj = _json(text)
    if obj is None or not isinstance(obj.get("lights"), list):
        return None
    by_id = {lamp.entity_id: lamp for lamp in lamps}
    steps: list[PlannedStep] = []
    seen: set[str] = set()
    dropped = 0
    for row in obj["lights"][:MAX_STEPS]:
        if not isinstance(row, dict) or row.get("entity_id") not in by_id:
            dropped += 1
            continue
        lamp = by_id[row["entity_id"]]
        if lamp.entity_id in seen:
            dropped += 1
            continue
        seen.add(lamp.entity_id)
        step = _step_for(row, lamp)
        if step is not None:
            steps.append(step)
    if not steps:
        return None
    music = obj.get("music")
    query = music.strip()[:80] if isinstance(music, str) and music.strip() else None
    if query and query.lower() in {"null", "none", "nema", "ne"}:
        query = None
    summary = obj.get("summary")
    return ModelPlan(
        steps,
        query,
        summary.strip()[:200] if isinstance(summary, str) else "",
        dropped,
    )
