"""
"Božićna atmosfera": the house dresses itself for Christmas, without a model.

Nothing here names a lamp. The brain reads every light of the house from the
house catalog (room, name, what the lamp can do) and decides by itself:

- a lamp that can show colours gets red, green and gold in turn, at half power;
- a lamp that only dims (or has a white tone) gets a warm, low light;
- a lamp that only switches on and off is switched on when its room already has
  dimmable lamps (the picture light next to the living room lamps), and left
  alone when it is alone in its room (the hallway);
- the main and work lights go off, they spoil the mood;
- Christmas songs start through Music Assistant, unless the television is on.

The state of every lamp it touches is saved first, so "kraj božićne atmosfere"
gives it all back and stops the songs. Every change goes through the Tool
Gateway (permission levels, state verification, budget).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .lightcmd import AGENT, BUDGET_POOL
from .memory.semantic import fold
from .orchestrator import BrainReply
from .tv import find_tv
from .types import ToolCall, new_task_id

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.core import HomeAssistant

    from .catalog import EntityCatalog
    from .gateway.gateway import ToolGateway

PALETTE: tuple[tuple[str, float, float], ...] = (
    ("crveno", 0.0, 100.0),
    ("zeleno", 120.0, 100.0),
    ("zlatno", 38.0, 100.0),
)
COLOR_PCT = 50
WARM_PCT = 35
WARM_KELVIN = 2200
HOLD_S = 6 * 3600
SNAPSHOT_MAX_S = 12 * 3600
_BAD = {"unknown", "unavailable", "none", ""}
_COLOR_MODES = {"hs", "xy", "rgb", "rgbw", "rgbww"}
_PLAIN_OFF = re.compile(r"glavn|radn")

_XMAS = re.compile(r"\bbozic\w*")
_THING = re.compile(
    r"\b(atmosfer\w*|raspolozenj\w*|ugodjaj\w*|ugadjaj\w*|scen\w*|dekoracij\w*|"
    r"svetl\w*|osvetlj\w*|duh)\b"
)
_END = re.compile(
    r"\b(kraj|zavrsi\w*|prekini\w*|ugasi\w*|iskljuci\w*|skini\w*|vrati\w*|dosta)\b"
)
_QUESTION = re.compile(r"\b(da li|dal|jel|je li|koliko|zasto|sta|zar|ima li)\b")


def asks_for_christmas(text: str) -> bool:
    """Return whether the sentence asks for the Christmas mood (or its end)."""
    t = fold(text)
    return bool(_XMAS.search(t) and _THING.search(t) and not _QUESTION.search(t))


def asks_to_end(text: str) -> bool:
    """Return whether the sentence ends the Christmas mood."""
    return bool(_END.search(fold(text)))


@dataclass(frozen=True)
class Lamp:
    """What the brain knows about one lamp when it plans."""

    entity_id: str
    area: str
    name: str
    state: str
    modes: frozenset[str]

    @property
    def colour(self) -> bool:
        """Return whether the lamp can show colours."""
        return bool(self.modes & _COLOR_MODES)

    @property
    def dims(self) -> bool:
        """Return whether the lamp can be dimmed."""
        return bool(self.modes - {"onoff"})


@dataclass
class Step:
    """One call the plan makes."""

    entity_id: str
    service: str
    data: dict[str, Any] = field(default_factory=dict)
    said: str = ""


def build_plan(lamps: list[Lamp]) -> list[Step]:
    """Return the calls that dress the given lamps for Christmas."""
    live = [lamp for lamp in lamps if lamp.state not in _BAD]
    rooms = {
        lamp.area
        for lamp in live
        if lamp.area and lamp.dims and not _PLAIN_OFF.search(fold(lamp.name))
    }
    steps: list[Step] = []
    turn = 0
    for lamp in sorted(live, key=lambda x: (x.area, x.entity_id)):
        if _PLAIN_OFF.search(fold(lamp.name)):
            if lamp.state == "on":
                steps.append(
                    Step(lamp.entity_id, "turn_off", {}, f"{lamp.name} ugašeno")
                )
        elif lamp.colour:
            label, hue, sat = PALETTE[turn % len(PALETTE)]
            turn += 1
            steps.append(
                Step(
                    lamp.entity_id,
                    "turn_on",
                    {"hs_color": [hue, sat], "brightness_pct": COLOR_PCT},
                    f"{lamp.name} {label}",
                )
            )
        elif lamp.dims:
            data: dict[str, Any] = {"brightness_pct": WARM_PCT}
            if lamp.modes & {"color_temp"}:
                data["color_temp_kelvin"] = WARM_KELVIN
            steps.append(Step(lamp.entity_id, "turn_on", data, f"{lamp.name} toplo"))
        elif lamp.area in rooms:
            steps.append(Step(lamp.entity_id, "turn_on", {}, f"{lamp.name} upaljeno"))
    return steps


class ChristmasAgent:
    """Dresses the house for Christmas from the catalog, and undoes it."""

    def __init__(
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        catalog: EntityCatalog,
        music: Callable[[str], Awaitable[tuple[bool, str] | None]],
        kitchen: Callable[[], Any] | None = None,
    ) -> None:
        """Keep the handles."""
        self._hass = hass
        self._gateway = gateway
        self._catalog = catalog
        self._music = music
        self._kitchen = kitchen or (lambda: None)
        self._before: dict[str, tuple[str, dict[str, Any]]] = {}
        self._at: float | None = None
        self._songs = False

    def wants(self, text: str) -> bool:
        """Return whether the sentence is about the Christmas mood."""
        return asks_for_christmas(text)

    def lamps(self) -> list[Lamp]:
        """Return every light of the house with what it can do."""
        out = []
        for item in self._catalog.items(fresh=True):
            if item.domain != "light":
                continue
            st = self._hass.states.get(item.entity_id)
            if st is None:
                continue
            modes = frozenset(st.attributes.get("supported_color_modes") or ())
            out.append(Lamp(item.entity_id, item.area, item.name, st.state, modes))
        return out

    def _snapshot(self, eids: list[str]) -> dict[str, tuple[str, dict[str, Any]]]:
        out: dict[str, tuple[str, dict[str, Any]]] = {}
        for eid in eids:
            st = self._hass.states.get(eid)
            if st is None or st.state in _BAD:
                continue
            data: dict[str, Any] = {}
            if st.state == "on":
                at = st.attributes
                if at.get("brightness") is not None:
                    data["brightness"] = int(at["brightness"])
                if at.get("color_mode") == "color_temp" and at.get("color_temp_kelvin"):
                    data["color_temp_kelvin"] = int(at["color_temp_kelvin"])
                elif at.get("hs_color"):
                    data["hs_color"] = list(at["hs_color"])
            out[eid] = (st.state, data)
        return out

    async def _light(
        self, task_id: str, eid: str, service: str, data: dict[str, Any], why: str
    ) -> tuple[bool, str]:
        res = await self._gateway.async_execute(
            AGENT,
            ToolCall(
                "light",
                service,
                [eid],
                data=data,
                task_id=task_id,
                reason=why,
                origin="voice-light",
                budget_pool=BUDGET_POOL,
            ),
        )
        return bool(res.ok), str(res.detail or res.outcome.value)

    async def run(self, text: str) -> BrainReply:
        """Dress the house, or give it back."""
        if asks_to_end(text):
            return await self._end()
        return await self._start()

    def _tv_on(self) -> bool:
        tv = find_tv(self._hass)
        return tv is not None and tv.state == "on"

    async def _start(self) -> BrainReply:
        steps = build_plan(self.lamps())
        if not steps:
            return BrainReply(
                handled=True,
                text="Nemam svetla kojima mogu da napravim atmosferu.",
                ok=False,
                agent="christmas",
            )
        now = time.time()
        if self._at is None or now - self._at > SNAPSHOT_MAX_S or not self._before:
            self._before = self._snapshot([s.entity_id for s in steps])
        self._at = now
        engine = self._kitchen()
        if engine is not None:
            engine.mark_command()
            engine.hold_scene(HOLD_S)  # the kitchen rules wait, the colours stay
        task_id = new_task_id()
        said: list[str] = []
        failed: list[str] = []
        for step in steps:
            ok, msg = await self._light(
                task_id, step.entity_id, step.service, step.data, "Božićna atmosfera"
            )
            (said if ok else failed).append(
                step.said if ok else f"{step.entity_id} ({msg})"
            )
        music = None
        if self._tv_on():
            music = "Televizor je upaljen, pesme nisam puštao."
        else:
            res = await self._music("pusti bozicne pesme")
            if res is None:
                music = "Muzika nije dostupna."
            elif res[0]:
                self._songs = True
                music = "Pesme: " + res[1]
            else:
                music = "Pesme nisu krenule: " + res[1]
        parts = ["Božićna atmosfera: " + ", ".join(said) + "."]
        if failed:
            parts.append("Nije prošlo: " + "; ".join(failed) + ".")
        if music:
            parts.append(music)
        return BrainReply(
            handled=True,
            text=" ".join(parts),
            ok=bool(said) and not failed,
            agent="christmas",
            data={"said": said, "failed": failed},
        )

    async def _end(self) -> BrainReply:
        engine = self._kitchen()
        if engine is not None:
            engine.mark_command()
            engine.release_scene()
        if not self._before:
            return BrainReply(
                handled=True,
                text="Božićna atmosfera nije bila upaljena.",
                ok=True,
                agent="christmas",
            )
        task_id = new_task_id()
        failed: list[str] = []
        for eid, (state, data) in self._before.items():
            if self._hass.states.get(eid) is None:
                continue
            ok, msg = await self._light(
                task_id,
                eid,
                "turn_off" if state == "off" else "turn_on",
                data,
                "Kraj božićne atmosfere",
            )
            if not ok:
                failed.append(f"{eid} ({msg})")
        self._before = {}
        self._at = None
        stopped = ""
        if self._songs:
            self._songs = False
            await self._music("zaustavi muziku")
            stopped = " Pesme zaustavljene."
        out = "Svetla su kao pre božićne atmosfere." + stopped
        if failed:
            out += " Nije prošlo: " + "; ".join(failed) + "."
        return BrainReply(
            handled=True,
            text=out,
            ok=not failed,
            agent="christmas",
            data={"failed": failed},
        )
