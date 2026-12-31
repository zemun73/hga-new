"""
Moods: "napravi božićnu atmosferu", "romantično veče", "žurka", "opuštanje".

The house dresses itself for a mood, without a model and without any lamp
named in the code. The brain reads every light of the house from the house
catalog (room, name, what the lamp can do) and decides by itself:

- a kitchen lamp that can show colours gets the mood's colours in turn;
- every other lamp that dims (or has a white tone) gets the mood's soft white;
- a lamp that only switches on and off is switched on when its room already has
  dimmable lamps (the picture light next to the living room lamps), and left
  alone when it is alone in its room (the hallway);
- the main and work lights go off, they spoil a mood;
- the mood's music starts through Music Assistant, unless the television is on.

The state of every lamp it touches is saved first, so "kraj atmosfere" gives it
all back and stops the music. Every change goes through the Tool Gateway
(permission levels, state verification, budget).
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from homeassistant.util import dt as dt_util

from .lightcmd import AGENT, BUDGET_POOL
from .memory.semantic import fold
from .model_router import NoModelAvailableError, ProviderError
from .model_router.router import TaskProfile
from .moodplan import LampInfo as Lamp
from .moodplan import build_messages, parse_plan
from .orchestrator import BrainReply
from .tv import find_tv
from .types import ToolCall, new_task_id

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.core import HomeAssistant

    from .catalog import EntityCatalog
    from .gateway.gateway import ToolGateway
    from .model_router import ModelRouter


@dataclass(frozen=True)
class Mood:
    """One mood: its colours, its soft white and its music."""

    key: str
    label: str
    stems: tuple[str, ...]
    palette: tuple[tuple[str, float, float], ...]
    colour_pct: int
    warm_pct: int
    warm_kelvin: int
    music: str


MOODS: tuple[Mood, ...] = (
    Mood(
        "bozic",
        "božićna atmosfera",
        ("bozic", "novogodis"),
        (("crveno", 0.0, 100.0), ("zeleno", 120.0, 100.0), ("zlatno", 38.0, 100.0)),
        50,
        35,
        2200,
        "pusti bozicne pesme",
    ),
    Mood(
        "romantika",
        "romantična atmosfera",
        ("romant", "veceru uz svec", "dejt"),
        (("rubin crveno", 355.0, 90.0), ("roze", 330.0, 75.0)),
        25,
        20,
        1800,
        "pusti romanticne pesme",
    ),
    Mood(
        "zurka",
        "žurka",
        ("zurk", "party", "proslav", "rodjendan"),
        (
            ("crveno", 0.0, 100.0),
            ("plavo", 240.0, 100.0),
            ("ljubicasto", 280.0, 100.0),
            ("zeleno", 120.0, 100.0),
            ("zuto", 55.0, 100.0),
        ),
        80,
        60,
        3500,
        "pusti pesme za zurku",
    ),
    Mood(
        "opustanje",
        "opuštanje",
        ("opusta", "relaks", "odmor", "mirn"),
        (("narandzasto", 28.0, 70.0), ("zlatno", 38.0, 60.0)),
        25,
        25,
        2200,
        "pusti opustajucu muziku",
    ),
)
MODEL_TIMEOUT_S = 15.0
HOLD_S = 6 * 3600
SNAPSHOT_MAX_S = 12 * 3600
_BAD = {"unknown", "unavailable", "none", ""}
_COLOR_MODES = {"hs", "xy", "rgb", "rgbw", "rgbww"}
_SCENE_KEYS = ("brightness_pct", "hs_color", "color_temp_kelvin")
_PLAIN_OFF = re.compile(r"glavn|radn")
_KITCHEN_AREA = re.compile(r"kuhinj")

_THING = re.compile(
    r"\b(atmosfer\w*|raspolozenj\w*|ugodjaj\w*|ugadjaj\w*|scen\w*|dekoracij\w*|"
    r"svetl\w*|osvetlj\w*|vece\w*|duh|zurk\w*|relaks\w*|opusta\w*)\b"
)
_END = re.compile(
    r"\b(kraj|zavrsi\w*|prekini\w*|ugasi\w*|iskljuci\w*|skini\w*|vrati\w*|dosta)\b"
)
_MOOD_WORD = re.compile(r"\b(atmosfer\w*|raspolozenj\w*)\b")
_QUESTION = re.compile(r"\b(da li|dal|jel|je li|koliko|zasto|sta|zar|ima li)\b")
_LAYOUT = re.compile(
    r"^##\s*PLAN\s+KU[ĆC]E[^\n]*\n(.*?)(?=^##\s|\Z)",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)
_SCENE_WORD = re.compile(r"\bscen\w*")
_MAKE = re.compile(
    r"\b(napravi\w*|postavi\w*|namesti\w*|smisli\w*|osmisli\w*|pripremi\w*|"
    r"uradi\w*|daj|hocu|zelim|treba mi|hajde)\b"
)
_TV_WORDS = re.compile(r"\b(televizor\w*|tv|gledam\w*|serij\w*)\b")


KITCHEN_SOFT_PCT = 30
KITCHEN_SOFT_KELVIN = 2700


def keep_kitchen_soft(steps: list[Any], lamps: list[Lamp]) -> list[Any]:
    """
    Return the plan with the kitchen bulbs never off: soft (30 %) in a scene.

    The living room and the kitchen are one space. A scene that switches the
    kitchen off leaves it dark until somebody walks in; the kitchen engine then
    brightens it to 60 % with somebody there and returns to this soft level.
    """
    soft: dict[str, Step] = {}
    for lamp in lamps:
        if (
            lamp.dims
            and _KITCHEN_AREA.search(fold(lamp.area))
            and not _PLAIN_OFF.search(fold(lamp.name))
        ):
            data: dict[str, Any] = {"brightness_pct": KITCHEN_SOFT_PCT}
            if lamp.white:
                data["color_temp_kelvin"] = KITCHEN_SOFT_KELVIN
            soft[lamp.entity_id] = Step(
                lamp.entity_id, "turn_on", data, f"{lamp.name} tiho"
            )
    out: list[Any] = []
    for step in steps:
        if step.entity_id in soft and step.service == "turn_off":
            out.append(soft.pop(step.entity_id))
        else:
            soft.pop(step.entity_id, None)  # the plan set it: that is its scene
            out.append(step)
    return out + list(soft.values())


def mood_of(text: str) -> Mood | None:
    """Return the mood a sentence names, or None."""
    t = fold(text)
    for mood in MOODS:
        if any(re.search(rf"\b{stem}", t) for stem in mood.stems):
            return mood
    return None


def asks_for_mood(text: str) -> bool:
    """Return whether the sentence asks for a mood (not a question about one)."""
    t = fold(text)
    if _QUESTION.search(t):
        return False
    return mood_of(t) is not None and bool(_THING.search(t))


def asks_for_unknown_mood(text: str) -> bool:
    """Return whether "atmosfera" is asked for with a mood the brain doesn't know."""
    t = fold(text)
    return (
        bool(_MOOD_WORD.search(t))
        and mood_of(t) is None
        and not _QUESTION.search(t)
        and not _END.search(t)
    )


def asks_for_scene(text: str) -> bool:
    """Return whether any scene is asked for ("napravi horor scenu")."""
    t = fold(text)
    return (
        bool(_SCENE_WORD.search(t))
        and bool(_MAKE.search(t))
        and not _QUESTION.search(t)
        and not _END.search(t)
        and not _TV_WORDS.search(t)
    )


def asks_to_end(text: str) -> bool:
    """Return whether the sentence ends a mood."""
    return bool(_END.search(fold(text)))


@dataclass
class Step:
    """One call the plan makes."""

    entity_id: str
    service: str
    data: dict[str, Any] = field(default_factory=dict)
    said: str = ""


def build_plan(lamps: list[Lamp], mood: Mood) -> list[Step]:
    """Return the calls that dress the given lamps for a mood."""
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
        elif lamp.colour and _KITCHEN_AREA.search(fold(lamp.area)):
            label, hue, sat = mood.palette[turn % len(mood.palette)]
            turn += 1
            steps.append(
                Step(
                    lamp.entity_id,
                    "turn_on",
                    {"hs_color": [hue, sat], "brightness_pct": mood.colour_pct},
                    f"{lamp.name} {label}",
                )
            )
        elif lamp.dims:
            data: dict[str, Any] = {"brightness_pct": mood.warm_pct}
            if lamp.modes & {"color_temp"}:
                data["color_temp_kelvin"] = mood.warm_kelvin
            elif lamp.colour:  # a colour lamp with no white tone: a warm hue
                data["hs_color"] = [30.0, 45.0]
            steps.append(Step(lamp.entity_id, "turn_on", data, f"{lamp.name} toplo"))
        elif lamp.area in rooms:
            steps.append(Step(lamp.entity_id, "turn_on", {}, f"{lamp.name} upaljeno"))
    return steps


class MoodAgent:
    """Dresses the house for a mood from the catalog, and undoes it."""

    def __init__(  # noqa: PLR0913
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        catalog: EntityCatalog,
        music: Callable[[str], Awaitable[tuple[bool, str] | None]],
        kitchen: Callable[[], Any] | None = None,
        router: ModelRouter | None = None,
        timeout_s: float = MODEL_TIMEOUT_S,
        habits: Callable[[], list[str]] | None = None,
    ) -> None:
        """Keep the handles; ``router`` is the AI that has the ideas."""
        self._habits = habits or (list)
        self._router = router
        self._timeout = timeout_s
        self._hass = hass
        self._gateway = gateway
        self._catalog = catalog
        self._music = music
        self._kitchen = kitchen or (lambda: None)
        self._before: dict[str, tuple[str, dict[str, Any]]] = {}
        self._at: float | None = None
        self._music_on = False

    def wants(self, text: str) -> bool:
        """Return whether the sentence asks for an atmosphere or ends the active one."""
        if asks_for_mood(text) or asks_for_unknown_mood(text) or asks_for_scene(text):
            return True
        t = fold(text)
        return bool(
            self._before
            and (_MOOD_WORD.search(t) or _SCENE_WORD.search(t))
            and asks_to_end(text)
        )

    def layout(self) -> str:
        """
        Return the "PLAN KUĆE" section of the assistant's prompt (where lamps stand).

        The owner writes it once in the integration's instructions; it is the
        single place that says how the rooms and lamps are laid out.
        """
        for entry in self._hass.config_entries.async_entries("home_generative_agent"):
            found = _LAYOUT.search(str(entry.options.get("prompt") or ""))
            if found:
                return found.group(1).strip()
        return ""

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
            b = st.attributes.get("brightness")
            pct = round(b * 100 / 255) if st.state == "on" and b is not None else None
            out.append(Lamp(item.entity_id, item.area, item.name, st.state, modes, pct))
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
        return await self._start(text, mood_of(text))

    async def _ask_model(self, text: str, lamps: list[Lamp]) -> tuple[Any, str] | None:
        """Ask the AI for a plan; return (checked plan, model key) or None."""
        if self._router is None:
            return None
        messages = build_messages(
            text, lamps, dt_util.now().hour, self.layout(), self._habits()
        )
        for profile in (TaskProfile.FAST, TaskProfile.FAST):
            try:
                routed = await asyncio.wait_for(
                    self._router.complete(
                        profile,
                        messages,
                        max_tokens=3000,
                        accept=lambda text: parse_plan(text, lamps) is not None,
                    ),
                    self._timeout,
                )
            except (TimeoutError, NoModelAvailableError, ProviderError):
                continue
            plan = parse_plan(routed.result.text, lamps)
            if plan is not None:
                return plan, routed.model_key
        return None

    def _tv_on(self) -> bool:
        tv = find_tv(self._hass)
        return tv is not None and tv.state == "on"

    async def _play(self, query: str | None) -> str | None:
        """Start the mood's music and say what happened (None: nothing to say)."""
        if not query:
            return None
        if self._tv_on():
            return "Televizor je upaljen, muziku nisam puštao."
        res = await self._music("pusti " + query)
        if res is None:
            return "Muzika nije dostupna."
        if res[0]:
            self._music_on = True
            return "Muzika: " + res[1]
        return "Muzika nije krenula: " + res[1]

    async def _decide(
        self, text: str, mood: Mood | None, lamps: list[Lamp]
    ) -> BrainReply | tuple[list[Any], str | None, str, str]:
        """Return (steps, music, title, how): the AI's plan, else the mood table."""
        asked = await self._ask_model(text, lamps)
        if asked is not None:
            plan, model = asked
            return (
                keep_kitchen_soft(plan.steps, lamps),
                plan.music,
                plan.summary or "Atmosfera",
                f" (smislio: {model})",
            )
        if mood is not None:
            return (
                build_plan(lamps, mood),
                mood.music.removeprefix("pusti "),
                mood.label.capitalize(),
                " (AI nije odgovorio, uradio sam standardnu verziju)",
            )
        names = ", ".join(m.label for m in MOODS)
        return BrainReply(
            handled=True,
            text=(
                "AI trenutno ne odgovara, a takvu atmosferu ne znam napamet. "
                f"Znam: {names}."
            ),
            ok=False,
            agent="moods",
        )

    async def _start(self, text: str, mood: Mood | None) -> BrainReply:
        lamps = self.lamps()
        decided = await self._decide(text, mood, lamps)
        if isinstance(decided, BrainReply):
            return decided
        steps, music_query, title, how = decided
        if not steps:
            return BrainReply(
                handled=True,
                text="Nemam svetla kojima mogu da napravim atmosferu.",
                ok=False,
                agent="moods",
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
        done: list[Step] = []
        for step in steps:
            ok, msg = await self._light(
                task_id,
                step.entity_id,
                step.service,
                step.data,
                title[:60],
            )
            if ok:
                done.append(step)
            (said if ok else failed).append(
                step.said if ok else f"{step.entity_id} ({msg})"
            )
        self._kitchen_follows_presence(engine, done)
        music = await self._play(music_query)
        parts = [f"{title}: " + ", ".join(said) + "." + how]
        if failed:
            parts.append("Nije prošlo: " + "; ".join(failed) + ".")
        if music:
            parts.append(music)
        return BrainReply(
            handled=True,
            text=" ".join(parts),
            ok=bool(said) and not failed,
            agent="moods",
            data={"said": said, "failed": failed},
        )

    def _kitchen_follows_presence(self, engine: Any, done: list[Step]) -> None:
        """Give the kitchen its mood scene: bright with somebody in, else the scene."""
        bulbs = set(getattr(engine, "bulbs", ()) or ())
        setter = getattr(engine, "set_mood_scene", None)
        if not bulbs or setter is None:
            return
        scene: dict[str, Any] | None = None
        for step in done:
            st = self._hass.states.get(step.entity_id)
            members = set(st.attributes.get("entity_id") or ()) if st else set()
            if step.entity_id in bulbs or members & bulbs:
                scene = {
                    "on": step.service != "turn_off",
                    "data": {k: v for k, v in step.data.items() if k in _SCENE_KEYS},
                }
        if scene is None:  # the mood left the kitchen as it is: that is its scene
            scene = self._scene_of(min(bulbs))
        if scene is not None:
            setter(scene)

    def _scene_of(self, eid: str) -> dict[str, Any] | None:
        """Return the look a bulb has now, as a scene."""
        st = self._hass.states.get(eid)
        if st is None or st.state in _BAD:
            return None
        if st.state == "off":
            return {"on": False, "data": {}}
        at = st.attributes
        data: dict[str, Any] = {}
        if at.get("brightness") is not None:
            data["brightness_pct"] = max(1, round(int(at["brightness"]) * 100 / 255))
        if at.get("color_mode") == "color_temp" and at.get("color_temp_kelvin"):
            data["color_temp_kelvin"] = int(at["color_temp_kelvin"])
        elif at.get("hs_color"):
            data["hs_color"] = list(at["hs_color"])
        return {"on": True, "data": data}

    async def _end(self) -> BrainReply:
        engine = self._kitchen()
        if engine is not None:
            engine.mark_command()
            engine.release_scene()
        if not self._before:
            return BrainReply(
                handled=True,
                text="Nijedna atmosfera nije bila upaljena.",
                ok=True,
                agent="moods",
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
                "Kraj atmosfere",
            )
            if not ok:
                failed.append(f"{eid} ({msg})")
        self._before = {}
        self._at = None
        stopped = ""
        if self._music_on:
            self._music_on = False
            await self._music("zaustavi muziku")
            stopped = " Muzika zaustavljena."
        out = "Svetla su kao pre atmosfere." + stopped
        if failed:
            out += " Nije prošlo: " + "; ".join(failed) + "."
        return BrainReply(
            handled=True,
            text=out,
            ok=not failed,
            agent="moods",
            data={"failed": failed},
        )
