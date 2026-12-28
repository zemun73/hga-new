"""
"Gledam televizor": the living room for watching, done at once, without a model.

The old way asked a cloud model to plan the lamps in the background and said
"done" before anything had happened; when the model was slow or failed, the
lights never changed. This does it directly: the music stops if it plays, the
living-room lamps go low, the picture light and the main light go off, and the
answer says what really happened, from what the Tool Gateway returned.
"""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Any

from .devices import dev
from .lightcmd import AGENT, BUDGET_POOL, GROUPS
from .orchestrator import BrainReply
from .tv import find_tv
from .tvapp import _plain, asks_for_tv_app
from .types import ToolCall, new_task_id

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.core import HomeAssistant

    from .gateway.gateway import ToolGateway

LAMP_PCT = 15
KITCHEN_PCT = 10  # only the brightness: the colour the bulbs have stays
PAUSE_PCT = 100  # the lamps while the film is paused
MAIN_LIGHTS = (dev("light.glavno_svetlo_dnevna_soba"),)
_BAD = {"unknown", "unavailable", "none", ""}
_LIVING = next(g for g in GROUPS if g[0] == "living")
_PICTURE = next(g for g in GROUPS if g[0] == "picture")
_KITCHEN = next(g for g in GROUPS if g[0] == "kitchen")

_WATCH = re.compile(
    r"\b(gledam|gledamo|gledacu|gledacemo|gledati|idemo da gledamo|"
    r"hocu da gledam|hocemo da gledamo)\b"
)
_THING = re.compile(r"\b(televizor\w*|televizij\w*|tv|film\w*|serij\w*|utakmic\w*)\b")
# "iskljuci scenu", "vrati scenu"; speech-to-text garbles the verb ("iskjordi")
_END = re.compile(r"\b(?:isk\w*|ugasi\w*|zavrsi\w*|prekini\w*|vrati\w*)\b.*\bscen\w*\b")
_PAUSE = re.compile(r"\b(pauza|pauziraj|pauziran\w*|zastani|stani|stop)\b")
_RESUME = re.compile(
    r"\b(nastavi|nastavljam|nastavljamo|nastavite|pusti|pustam|play|plej|dalje)\b"
)
_FILM_WORD = re.compile(r"\b(film\w*|serij\w*|utakmic\w*)\b")
_BARE_PLAY = re.compile(r"\b(play|plej)\b")
_NOT_FILM = re.compile(r"\b(muzik\w*|pesm\w*|radio|album\w*|netflix|youtube)\b")
_QUESTION = re.compile(r"\b(da li|dal|jel|je li|koliko|zasto|sta|zar|ima li)\b")


def asks_for_tv_scene(text: str) -> bool:
    """Return whether the sentence says the person is about to watch TV."""
    t = _plain(text)
    return (
        bool(_WATCH.search(t))
        and bool(_THING.search(t))
        and not _QUESTION.search(t)
        and not asks_for_tv_app(t)
    )


class TvSceneAgent:
    """Stops the music and dims the living room when the person watches TV."""

    def __init__(  # noqa: PLR0913
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        stop_music: Callable[[], Awaitable[tuple[bool, str] | None]],
        kitchen: Callable[[], Any] | None = None,
        music_states: Callable[[], set[str]] | None = None,
        tv_sound: Callable[[], Awaitable[float | None]] | None = None,
    ) -> None:
        """Keep the handles."""
        self._hass = hass
        self._gateway = gateway
        self._stop_music = stop_music
        self._kitchen = kitchen or (lambda: None)
        self._music_states = music_states or (lambda: set())  # noqa: PLW0108
        self._tv_sound = tv_sound
        self._before: dict[str, tuple[str, dict[str, Any]]] = {}
        self._paused_at: float | None = None

    def _pausing(self, t: str) -> bool:
        """Return whether the sentence pauses the film ("pauza", "pauziraj film")."""
        if not _PAUSE.search(t) or _NOT_FILM.search(t):
            return False
        tv = find_tv(self._hass)
        if tv is None or tv.state != "on":
            return False  # the set is off: "pauza" is something else (the music)
        if _THING.search(t):
            return True  # "pauziraj film": never the music
        # a bare "pauza" is the music's while a song plays (the set is muted)
        return "playing" not in self._music_states()

    def _resuming(self, t: str) -> bool:
        """Return whether the sentence says: the film goes on ("pusti film")."""
        if not _RESUME.search(t) or _NOT_FILM.search(t) or _QUESTION.search(t):
            return False
        tv = find_tv(self._hass)
        if tv is None or tv.state != "on":
            return False  # the set is off: "pusti ..." is something else
        if "playing" in self._music_states() and not _FILM_WORD.search(t):
            return False  # "pusti televizor" over music: the sound moves, no scene
        if _THING.search(t):
            return True
        # a bare "play" belongs to the music when it plays or waits paused
        return bool(_BARE_PLAY.search(t)) and not (
            self._music_states() & {"playing", "paused"}
        )

    def _ending(self, t: str) -> bool:
        """Return whether the sentence ends the television scene that is on."""
        return bool(_END.search(t)) and self._already_cinema()

    def wants(self, text: str) -> bool:
        """Return whether the sentence starts, pauses, resumes or ends the scene."""
        t = _plain(text)
        return (
            asks_for_tv_scene(text)
            or self._pausing(t)
            or self._resuming(t)
            or self._ending(t)
        )

    def _snapshot(self) -> dict[str, tuple[str, dict[str, Any]]]:
        """Remember how the lamps and the spots are now, to give it back later."""
        out: dict[str, tuple[str, dict[str, Any]]] = {}
        for eid in (*_LIVING[2], *_KITCHEN[2], *_PICTURE[2], *MAIN_LIGHTS):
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
                elif at.get("xy_color"):
                    data["xy_color"] = list(at["xy_color"])
            out[eid] = (st.state, data)
        return out

    def _already_cinema(self) -> bool:
        """Return whether the first lamp already has the cinema level."""
        for eid in _LIVING[2]:
            st = self._hass.states.get(eid)
            if st is not None and st.state == "on" and st.attributes.get("brightness"):
                pct = round(int(st.attributes["brightness"]) * 100 / 255)
                return abs(pct - LAMP_PCT) <= 1
        return False

    async def _tv_key(self, service: str) -> tuple[bool, str]:
        """Press play or pause on the set itself (the set reports no such state)."""
        tv = find_tv(self._hass)
        if tv is None:
            return False, "televizor se ne javlja"
        call = ToolCall(
            "media_player",
            service,
            [tv.entity_id],
            task_id=new_task_id(),
            reason="Gledam televizor: " + service,
            origin="voice-light",
            budget_pool=BUDGET_POOL,
        )
        res = await self._gateway.async_execute(AGENT, call)
        # the set never shows "paused", so a missing confirmation is not a failure
        sent = res.outcome.value in ("executed", "verified", "verification_failed")
        return sent, str(res.detail or res.outcome.value)

    async def _give_back(self, failed: list[str]) -> None:
        """Put the lights as they were before the television."""
        task_id = new_task_id()
        engine = self._kitchen()
        if engine is not None:
            engine.mark_command()  # our own change, not a hand on the switch
        said: list[str] = []
        if self._before:
            for eid, (state, data) in self._before.items():
                if self._hass.states.get(eid) is None:
                    continue
                await self._step(
                    task_id,
                    [eid],
                    "turn_off" if state == "off" else "turn_on",
                    data,
                    "",
                    f"{eid} nije prošlo",
                    said,
                    failed,
                )
        else:  # no memory of it (restart in the middle of the film)
            usual = (
                (_LIVING[2], {"brightness_pct": PAUSE_PCT}, "lampe nisu prošle"),
                (
                    _KITCHEN[2],
                    {"brightness_pct": 30, "color_temp_kelvin": 3200},
                    "kuhinja nije prošla",
                ),
                (_PICTURE[2], {}, "svetlo slika nije prošlo"),  # the evening light
            )
            for eids, data, label in usual:
                live = self._live(eids)
                if live:
                    await self._step(
                        task_id, live, "turn_on", data, "", label, said, failed
                    )
        if engine is not None:
            engine.set_tv_mode(on=False)  # the kitchen goes back to its usual rules

    async def _end(self) -> BrainReply:
        """End the scene: the lights come back, the television plays on."""
        failed: list[str] = []
        await self._give_back(failed)
        self._before = {}
        self._paused_at = None
        out = "Vratio sam svetla."
        if failed:
            out = "Nije sve vraćeno: " + "; ".join(failed) + "."
        return BrainReply(
            handled=True,
            text=out,
            agent="tv_scene",
            ok=not failed,
            data={"ended": True, "failed": failed},
        )

    async def _pause(self) -> BrainReply:
        """Pause: the film stops and the lights are as before the television."""
        failed: list[str] = []
        key = self._hass.async_create_task(self._tv_key("media_pause"))
        await self._give_back(failed)
        self._paused_at = time.monotonic()
        ok, msg = await key
        if not ok:
            failed.append(f"televizor nije primio pauzu ({msg})")
        out = "Pauza."
        if failed:
            out += " Nije prošlo: " + "; ".join(failed) + "."
        return BrainReply(
            handled=True,
            text=out,
            agent="tv_scene",
            ok=not failed,
            data={"paused": True, "failed": failed},
        )

    def _live(self, eids: tuple[str, ...], *, only_on: bool = False) -> list[str]:
        out = []
        for eid in eids:
            st = self._hass.states.get(eid)
            if st is None or st.state in _BAD:
                continue
            if only_on and st.state != "on":
                continue
            out.append(eid)
        return out

    async def _light(
        self, task_id: str, eids: list[str], service: str, data: dict[str, Any]
    ) -> tuple[bool, str]:
        call = ToolCall(
            "light",
            service,
            eids,
            data=data,
            task_id=task_id,
            reason="Gledam televizor",
            origin="voice-light",
            budget_pool=BUDGET_POOL,
        )
        res = await self._gateway.async_execute(AGENT, call)
        return bool(res.ok), str(res.detail or res.outcome.value)

    async def _step(  # noqa: PLR0913
        self,
        task_id: str,
        eids: list[str],
        service: str,
        data: dict[str, Any],
        done: str,
        failed_as: str,
        said: list[str],
        failed: list[str],
    ) -> None:
        """Do one light call and note what it said, or why it failed."""
        ok, msg = await self._light(task_id, eids, service, data)
        if ok:
            if done:
                said.append(done)
        else:
            failed.append(f"{failed_as} ({msg})")

    async def run(self, text: str) -> BrainReply:
        """Do the scene (or the pause) and report exactly what happened."""
        t = _plain(text)
        if self._ending(t):
            return await self._end()
        if self._pausing(t):
            return await self._pause()
        resume = self._resuming(t)
        was_paused = self._paused_at is not None
        if resume:
            self._paused_at = None
        return await self._scene(stop_music=not was_paused, play=resume)

    async def _sound(self, said: list[str], failed: list[str]) -> None:
        """Give the television its sound: a set muted before the film stays silent."""
        if self._tv_sound is None:
            return
        level = await self._tv_sound()
        if level is None:
            failed.append("televizor nije dobio ton")
        else:
            said.append(f"ton na televizoru ({round(level * 100)} posto)")

    async def _scene(  # noqa: PLR0912
        self, *, stop_music: bool, play: bool = False
    ) -> BrainReply:
        said: list[str] = []
        failed: list[str] = []
        key = self._hass.async_create_task(self._tv_key("media_play")) if play else None
        self._paused_at = None
        if stop_music and not self._already_cinema():
            self._before = self._snapshot()  # how it was before the television
        stopped = await self._stop_music() if stop_music else None
        if stopped is not None:
            ok, msg = stopped
            (said if ok else failed).append(
                "muzika ugašena" if ok else f"muziku nisam uspeo da ugasim ({msg})"
            )
        if stop_music or play:
            await self._sound(said, failed)
        task_id = new_task_id()
        lamps = self._live(_LIVING[2])
        if lamps:
            await self._step(
                task_id,
                lamps,
                "turn_on",
                {"brightness_pct": LAMP_PCT},
                f"lampe na {LAMP_PCT} posto",
                "lampe nisu prošle",
                said,
                failed,
            )
        else:
            failed.append("lampe se ne javljaju")
        engine = self._kitchen()
        if engine is not None:
            engine.mark_command()  # our own change, not a hand on the switch
            engine.set_tv_mode(on=True)  # and the kitchen keeps the low look
        dim = (
            (
                self._live(_KITCHEN[2], only_on=True),
                "turn_on",
                {"brightness_pct": KITCHEN_PCT},
                f"kuhinja na {KITCHEN_PCT} posto",
                "kuhinja nije prošla",
            ),
            (
                self._live(_PICTURE[2], only_on=True),
                "turn_off",
                {},
                "svetlo slika ugašeno",
                "svetlo slika nije prošlo",
            ),
            (
                self._live(MAIN_LIGHTS, only_on=True),
                "turn_off",
                {},
                "glavno svetlo ugašeno",
                "glavno svetlo nije prošlo",
            ),
        )
        for eids, service, data, done, failed_as in dim:
            if eids:
                await self._step(
                    task_id, eids, service, data, done, failed_as, said, failed
                )
        if key is not None:
            ok, msg = await key
            if not ok:
                failed.append(f"televizor nije primio play ({msg})")
            else:
                said.append("play")
        if not said:
            return BrainReply(
                handled=True,
                text="Nije prošlo: " + "; ".join(failed) + ".",
                agent="tv_scene",
                ok=False,
                data={"failed": failed},
            )
        out = "Prijatno gledanje."
        if failed:
            out += " Nije prošlo: " + "; ".join(failed) + "."
        return BrainReply(
            handled=True,
            text=out,
            agent="tv_scene",
            ok=not failed,
            data={"said": said, "failed": failed},
        )
