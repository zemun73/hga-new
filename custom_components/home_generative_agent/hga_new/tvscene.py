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
from typing import TYPE_CHECKING, Any

from .lightcmd import AGENT, BUDGET_POOL, GROUPS
from .orchestrator import BrainReply
from .tvapp import _plain, asks_for_tv_app
from .types import ToolCall, new_task_id

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.core import HomeAssistant

    from .gateway.gateway import ToolGateway

LAMP_PCT = 15
KITCHEN_PCT = 10  # only the brightness: the colour the bulbs have stays
MAIN_LIGHTS = ("light.glavno_svetlo_dnevna_soba",)
_BAD = {"unknown", "unavailable", "none", ""}
_LIVING = next(g for g in GROUPS if g[0] == "living")
_PICTURE = next(g for g in GROUPS if g[0] == "picture")
_KITCHEN = next(g for g in GROUPS if g[0] == "kitchen")

_WATCH = re.compile(
    r"\b(gledam|gledamo|gledacu|gledacemo|gledati|idemo da gledamo|"
    r"hocu da gledam|hocemo da gledamo)\b"
)
_THING = re.compile(r"\b(televizor\w*|televizij\w*|tv|film\w*|serij\w*|utakmic\w*)\b")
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

    def __init__(
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        stop_music: Callable[[], Awaitable[tuple[bool, str] | None]],
        kitchen: Callable[[], Any] | None = None,
    ) -> None:
        """Keep the handles."""
        self._hass = hass
        self._gateway = gateway
        self._stop_music = stop_music
        self._kitchen = kitchen or (lambda: None)

    def wants(self, text: str) -> bool:
        """Return whether the sentence is "gledam televizor" or like it."""
        return asks_for_tv_scene(text)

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

    async def run(self, text: str) -> BrainReply:  # noqa: ARG002
        """Do the scene and report exactly what happened."""
        said: list[str] = []
        failed: list[str] = []
        stopped = await self._stop_music()
        if stopped is not None:
            ok, msg = stopped
            (said if ok else failed).append(
                "muzika ugašena" if ok else f"muziku nisam uspeo da ugasim ({msg})"
            )
        task_id = new_task_id()
        lamps = self._live(_LIVING[2])
        if lamps:
            ok, msg = await self._light(
                task_id, lamps, "turn_on", {"brightness_pct": LAMP_PCT}
            )
            (said if ok else failed).append(
                f"lampe na {LAMP_PCT} posto" if ok else f"lampe nisu prošle ({msg})"
            )
        else:
            failed.append("lampe se ne javljaju")
        engine = self._kitchen()
        if engine is not None:
            engine.mark_command()  # our own change, not a hand on the switch
            engine.set_tv_mode(on=True)  # and the kitchen keeps the low look
        kitchen = self._live(_KITCHEN[2], only_on=True)
        if kitchen:
            ok, msg = await self._light(
                task_id, kitchen, "turn_on", {"brightness_pct": KITCHEN_PCT}
            )
            (said if ok else failed).append(
                f"kuhinja na {KITCHEN_PCT} posto"
                if ok
                else f"kuhinja nije prošla ({msg})"
            )
        pic = self._live(_PICTURE[2], only_on=True)
        if pic:
            ok, msg = await self._light(task_id, pic, "turn_off", {})
            (said if ok else failed).append(
                "svetlo slika ugašeno" if ok else f"svetlo slika nije prošlo ({msg})"
            )
        main = self._live(MAIN_LIGHTS, only_on=True)
        if main:
            ok, msg = await self._light(task_id, main, "turn_off", {})
            (said if ok else failed).append(
                "glavno svetlo ugašeno" if ok else f"glavno svetlo nije prošlo ({msg})"
            )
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
