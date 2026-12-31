"""
Scenes: ICEMAN plans a lighting scene with a strong model, and can undo it.

Why this exists: a scene ("a calm warm light for reading") takes several steps
and some judgement. Doing it inside a voice turn made the weak or slow model
repeat one tool call until the turn ran out (seen on 2026-12-17). Here the
whole scene is planned in ONE request to the planning model (it may take a
while, so this runs in the background, not in a voice turn) and then executed
through the Tool Gateway: permission levels, protected entities, the hourly
budget and state verification all still apply.

Before anything changes, the lamps' state is saved, so "restore" puts every
lamp back exactly as it was (on or off, brightness, colour).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from .devices import dev
from .memory.semantic import fold
from .types import (
    AgentIdentity,
    ExecutionOutcome,
    PermissionLevel,
    TaskStatus,
    ToolCall,
    new_task_id,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from homeassistant.core import HomeAssistant

    from .gateway import ToolGateway
    from .iceman import IcemanAgent

LOGGER = logging.getLogger(__name__)

AGENT_ID = "iceman"
# Not lamps: device indicators, screens, status rings and the main-light
# relays (those stay under their own automations).
_SKIP_PARTS = ("indicator", "_screen", "status_ring", "glavno_svetlo_switch")
_MAX_LAMPS = 12
# The living room and the kitchen are one space (the four WiZ kitchen bulbs are
# exempted for ICEMAN in runtime.py). The picture light is part of the scene too:
# its own engine treats a change from outside as a manual one and steps aside.
DEFAULT_SCENE_LAMPS: tuple[str, ...] = (
    dev("light.lampa1"),
    dev("light.lampa2"),
    dev("light.lampa_3"),
    dev("light.radno_svetlo_kuhinja"),
    dev("light.glavno_svetlo_kuhinja"),
    dev("light.svetlo_slika"),
    dev("light.wiz_rgbw_tunable_fa41fc"),
    dev("light.wiz_rgbw_tunable_fd57a4"),
    dev("light.wiz_rgbw_tunable_fa593e"),
    dev("light.wiz_rgbw_tunable_fd54fe"),
)
_MAX_SNAPSHOT_AGE_S = 12 * 3600
SCENE_WITHIN_S = 45.0  # later than this the lights would change "by themselves"
_JUST_SAID_S = 90.0  # a scene this soon after a sentence is the answer to it
# what somebody who wants the lights changed for a mood says
_SCENE_WORDS = re.compile(
    r"\b(scen|atmosfer|ambijent|raspolozen|ugodjaj|ugodaj|svetl|osvetl|lamp|mrak|"
    r"film|serij|utakmic|bioskop|gleda|cita|horor|vecer|romant|zurk|opust|relaks|"
    r"odmor|spava|prigus|boj|toplo|movie|light|mood|watch|read|dinner|party|relax)"
)
_COLOR_ATTRS = ("brightness", "color_temp_kelvin", "hs_color")
_KELVIN_MODES = {"color_temp"}
_HS_MODES = {"hs", "rgb", "rgbw", "rgbww", "xy"}

SCENE_NOTES: dict[str, list[str]] = {
    "sr": [
        "Ovo je scena: sastavi ceo plan odjednom, sa jednim pozivom za svaku lampu.",
        "Koristi samo light.turn_on i light.turn_off, samo na ponuđenim lampama.",
        "Jačina (brightness) je od 1 do 255. Za mirnu atmosferu ostani ispod 120.",
        "Toplo svetlo: color_temp_kelvin oko 2200 do 2700, samo ako lampa to podržava.",
        "Nikada bljeskanje ni brzo treptanje. Samo stalna, mirna svetla.",
        "Samo svetla. Ne diraj muziku, klimu, prečišćivač ni bilo šta drugo.",
        "Lampu koja ne treba za scenu ostavi kako jeste ili je ugasi.",
        (
            "Svetlo slika (light.svetlo_slika) je samo uključi/isključi: za film, TV, "
            "horor, spavanje i mrak ga ugasi; pali ga samo za čitanje, večeru, "
            "opuštanje i društvo."
        ),
        (
            "Za film i TV drži kuhinjska svetla vrlo slaba (jačina ispod 30) ili ih "
            "ugasi, a radno svetlo u kuhinji ugasi."
        ),
    ],
    "en": [
        "This is a scene: plan everything at once, one call for each lamp.",
        "Use only light.turn_on and light.turn_off, only on the offered lamps.",
        "Brightness is 1 to 255. For a calm mood stay below 120.",
        "Warm light: color_temp_kelvin about 2200-2700, if the lamp supports it.",
        "Never flashing or quick blinking. Only steady, calm light.",
        "Lights only. Do not touch music, climate, the purifier or anything else.",
        "A lamp the scene does not need stays as it is, or goes off.",
        (
            "The picture light (light.svetlo_slika) is on/off only: turn it off for "
            "movies, TV, horror, sleep and darkness; on only for reading, dinner, "
            "relaxing and company."
        ),
        (
            "For movies and TV keep the kitchen lights very low (brightness below 30) "
            "or off, and the kitchen work light off."
        ),
    ],
}


def lamp_candidates(entity_ids: Iterable[str]) -> list[str]:
    """Return the real lamps among the lights (no indicators, screens, relays)."""
    out = sorted(
        {
            e
            for e in entity_ids
            if e.startswith("light.") and not any(p in e for p in _SKIP_PARTS)
        }
    )
    return out[:_MAX_LAMPS]


def snapshot_lamps(states: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Save how each lamp is now; ``states`` maps entity id to a State."""
    snap: dict[str, dict[str, Any]] = {}
    for eid, st in states.items():
        if st is None:
            continue
        attrs = st.attributes
        snap[eid] = {
            "state": st.state,
            "color_mode": attrs.get("color_mode"),
            **{k: attrs.get(k) for k in _COLOR_ATTRS if attrs.get(k) is not None},
        }
    return snap


def restore_calls(snap: Mapping[str, Mapping[str, Any]]) -> list[ToolCall]:
    """Return the calls that put every saved lamp back as it was."""
    calls: list[ToolCall] = []
    for eid, was in snap.items():
        if was.get("state") not in ("on", "off"):
            continue  # unavailable then: nothing to restore
        if was["state"] == "off":
            calls.append(ToolCall("light", "turn_off", [eid], reason="restore scene"))
            continue
        data: dict[str, Any] = {}
        if was.get("brightness") is not None:
            data["brightness"] = int(was["brightness"])
        mode = was.get("color_mode")
        if mode in _KELVIN_MODES and was.get("color_temp_kelvin"):
            data["color_temp_kelvin"] = int(was["color_temp_kelvin"])
        elif mode in _HS_MODES and was.get("hs_color"):
            data["hs_color"] = list(was["hs_color"])
        calls.append(ToolCall("light", "turn_on", [eid], data, reason="restore scene"))
    return calls


def asked_for_scene(said: tuple[str, float] | None, now: float) -> bool:
    """
    Return whether the sentence just heard can be a wish for a scene.

    ``said`` is the last sentence no rule owned and when (``time.monotonic``).
    A model that adds a scene to "upali televizor" does what nobody asked for.
    Without a fresh sentence (a button, an automation) the scene is allowed.
    """
    if said is None or now - said[1] > _JUST_SAID_S:
        return True
    return bool(_SCENE_WORDS.search(fold(said[0])))


def build_goal(request: str, lang: str) -> str:
    """Return the task ICEMAN gets for a scene request."""
    if lang == "en":
        return f"Create this lighting scene with the offered lamps: {request[:500]}"
    return f"Napravi ovu scenu svetla sa ponuđenim lampama: {request[:500]}"


@dataclass(slots=True)
class SceneSnapshot:
    """The lamps' state before the first scene, kept until restored."""

    taken_at: float
    states: dict[str, dict[str, Any]] = field(default_factory=dict)

    def expired(self, now: float) -> bool:
        """Return True when it is too old to restore sensibly."""
        return now - self.taken_at > _MAX_SNAPSHOT_AGE_S


class SceneManager:
    """Plan a scene through ICEMAN, remember the old state, restore on request."""

    def __init__(
        self, hass: HomeAssistant, agent: IcemanAgent, gateway: ToolGateway
    ) -> None:
        """Hold the agent that plans and the gateway that executes."""
        self._hass = hass
        self._agent = agent
        self._gateway = gateway
        self._snapshot: SceneSnapshot | None = None

    @property
    def has_snapshot(self) -> bool:
        """Return True when a restore is possible."""
        snap = self._snapshot
        return snap is not None and not snap.expired(time.time())

    async def async_apply(
        self, request: str, entity_ids: Iterable[str], language: str | None = None
    ) -> dict[str, Any]:
        """Plan and run a scene on the lamps; return what happened."""
        lamps = lamp_candidates(entity_ids)
        if not lamps:
            return {"status": "failed", "summary": "no lamps to use", "changed": []}
        now = time.time()
        if self._snapshot is None or self._snapshot.expired(now):
            self._snapshot = SceneSnapshot(
                now, snapshot_lamps({e: self._hass.states.get(e) for e in lamps})
            )
        from .iceman import IcemanTask  # noqa: PLC0415 - keeps this module light

        lang = language if language in SCENE_NOTES else "sr"
        task = IcemanTask(
            goal=build_goal(request, lang),
            entity_ids=lamps,
            granted=PermissionLevel.CONTROLLED_EXECUTION,
            notes=SCENE_NOTES[lang],
            language=cast("Any", lang) if language in SCENE_NOTES else None,
            within_s=SCENE_WITHIN_S,
        )
        res = await self._agent.async_run(task)
        changed = [
            e
            for call, r in res.results
            if r.outcome not in (ExecutionOutcome.FAILED, ExecutionOutcome.DENIED)
            for e in call.entity_ids
        ]
        if not res.results and res.status != TaskStatus.AWAITING_APPROVAL:
            # No call was even tried: nothing to restore. A run that tried some
            # calls keeps its snapshot, because a failed run may still have
            # switched a lamp (seen on 2026-12-17).
            self._snapshot = None
        return {
            "status": res.status.value,
            "summary": res.summary,
            "model": res.model_key,
            "changed": sorted(set(changed)),
            "can_restore": self.has_snapshot,
            "error": res.error,
        }

    async def async_restore(self) -> dict[str, Any]:
        """Put the lamps back as they were before the first scene."""
        snap = self._snapshot
        if snap is None or snap.expired(time.time()):
            self._snapshot = None
            return {"status": "failed", "summary": "nothing to restore"}
        ident = AgentIdentity(AGENT_ID, PermissionLevel.CONTROLLED_EXECUTION)
        task_id = new_task_id()
        failed: list[str] = []
        done: list[str] = []
        for call in restore_calls(snap.states):
            call.task_id = task_id
            res = await self._gateway.async_execute(ident, call)
            ok = res.ok
            (done if ok else failed).extend(call.entity_ids)
        if not failed:
            self._snapshot = None
        else:
            LOGGER.warning("HGA NEW scene restore failed for %s", failed)
        return {
            "status": "succeeded" if not failed else "failed",
            "restored": sorted(done),
            "failed": sorted(failed),
        }
