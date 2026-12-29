"""
Let Nano look after the TV and the music, behind its own switch.

The amplifier is never touched: the owner's automation switches it with the
streamer. Nobody home means a question on the phone, not an action.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

from homeassistant.core import Event, callback
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from ..home import still_home  # noqa: TID252
from ..types import (  # noqa: TID252
    AgentIdentity,
    PermissionLevel,
    ToolCall,
    new_task_id,
)
from .act import allowed, capabilities, decode, encode
from .shadow import time_word
from .watch import ask_line

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import CALLBACK_TYPE, HomeAssistant

LOGGER = logging.getLogger(__name__)
AGENT = AgentIdentity("nano_media", PermissionLevel.CONTROLLED_EXECUTION)
SWITCH = "input_boolean.hga_nano_vodi_tv_i_pojacalo"
SLEEP = "input_boolean.sleep_mode"
AWAY = "input_boolean.rezim_odsustva"
PERSON = "person.home_assistant"
# The living room has no presence sensor: somebody home who is in neither of the
# rooms that have one is taken to be in it.
ELSEWHERE = (
    "binary_sensor.senzor_prisutnosti_kuhinja_occupancy",
    "binary_sensor.senzor_prisutnosti_occupancy",  # the hallway
)
DEVICES = {
    "media_player.samsung_tv_smart": ("video", "TV", 0.25, 0.20),
    # the big amplifier: 14 % is fine for the owner at night, more is not
    "media_player.dnevna_soba_kembridz_strimer": ("music", "Muzika", 0.145, 0.14),
}
PHONES = ("mobile_app_dusans_iphone", "mobile_app_24_ultra")
OFF_ACTION, KEEP_ACTION = "HGA_NANO_MEDIA_OFF", "HGA_NANO_MEDIA_KEEP"
HOLD_S = 1800.0  # a hand on the device means Nano waits this long
FLAP_S = 60.0  # the TV integration often says "off" for a moment
OWN_S = 90.0  # a change this soon after Nano's own call is Nano's
PER_HOUR = 6
QUIET_VOL = 0.10
_STATES = {"playing": "playing", "buffering": "playing", "paused": "paused",
           "on": "on", "idle": "on", "off": "off", "standby": "off"}  # fmt: skip


def volume_word(level: float, loud: float) -> str:
    """Name a 0-1 volume the way the model learned it."""
    if level <= QUIET_VOL:
        return "low"
    return "high" if level > loud else "mid"


class NanoMedia:
    """Ask Nano about the TV and the streamer, and carry out what is safe."""

    def __init__(self, hass: HomeAssistant, runtime: Any, memory: Any) -> None:
        """Start with nothing known about either device."""
        self._hass = hass
        self._rt = runtime
        self._memory = memory
        self._last: dict[str, tuple[str, float | None]] = {}
        self._user: dict[str, float] = {}
        self._own: dict[str, float] = {}
        self._paused: set[str] = set()
        # players the owner turned up: left loud until they are switched off
        self._raised: set[str] = set()
        self._loaded = False
        self._asked: set[str] = set()
        # hears each decision (entity, line, command): the corrections journal
        self.watch: Callable[[str, str, str], None] | None = None
        self._line: dict[str, str] = {}
        self._acts: list[float] = []
        self.journal: list[dict[str, Any]] = []
        self._store: Store = Store(hass, 1, "home_generative_agent.hga_new_nano_media")

    def async_listen(self) -> CALLBACK_TYPE:
        """Hear the answer to a question sent to the phone."""
        return self._hass.bus.async_listen(
            "mobile_app_notification_action", self._on_answer
        )

    @callback
    def _on_answer(self, event: Event) -> None:
        action, _, entity = str(event.data.get("action", "")).partition(":")
        if action == OFF_ACTION and entity in self._asked:
            self._hass.async_create_task(
                self._call(entity, "turn_off", {}, "korisnik: ugasi")
            )

    def _is(self, entity: str, state: str) -> bool:
        st = self._hass.states.get(entity)
        return st is not None and st.state == state

    async def _call(
        self, entity: str, service: str, data: dict[str, Any], reason: str
    ) -> str:
        self._own[entity] = time.time()
        res = await self._rt.gateway.async_execute(
            AGENT,
            ToolCall(
                "media_player",
                service,
                [entity],
                data=data,
                task_id=new_task_id(),
                reason=f"Nano: {reason}",
            ),
        )
        LOGGER.info("Nano %s %s: %s", service, entity, res.outcome.value)
        return res.outcome.value

    async def _ask_owner(self, entity: str, name: str) -> None:
        for phone in PHONES:
            await self._rt.gateway.async_execute(
                AGENT,
                ToolCall(
                    "notify",
                    phone,
                    [],
                    data={
                        "title": "Nano",
                        "message": f"Niko nije kod kuće, a {name} radi. Da ugasim?",
                        "data": {
                            "tag": f"hga_nano_{entity}",
                            "actions": [
                                {
                                    "action": f"{OFF_ACTION}:{entity}",
                                    "title": "Ugasi",
                                },
                                {
                                    "action": f"{KEEP_ACTION}:{entity}",
                                    "title": "Ostavi",
                                },
                            ],
                        },
                    },
                    task_id=new_task_id(),
                    reason="Nano pita: niko nije kod kuće",
                ),
            )

    def _device(
        self, entity: str, what: str, loud: float, *, gone: bool
    ) -> dict[str, Any] | None:
        """Describe one player as it is now, or None if it cannot be read."""
        st = self._hass.states.get(entity)
        state = _STATES.get(st.state) if st is not None else None
        if st is None or state is None:
            return None
        if what == "video" and state == "off":
            off_for = (dt_util.utcnow() - st.last_changed).total_seconds()
            if off_for < FLAP_S:
                return None  # not believed yet, and not somebody's hand either
        if what == "video" and state == "on":
            state = "playing"  # a TV that is on is showing something
        now = time.time()
        level = st.attributes.get("volume_level")
        seen = (state, level)
        before = self._last.get(entity)
        self._last[entity] = seen
        if before and before != seen and now - self._own.get(entity, 0.0) > OWN_S:
            self._user[entity] = now
            self._paused.discard(entity)
            if level is not None and before[1] is not None and level > before[1]:
                self._raised.add(entity)
                self._save()
        if state == "off" and entity in self._raised:
            self._raised.discard(entity)
            self._save()
        hour = dt_util.now().hour
        sun = self._is("sun.sun", "above_horizon")
        device: dict[str, Any] = {
            "kind": "media",
            "caps": list(capabilities("media_player", dict(st.attributes))),
            "state": state,
            "what": what,
            "home": int(not gone),
            "time": time_word(hour, sun_up=sun),
        }
        if state != "off" and level is not None:
            device["vol"] = volume_word(float(level), loud)
        if not gone:
            device["room"] = int(not any(self._is(e, "on") for e in ELSEWHERE))
            if now - self._user.get(entity, 0.0) < HOLD_S:
                device["hold"] = 1
        if self._is(SLEEP, "on"):
            device["sleep"] = 1
        if state == "paused" and entity in self._paused:
            device["by"] = "nano"
        return device

    def _nobody(self, *, quiet: bool) -> bool:
        """
        Whether the home is empty.

        ``quiet`` is the lamps' check, which is also True while the phone says
        home (it only says a lamp may go off), so it counts only once the phone
        has left.
        """
        person = self._hass.states.get(PERSON)
        left = person is not None and not still_home(person)
        return self._is(AWAY, "on") or (left and quiet)

    def _save(self) -> None:
        self._store.async_delay_save(
            lambda: {"journal": self.journal, "raised": sorted(self._raised)}, 5
        )

    async def _load(self) -> None:
        """Remember across a restart what the owner turned up."""
        data = await self._store.async_load()
        if isinstance(data, dict):
            self.journal = list(data.get("journal") or [])
            self._raised.update(data.get("raised") or [])
        self._loaded = True

    async def tick(self, *, gone: bool) -> None:
        """Look at both players; ask Nano only about what changed."""
        if not self._is(SWITCH, "on"):
            self._line.clear()
            return
        if not self._loaded:
            await self._load()
        gone = self._nobody(quiet=gone)
        for entity, (what, name, loud, target) in DEVICES.items():
            device = self._device(entity, what, loud, gone=gone)
            if device is None:
                continue
            if not gone or device["state"] == "off":
                self._asked.discard(entity)
            line = encode(device)
            if self._line.get(entity) == line:
                continue
            try:
                text = await ask_line(self._hass, line)
            except (OSError, ValueError) as err:
                LOGGER.debug("Nano did not answer: %s", err)
                return
            self._line[entity] = line
            answer = decode(text, "media", tuple(device["caps"]))
            if answer is None or not allowed(device, answer[0]):
                continue
            if self.watch is not None:
                self.watch(entity, line, text.strip())
            result = await self._carry_out(entity, name, target, device, *answer)
            self.journal.append(
                {
                    "at": int(time.time()),
                    "entity": entity,
                    "line": line,
                    "nano": text.strip(),
                    "result": result,
                }
            )
            del self.journal[:-200]
            self._save()

    async def _carry_out(  # noqa: PLR0911, PLR0912, PLR0913
        self,
        entity: str,
        name: str,
        target: float,
        device: dict[str, Any],
        command: str,
        value: int | None,
    ) -> str:
        if command == "keep":
            return "keep"
        if command == "ask":
            if device["home"] or entity in self._asked:
                return "not asked"
            self._asked.add(entity)
            await self._ask_owner(entity, name)
            return "asked"
        now = time.time()
        self._acts = [t for t in self._acts if now - t < 3600]  # noqa: PLR2004
        if not device["home"] or len(self._acts) >= PER_HOUR:
            return "refused"
        data: dict[str, Any] = {}
        if command == "set" and value is not None:
            st = self._hass.states.get(entity)
            current = st.attributes.get("volume_level") if st else None
            if entity in self._raised:
                return "yours"  # a celebration is not Nano's to turn down
            # the model says "lower"; how far is the owner's number
            if current is None or target >= current:
                return "refused"  # Nano only ever turns the volume down
            service, data = "volume_set", {"volume_level": target}
        elif command == "pause":
            service = "media_pause"
        elif command == "play":
            service = "media_play"
        elif command == "off" and device.get("sleep"):
            service = "turn_off"
        else:
            return "refused"
        self._acts.append(now)
        result = await self._call(entity, service, data, f"{command} {value or ''}")
        if command == "pause":
            self._paused.add(entity)
        else:
            self._paused.discard(entity)
        return result
