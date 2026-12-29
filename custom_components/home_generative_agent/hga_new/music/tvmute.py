"""
Mute the television while the music plays, and give its sound back after.

When a music player starts playing and the television is on, the television is
muted. When no music player has been playing for a while, the sound comes back,
but only if we muted it and nobody touched it meanwhile: a set the person
unmuted by hand stays as it is, and one that was already muted is never touched.
After the unmute the volume is checked and set again if it did not come back.

Every change is a Tool Gateway call (permissions, kill switch, audit).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.core import Event, callback
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.helpers.storage import Store

from ..devices import dev  # noqa: TID252
from ..tv import tv_sets  # noqa: TID252
from ..types import ExecutionOutcome, ToolCall, new_task_id  # noqa: TID252
from .playback import AGENT

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

    from ..gateway.gateway import ToolGateway  # noqa: TID252
    from .adapter import MusicAssistantAdapter

LOGGER = logging.getLogger(__name__)

BUDGET_POOL = "tv-mute"  # its own hourly budget (set in the runtime)
BUDGET_POOL_LIMIT = 60  # mutes, plus pausing and resuming for the set
BACK_AFTER_S = 5.0  # no music for this long (skips the gap between songs)
VERIFY_WAIT_S = 1.5
CHECK_EVERY = timedelta(seconds=5)
STORAGE_KEY = "home_generative_agent.hga_new.tv_mute"
STORAGE_VERSION = 1
VOLUME_TOLERANCE = 0.015
SOUND_MIN = 0.15  # "pusti televizor": never hand over a set that is still inaudible
_TV_ON = "on"  # the working set; the idle duplicates in Home Assistant are left alone
# The set's DLNA entity reports the remote's volume and mute at once. Without it
# the television entity itself is watched.
TV_SOUND_ENTITY = dev("media_player.samsung_au7022_55_tv_2")
_TV_OWN = dev(
    "media_player.samsung_au7022_55_tv"
)  # music on the set itself is left alone
# The scripts that start music. The streamer needs about 40 seconds to wake up
# and load the first song, so the television is muted when one of these starts,
# not only when the player finally reports "playing".
MUSIC_SCRIPTS = frozenset(
    {
        dev("script.pusti_muziku"),
        dev("script.pusti_izvodjaca"),
        dev("script.pusti_album"),
        dev("script.pusti_slicno"),
        dev("script.pusti_iz_biblioteke"),
        dev("script.pusti_zanr"),
        dev("script.pusti_plejlistu"),
    }
)
START_GRACE_S = 90.0  # how long a started script may take to reach the first sound
_STARTING = ("playing", "buffering")


@dataclass(slots=True)
class Muted:
    """A television we muted and the volume it had."""

    volume: float | None


class TvMuter:
    """Watches the music players and mutes/unmutes the television."""

    def __init__(
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        adapter: MusicAssistantAdapter,
    ) -> None:
        """Bind to the Gateway and the music players."""
        self._hass = hass
        self._gw = gateway
        self._adapter = adapter
        self.muted: dict[str, Muted] = {}
        self.paused: set[str] = set()  # players we paused for the set's sound
        self.counters = {"muted": 0, "restored": 0, "left_alone": 0, "failed": 0}
        self.listeners: list[Callable[[], None]] = []
        self._unsub: Callable[[], None] | None = None
        self._tick_unsub: Callable[[], None] | None = None
        self._quiet_since: float | None = None  # no music since (monotonic)
        self._starting_until = 0.0  # a music script started: wait for the sound
        self._store: Store = Store(hass, STORAGE_VERSION, STORAGE_KEY)
        self._lock = asyncio.Lock()

    def async_start(self) -> None:
        """Listen to the players, and look every few seconds."""
        self._unsub = self._hass.bus.async_listen("state_changed", self._changed)
        self._tick_unsub = async_track_time_interval(
            self._hass, self._tick, CHECK_EVERY, cancel_on_shutdown=True
        )
        self._hass.async_create_task(self._load())

    def async_stop(self) -> None:
        """Stop listening."""
        if self._unsub is not None:
            self._unsub()
            self._unsub = None
        if self._tick_unsub is not None:
            self._tick_unsub()
            self._tick_unsub = None

    async def _load(self) -> None:
        """Remember what we muted before a restart, so it is never stranded."""
        data = await self._store.async_load()
        if isinstance(data, dict):
            for eid, vol in data.items():
                self.muted.setdefault(eid, Muted(vol))

    def _save(self) -> None:
        self._store.async_delay_save(
            lambda: {eid: m.volume for eid, m in self.muted.items()}, 1
        )

    def status(self) -> dict[str, Any]:
        """Return what the muter is doing, for the status sensor."""
        return {
            "muted": {eid: m.volume for eid, m in self.muted.items()},
            "counters": dict(self.counters),
        }

    def _playing(self) -> bool:
        return any(p.playing for p in self._adapter.players())

    def _tvs(self) -> list[str]:
        return [s.entity_id for s in tv_sets(self._hass) if s.state == _TV_ON]

    @callback
    def _changed(self, event: Event) -> None:
        eid = str(event.data.get("entity_id", ""))
        new = event.data.get("new_state")
        old = event.data.get("old_state")
        if new is not None and old is not None:
            self._sound_changed(eid, old, new)
        if new is None or (old is not None and old.state == new.state):
            return  # only a real change of state, not an attribute update
        if eid in MUSIC_SCRIPTS:
            if new.state == "on":
                self.paused.clear()  # new music replaces what was paused
                self._starting_until = time.monotonic() + START_GRACE_S
                self._quiet_since = None
                self._hass.async_create_task(self.async_mute())
            return
        if not eid.startswith("media_player."):
            return
        if new.state not in _STARTING or (old is not None and old.state in _STARTING):
            return
        if eid not in {p.entity_id for p in self._adapter.players()}:
            return
        self._starting_until = 0.0
        self._quiet_since = None
        self._hass.async_create_task(self.async_mute())

    def _sound_changed(self, eid: str, old: Any, new: Any) -> None:
        """
        Follow the set's sound, whoever changed it (the remote included).

        Louder or unmuted: the music pauses. Muted: the music we paused goes on.
        """
        tvs = self._tvs()
        if not tvs:
            return
        watched = TV_SOUND_ENTITY if self._hass.states.get(TV_SOUND_ENTITY) else tvs[0]
        if eid != watched:
            return
        was, now = (
            old.attributes.get("is_volume_muted"),
            new.attributes.get("is_volume_muted"),
        )
        if was is False and now is True:
            if self.paused:
                self._hass.async_create_task(self.async_resume_after_tv())
            return
        try:
            louder = float(new.attributes["volume_level"]) > float(
                old.attributes["volume_level"]
            )
        except (KeyError, TypeError, ValueError):
            louder = False
        if (was is True and now is False) or (louder and now is not True):
            self._hass.async_create_task(self.async_pause_for_tv())

    async def async_pause_for_tv(self) -> None:
        """Pause the music so the set can be heard, and remember where."""
        for player in self._adapter.players():
            eid = player.entity_id
            if not player.playing or eid in (_TV_OWN, TV_SOUND_ENTITY):
                continue
            self.paused.add(eid)
            if not await self._call(eid, "media_pause", {}, "televizor dobija ton"):
                self.paused.discard(eid)
                self.counters["failed"] += 1

    async def async_resume_after_tv(self) -> int:
        """Go on with the music we paused for the set; return how many players."""
        waiting, self.paused = self.paused, set()
        resumed = 0
        for eid in sorted(waiting):
            st = self._hass.states.get(eid)
            if st is None or st.state != "paused":
                continue  # stopped or already playing: the person decided
            if await self._call(eid, "media_play", {}, "televizor bez tona"):
                resumed += 1
            else:
                self.counters["failed"] += 1
        return resumed

    async def async_tv_mute(self) -> bool:
        """
        Mute the television on request ("ugasi ton na televizoru").

        The person asked for it, so the sound is not given back when the music
        stops. ``False`` means no television is on or it did not mute.
        """
        async with self._lock:
            eids = self._tvs()
            if not eids:
                return False
            eid = eids[0]
            self.muted.pop(eid, None)
            self._save()
            if self._is_muted(eid) is not True and not await self._call(
                eid,
                "volume_mute",
                {"is_volume_muted": True},
                "glas: televizor bez tona",
            ):
                self.counters["failed"] += 1
                return False
            self._notify()
            return True

    @callback
    def _tick(self, _now: Any) -> None:
        """Give the sound back once no music has played for a few seconds."""
        if not self.muted:
            self._quiet_since = None
            return
        if self._playing():
            self._quiet_since = None
            return
        now = time.monotonic()
        if now < self._starting_until:
            self._quiet_since = None  # a music script is still waking the streamer
            return
        if self._quiet_since is None:
            self._quiet_since = now
        elif now - self._quiet_since >= BACK_AFTER_S:
            self._quiet_since = None
            self._hass.async_create_task(self.async_restore())

    def _sound(self, entity_id: str) -> str:
        """
        Return where a television's sound is read and set.

        The DLNA view sets the mute itself and shows it at once; the television
        entity may only toggle it, going by what it read ten seconds ago.
        """
        if entity_id not in self._tvs():
            return entity_id  # a music player
        st = self._hass.states.get(TV_SOUND_ENTITY)
        if st is None or st.attributes.get("is_volume_muted") is None:
            return entity_id
        return TV_SOUND_ENTITY

    async def _call(
        self,
        entity_id: str,
        service: str,
        data: dict[str, Any],
        reason: str = "muzika: televizor bez zvuka dok svira muzika",
    ) -> bool:
        call = ToolCall(
            "media_player",
            service,
            [self._sound(entity_id) if service.startswith("volume") else entity_id],
            data,
            task_id=new_task_id(),
            reason=reason,
            origin="tv-mute",
            budget_pool=BUDGET_POOL,
        )
        res = await self._gw.async_execute(AGENT, call)
        return res.outcome in (ExecutionOutcome.VERIFIED, ExecutionOutcome.EXECUTED)

    def _volume(self, entity_id: str) -> float | None:
        st = self._hass.states.get(self._sound(entity_id))
        try:
            return float(st.attributes.get("volume_level"))  # type: ignore[union-attr]
        except (AttributeError, TypeError, ValueError):
            return None

    def _is_muted(self, entity_id: str) -> bool | None:
        st = self._hass.states.get(self._sound(entity_id))
        return None if st is None else st.attributes.get("is_volume_muted")

    def has_tv(self) -> bool:
        """Return whether a television is on."""
        return bool(self._tvs())

    async def async_tv_volume(
        self, *, delta: float | None = None, level: float | None = None
    ) -> float | None:
        """
        Change the television volume on request and return the volume it now has.

        The person asked for it, so any mute we put on for the music is lifted
        and forgotten (the sound is not given back a second time). The new
        volume is read back; ``None`` means no television is on or it did not
        change.
        """
        async with self._lock:
            eids = self._tvs()
            if not eids:
                return None
            eid = eids[0]
            self.muted.pop(eid, None)
            reason = "glas: jačina televizora"
            if self._is_muted(eid) is True and not await self._call(
                eid, "volume_mute", {"is_volume_muted": False}, reason
            ):
                self.counters["failed"] += 1
                return None
            cur = self._volume(eid)
            if level is None:
                level = (cur if cur is not None else 0.1) + (delta or 0.0)
            level = max(0.0, min(1.0, level))
            if not await self._call(eid, "volume_set", {"volume_level": level}, reason):
                self.counters["failed"] += 1
                return None
            await asyncio.sleep(VERIFY_WAIT_S)
            now = self._volume(eid)
            self._save()
            self._notify()
            if now is None or abs(now - level) > VOLUME_TOLERANCE:
                return None
            return now

    async def async_tv_sound(self) -> float | None:
        """
        Give the television its sound on request ("pusti televizor").

        Unlike the automatic restore this works even for a set we do not
        remember muting (a mute left over from before a restart, or one set by
        hand): the person asked for sound, so it is unmuted, brought back to the
        volume it had before the music (at least ``SOUND_MIN``) and read back.
        ``None`` means no television is on or the sound did not come back.
        """
        async with self._lock:
            eids = self._tvs()
            if not eids:
                return None
            eid = eids[0]
            remembered = self.muted.pop(eid, None)
            reason = "glas: televizor dobija ton"
            if self._is_muted(eid) is not False and not await self._call(
                eid, "volume_mute", {"is_volume_muted": False}, reason
            ):
                self.counters["failed"] += 1
                return None
            cur = self._volume(eid)
            want = remembered.volume if remembered and remembered.volume else cur
            want = max(want if want is not None else 0.0, SOUND_MIN)
            if (cur is None or abs(cur - want) > VOLUME_TOLERANCE) and not (
                await self._call(eid, "volume_set", {"volume_level": want}, reason)
            ):
                self.counters["failed"] += 1
                return None
            await asyncio.sleep(VERIFY_WAIT_S)
            now = self._volume(eid)
            self._save()
            self._notify()
            if self._is_muted(eid) is True or now is None:
                return None
            return now

    async def async_mute(self) -> None:
        """Mute every television that is on (and not already muted)."""
        async with self._lock:
            for eid in self._tvs():
                if eid in self.muted or self._is_muted(eid) is True:
                    continue
                vol = self._volume(eid)
                if await self._call(eid, "volume_mute", {"is_volume_muted": True}):
                    self.muted[eid] = Muted(vol)
                    self.counters["muted"] += 1
                    LOGGER.info("TV muted for the music: %s", eid)
                else:
                    self.counters["failed"] += 1
            self._save()
            self._notify()

    async def async_restore(self) -> None:
        """Give the television its sound back (unless you changed it)."""
        async with self._lock:
            for eid, m in list(self.muted.items()):
                self.muted.pop(eid, None)
                st = self._hass.states.get(eid)
                if st is None or st.state != _TV_ON or self._is_muted(eid) is not True:
                    self.counters["left_alone"] += 1  # off, or you unmuted it
                    LOGGER.info("TV %s left alone (off or already unmuted)", eid)
                    continue
                if not await self._call(eid, "volume_mute", {"is_volume_muted": False}):
                    self.counters["failed"] += 1
                    continue
                self.counters["restored"] += 1
                LOGGER.info("TV sound given back: %s", eid)
                await asyncio.sleep(VERIFY_WAIT_S)
                cur = self._volume(eid)
                if (
                    m.volume is not None
                    and cur is not None
                    and abs(cur - m.volume) > VOLUME_TOLERANCE
                ):
                    await self._call(eid, "volume_set", {"volume_level": m.volume})
            self._save()
            self._notify()

    def _notify(self) -> None:
        for cb in self.listeners:
            cb()
