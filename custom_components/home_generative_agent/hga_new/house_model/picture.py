"""
One picture of the house, the same for every part that asks.

Who is about, what is probably going on, how the air is and which devices run,
each with what it rests on. What cannot be read is said to be unknown; it is
never filled in with a guess. Reads only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from homeassistant.util import dt as dt_util

from ..devices import dev  # noqa: TID252
from .causes import ACTIVE_S

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

KITCHEN = dev("binary_sensor.senzor_prisutnosti_kuhinja_occupancy")
ROOM = dev("binary_sensor.senzor_prisutnosti_occupancy")
DOOR = dev("binary_sensor.contact_sensor_door")
TV = dev("media_player.samsung_tv_smart")
MUSIC = dev("media_player.cambrige_strimer")
PEOPLE = (KITCHEN, ROOM)

_BAD = {"unknown", "unavailable", "none", ""}
_JUST_S = 300.0
_STILL_S = 1800.0
_NIGHT = (23, 7)
_LONG_S = 12 * 3600.0  # nobody seen this long is not sleep

AWAY = "odsustvo"
SLEEP = "verovatno spavanje"
KITCHEN_USE = "neko je u kuhinji"
TV_ON = "televizor"
MUSIC_ON = "muzika"
QUIET = "kod kuće, mirno"
NOBODY = "nema znakova prisustva"
UNKNOWN = "nepoznato"


@dataclass(slots=True)
class HousePicture:
    """What the house looks like right now."""

    activity: str = UNKNOWN
    why: str = ""
    away: bool | None = None
    seen_min_ago: int | None = None
    pm25: float | None = None
    pm25_change: float | None = None  # over about the last quarter of an hour
    outdoor_pm25: float | None = None
    temperature: float | None = None
    humidity: float | None = None
    running: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        return {
            "activity": self.activity,
            "why": self.why,
            "away": self.away,
            "seen_min_ago": self.seen_min_ago,
            "pm25": self.pm25,
            "pm25_change": self.pm25_change,
            "outdoor_pm25": self.outdoor_pm25,
            "temperature": self.temperature,
            "humidity": self.humidity,
            "running": list(self.running),
            "unknown": list(self.unknown),
        }


class PictureMaker:
    """Reads the house and says what it sees."""

    def __init__(
        self,
        hass: HomeAssistant,
        env: Any,
        *,
        wall: Callable[[], float] = time.time,
    ) -> None:
        """``env`` names the air and climate entities (``EnvEntities``)."""
        self._hass = hass
        self._env = env
        self._wall = wall
        self._seen_at: float | None = None
        self._kitchen_at: float | None = None
        self._pm: list[tuple[float, float]] = []

    def note_seen(self, at: float) -> None:
        """Take over when somebody was last seen, read from the history."""
        self._seen_at = max(at, self._seen_at or at)

    def _state(self, eid: str | None, name: str, out: HousePicture) -> str | None:
        if not eid:
            return None
        st = self._hass.states.get(eid)
        if st is None:
            return None  # not in this home: nothing is missing
        if st.state.lower() in _BAD:
            out.unknown.append(name)
            return None
        return st.state

    def _number(self, eid: str | None, name: str, out: HousePicture) -> float | None:
        raw = self._state(eid, name, out)
        try:
            return float(raw) if raw is not None else None
        except ValueError:
            return None

    def _presence(self, out: HousePicture, now: float) -> None:
        for eid, name in ((KITCHEN, "kuhinja"), (ROOM, "dnevna soba")):
            if self._state(eid, f"prisustvo: {name}", out) == "on":
                self._seen_at = now
                if eid == KITCHEN:
                    self._kitchen_at = now
        if self._seen_at is not None:
            out.seen_min_ago = int((now - self._seen_at) // 60)

    def _air(self, out: HousePicture, now: float) -> None:
        env = self._env
        out.pm25 = self._number(env.pm25, "PM2.5", out)
        out.outdoor_pm25 = self._number(env.outdoor_pm25, "PM2.5 napolju", out)
        out.temperature = self._number(env.temperature, "temperatura", out)
        out.humidity = self._number(env.humidity, "vlažnost", out)
        if out.pm25 is None:
            return
        self._pm = [(t, v) for t, v in self._pm if now - t <= 1200]  # noqa: PLR2004
        old = [v for t, v in self._pm if now - t >= 600]  # noqa: PLR2004
        if old:
            out.pm25_change = round(out.pm25 - old[0], 1)
        self._pm.append((now, out.pm25))

    def _devices(self, out: HousePicture) -> tuple[bool, bool]:
        env = self._env
        for eid, name in (
            (env.purifier, "prečišćivač"),
            (env.humidifier, "ovlaživač"),
            (env.climate, "klima"),
        ):
            state = self._state(eid, name, out)
            if state is not None and state != "off":
                out.running.append(name)
        tv = self._state(TV, "televizor", out) not in (None, "off", "standby")
        music = self._state(MUSIC, "muzika", out) == "playing"
        out.running += ["televizor"] * tv + ["muzika"] * music
        return tv, music

    def make(self) -> HousePicture:
        """Return the picture of this moment."""
        now = self._wall()
        out = HousePicture()
        self._presence(out, now)
        self._air(out, now)
        tv, music = self._devices(out)
        away = self._state(self._env.away, "režim odsustva", out)
        out.away = None if away is None else away == "on"
        out.activity, out.why = self._activity(out, now, tv=tv, music=music)
        return out

    def _activity(  # noqa: PLR0911
        self, out: HousePicture, now: float, *, tv: bool, music: bool
    ) -> tuple[str, str]:
        since = None if self._seen_at is None else now - self._seen_at
        hour = dt_util.as_local(dt_util.utc_from_timestamp(now)).hour
        night = hour >= _NIGHT[0] or hour < _NIGHT[1]
        if out.away:
            return AWAY, "uključen je režim odsustva"
        if self._kitchen_at is not None and now - self._kitchen_at <= _JUST_S:
            return KITCHEN_USE, "senzor u kuhinji"
        if tv:
            return TV_ON, "televizor je uključen"
        if music:
            return MUSIC_ON, "strimer svira"
        if since is None:
            return UNKNOWN, "senzori prisustva još nisu nikoga videli"
        if since <= ACTIVE_S and not (night and since > _STILL_S):
            return QUIET, f"neko je viđen pre {int(since // 60)} min"
        if night and since < _LONG_S:
            return SLEEP, f"noć, bez pokreta {int(since // 60)} min"
        return NOBODY, f"bez pokreta {since / 3600:.0f} h"


__all__ = ["DOOR", "KITCHEN", "PEOPLE", "ROOM", "HousePicture", "PictureMaker"]
