"""
The house model: the picture now, and what the last days say about the air.

Every few hours it reads the recorder and lets ``causes`` compare. It stores
nothing of its own and never acts: it only answers, in the sensor, in the daily
report and when the user asks.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.util import dt as dt_util

from .causes import Day, Finding, Spikes, Track, learn, summarize
from .picture import DOOR, KITCHEN, PEOPLE, HousePicture, PictureMaker

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

    from .causes import History

LOGGER = logging.getLogger(__name__)

DAYS = 9  # Home Assistant keeps ten by default
_CLIMATE_ON = frozenset({"heat", "cool", "heat_cool", "auto", "dry", "fan_only"})
HUMIDIFIER, CLIMATE, KITCHEN_VISIT, DOOR_OPEN = (
    "ovlaživač",
    "klima",
    "boravak u kuhinji",
    "otvaranje vrata",
)


class HouseModel:
    """The shared picture and the learned causes."""

    def __init__(self, hass: HomeAssistant, env: Any) -> None:
        """Nothing is read until ``refresh`` or ``async_learn``."""
        self._hass = hass
        self._env = env
        self.maker = PictureMaker(hass, env)
        self.picture = HousePicture()
        self.findings: list[Finding] = []
        self.spikes: Spikes | None = None
        self.learned_at: str | None = None
        self.listeners: list[Callable[[], None]] = []
        self.today: Day | None = None  # the last 24 hours
        self.day_before: Day | None = None
        self._busy = False

    def refresh(self) -> HousePicture:
        """Take a new picture."""
        self.picture = self.maker.make()
        for listener in list(self.listeners):
            listener()
        return self.picture

    async def _history(self, entity_id: str, days: float) -> History:
        from homeassistant.components.recorder import (  # noqa: PLC0415
            get_instance,
            history,
        )

        end = dt_util.utcnow()

        def read() -> History:
            got = history.get_significant_states(
                self._hass,
                end - timedelta(days=days),
                end,
                [entity_id],
                significant_changes_only=True,
                minimal_response=False,
                no_attributes=True,
            )
            return [
                (row.last_changed.timestamp(), row.state)
                for row in got.get(entity_id, [])
                if not isinstance(row, dict)
            ]

        return await get_instance(self._hass).async_add_executor_job(read)

    async def async_compare_days(self) -> None:
        """Count the last 24 hours and the 24 before them."""
        if not self._env.pm25:
            return
        pm = Track(await self._history(self._env.pm25, 2))
        now = time.time()
        self.today = summarize(pm, now - 86400, now)
        self.day_before = summarize(pm, now - 2 * 86400, now - 86400)

    def _day_lines(self) -> list[str]:
        if self.today is None:
            return []
        now, old = self.today, self.day_before
        return [
            f"poslednja 24 h: naglih skokova {now.rises}"
            + (f" (dan ranije {old.rises})" if old else "")
            + f", loš vazduh {now.bad_hours:.0f} h"
            + (f" (dan ranije {old.bad_hours:.0f} h)" if old else "")
        ]

    async def async_learn(self, days: float = DAYS) -> bool:
        """Read the last days and compare; return whether it could."""
        env = self._env
        if self._busy or not env.pm25:
            return False
        self._busy = True
        try:
            # One entity at a time: a wide query stalls the recorder.
            pm = Track(await self._history(env.pm25, days))
            if not pm.rows:
                return False
            people = [
                Track(await self._history(e, days))
                for e in PEOPLE
                if self._hass.states.get(e) is not None
            ]
            factors: dict[str, Track] = {}
            for name, eid, states, sign in (
                (HUMIDIFIER, env.humidifier, None, False),
                (CLIMATE, env.climate, _CLIMATE_ON, False),
                (KITCHEN_VISIT, KITCHEN, None, True),
                (DOOR_OPEN, DOOR, None, True),
            ):
                if eid and self._hass.states.get(eid) is not None:
                    rows = await self._history(eid, days)
                    factors[name] = Track(rows, states, sign=sign)
            purifier = (
                Track(await self._history(env.purifier, days)) if env.purifier else None
            )
            now = time.time()
            span = (max(pm.times[0], now - days * 86400), now)
            self.findings, self.spikes = await self._hass.async_add_executor_job(
                learn, pm, factors, people, purifier, span
            )
            for seen in (track.last_on(now) for track in people):
                if seen is not None:
                    self.maker.note_seen(seen)
            self.learned_at = dt_util.now().isoformat(timespec="minutes")
        finally:
            self._busy = False
        self.refresh()
        return True

    def lines(self) -> list[str]:
        """Say what was learned, in short sentences (Serbian)."""
        out = self._day_lines()
        s = self.spikes
        if s is not None and s.total:
            text = (
                f"naglih skokova PM2.5 za {DAYS} dana: {s.total}, "
                "od toga dok je neko kod kuće: "
                f"{s.active}"
            )
            if s.traces:
                text += f"; pre njih je često {', '.join(s.traces)}"
            elif s.unexplained:
                text += (
                    "; ne objašnjava ih nijedan poznat uređaj "
                    "(obično: dim cigarete, kuvanje, sveća)"
                )
            out.append(text)
        for f in self.findings:
            if f.effect is None or f.verdict == "none":
                continue
            size = f"{abs(f.effect):.0f} µg/m³ na 15 min"
            if f.verdict == "unclear":
                out.append(f"{f.name}: uticaj na PM2.5 još nije jasan")
            else:
                verb = "diže" if f.verdict == "raises" else "spušta"
                sure = "" if f.firm else " (slab trag, malo podataka)"
                out.append(f"{f.name} {verb} PM2.5 za oko {size}{sure}")
        return out

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe summary for the sensor."""
        return {
            **self.picture.as_dict(),
            "learned_at": self.learned_at,
            "causes": [f.as_dict() for f in self.findings],
            "last_24h": asdict(self.today) if self.today else None,
            "day_before": asdict(self.day_before) if self.day_before else None,
            "spikes": self.spikes.as_dict() if self.spikes else None,
            "conclusions": self.lines(),
        }


__all__ = ["HouseModel"]
