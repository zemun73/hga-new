"""
Insight: the brain notices things and tells you (it never switches anything).

Three read-only observations, all sent as Telegram messages through the Tool
Gateway (``notify.send_message``, recommendation level):

* Presence: nobody home for 45 minutes while the away switch is off (or
  somebody home while it is on). The brain may not flip that switch, so it
  asks you to do it on the dashboard.
* Habits: a lamp you switch yourself (from the app or voice) at about the same
  hour on 5 of the last 14 days. It is only reported; it makes no automation.
* Energy: the daily report gets the kWh used since the last report and the
  biggest consumers, from sensors with an energy device class.
"""

from __future__ import annotations

import logging
import statistics
import time
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.helpers.storage import Store
from homeassistant.util.location import distance as _distance_m

from .grounding import Grounding
from .report import MAX_CHARS, telegram_notifier
from .types import AgentIdentity, PermissionLevel, ToolCall, new_task_id

if TYPE_CHECKING:
    from datetime import datetime

    from homeassistant.core import HomeAssistant

    from .runtime import HgaNewRuntime

LOGGER = logging.getLogger(__name__)

STORAGE_KEY = "home_generative_agent.hga_new_insight"
STORAGE_VERSION = 1
IDENTITY = AgentIdentity("insight", PermissionLevel.RECOMMENDATION)
ACT = AgentIdentity("insight", PermissionLevel.CONTROLLED_EXECUTION)
AWAY_SWITCH = "input_boolean.rezim_odsustva"
EMPTY_S = 2700.0  # nobody home this long before the brain suggests away
HOME_S = 600.0  # somebody home this long while away is on
COOLDOWN_S = 6 * 3600.0
QUIET_FROM, QUIET_TO = 23, 7
HABIT_DAYS, HABIT_WINDOW = 5, 14
HABIT_SPREAD_H = 1
KEEP_DAYS = 21
SKIP_LIGHTS = ("wiz_", "indicator")
STANDBY_W = 20.0
NEAR_KM = 10.0  # coming closer than this is told once
MAX_LISTED = 3


class Insight:
    """Presence suggestions, habit notes and the energy summary."""

    def __init__(self, hass: HomeAssistant, runtime: HgaNewRuntime) -> None:
        """Bind to the runtime; state is kept in one Store."""
        self._hass = hass
        self._rt = runtime
        self._store: Store[dict[str, Any]] = Store(hass, STORAGE_VERSION, STORAGE_KEY)
        self.state: dict[str, Any] = {"habits": {}, "told": [], "energy": {}}
        self._empty_since: float | None = None
        self._home_since: float | None = None
        self._last_sent: dict[str, float] = {}
        self.last_error: str | None = None
        self.sent = 0
        self.distance_km: float | None = None

    async def async_load(self) -> None:
        """Load the stored habits and the energy snapshot."""
        saved = await self._store.async_load()
        if isinstance(saved, dict):
            self.state.update(saved)

    def _save(self) -> None:
        self._store.async_delay_save(lambda: self.state, 30)

    def status(self) -> dict[str, Any]:
        """Return what the status service shows."""
        return {
            "habits_tracked": len(self.state["habits"]),
            "habits_told": len(self.state["told"]),
            "energy_sensors": len(self._energy_now()),
            "distance_km": self.distance_km,
            "armed_day": self.state.get("armed_day"),
            "messages_sent": self.sent,
            "last_error": self.last_error,
        }

    # -- sending ---------------------------------------------------------
    async def _tell(self, kind: str, text: str, now: datetime) -> bool:
        if now.hour >= QUIET_FROM or now.hour < QUIET_TO:
            return False
        entity, why = telegram_notifier(self._hass)
        if entity is None:
            self.last_error = why
            return False
        res = await self._rt.gateway.async_execute(
            IDENTITY,
            ToolCall(
                "notify",
                "send_message",
                [entity],
                {"message": text[:MAX_CHARS]},
                task_id=new_task_id(),
                reason=f"insight: {kind}",
            ),
        )
        if res.ok:
            self.sent += 1
            self.last_error = None
            self._rt.audit.record("insight_sent", kind=kind)
        else:
            self.last_error = f"{res.outcome.value}: {res.detail}"[:200]
        return bool(res.ok)

    # -- presence --------------------------------------------------------
    def _people(self) -> list[Any]:
        return [
            p
            for p in self._hass.states.async_all("person")
            if p.state not in {"unavailable", "unknown"}
        ]

    def _meters(self, lat: float, lon: float) -> float | None:
        return _distance_m(
            self._hass.config.latitude, self._hass.config.longitude, lat, lon
        )

    def measure_distance(self) -> float | None:
        """Return the km from home of the nearest person (None when unknown)."""
        best: float | None = None
        for p in self._people():
            lat, lon = p.attributes.get("latitude"), p.attributes.get("longitude")
            if lat is None or lon is None:
                continue
            meters = self._meters(lat, lon)
            if meters is None:
                continue
            km = meters / 1000.0
            best = km if best is None else min(best, km)
        return None if best is None else round(best, 1)

    async def check_approach(self, now: datetime, clock: float | None = None) -> None:
        """When you come within 10 km while away is on: switch it off if armed today."""
        t = time.monotonic() if clock is None else clock
        before, self.distance_km = self.distance_km, self.measure_distance()
        away = self._hass.states.get(AWAY_SWITCH)
        if (
            self.distance_km is not None
            and before is not None
            and before > NEAR_KM >= self.distance_km
            and away is not None
            and away.state == "on"
            and t - self._last_sent.get("near", -COOLDOWN_S) >= COOLDOWN_S
        ):
            self._last_sent["near"] = t
            if self.armed(now):
                text = await self._switch_away_off(now)
            else:
                text = (
                    f"Približavaš se kući ({self.distance_km:g} km). Režim odsustva "
                    "je uključen. Predlog: isključi ga na tabli kad stigneš ili "
                    "ranije."
                )
            await self._tell("near", text, now)

    def armed(self, now: datetime) -> bool:
        """Return whether you armed the automatic away-off for today."""
        return self.state.get("armed_day") == now.date().isoformat()

    def arm(self, now: datetime) -> str:
        """Arm the automatic away-off until midnight; return the day armed."""
        day = now.date().isoformat()
        self.state["armed_day"] = day
        self._save()
        self._rt.audit.record("insight_armed", day=day)
        return day

    async def _switch_away_off(self, now: datetime) -> str:
        res = await self._rt.gateway.async_execute(
            ACT,
            ToolCall(
                "input_boolean",
                "turn_off",
                [AWAY_SWITCH],
                {},
                task_id=new_task_id(),
                reason=f"insight: {self.distance_km:g} km from home, armed today",
            ),
        )
        self._rt.audit.record(
            "insight_away_off",
            km=self.distance_km,
            ok=bool(res.ok),
            day=now.date().isoformat(),
        )
        self.state.pop("armed_day", None)  # used up: one arrival per arming
        self._save()
        if res.ok:
            return (
                f"Približavaš se kući ({self.distance_km:g} km), pa sam isključio "
                "Režim odsustva."
            )
        return (
            f"Približavaš se kući ({self.distance_km:g} km). Nisam uspeo da isključim "
            f"Režim odsustva ({res.outcome.value}); isključi ga na tabli."
        )

    async def check_presence(self, now: datetime, clock: float | None = None) -> None:
        """Suggest the away switch (or its release); runs every few minutes."""
        t = time.monotonic() if clock is None else clock
        people = self._people()
        away = self._hass.states.get(AWAY_SWITCH)
        if not people or away is None:
            return
        anyone = any(p.state == "home" for p in people)
        away_on = away.state == "on"
        self._empty_since = None if anyone else (self._empty_since or t)
        self._home_since = (self._home_since or t) if anyone else None
        if (
            not away_on
            and self._empty_since is not None
            and t - self._empty_since >= EMPTY_S
            and t - self._last_sent.get("away_on", -COOLDOWN_S) >= COOLDOWN_S
        ):
            text = (
                "Niko nije kod kuće već 45 minuta, a Režim odsustva nije uključen. "
                "Predlog: uključi ga na tabli. To ne mogu da uradim sam."
            )
            if await self._tell("away_on", text, now):
                self._last_sent["away_on"] = t
        elif (
            away_on
            and self._home_since is not None
            and t - self._home_since >= HOME_S
            and t - self._last_sent.get("away_off", -COOLDOWN_S) >= COOLDOWN_S
        ):
            text = (
                "Izgleda da je neko kod kuće, a Režim odsustva je uključen. "
                "Predlog: isključi ga na tabli, pa motori opet reaguju na sobu."
            )
            if await self._tell("away_off", text, now):
                self._last_sent["away_off"] = t

    # -- habits ----------------------------------------------------------
    def on_light(
        self,
        entity_id: str,
        old: str | None,
        new: str | None,
        *,
        by_user: bool,
        now: datetime,
    ) -> None:
        """Count a lamp you switched yourself (app, voice, Telegram)."""
        if not by_user or not entity_id.startswith("light."):
            return
        if any(x in entity_id for x in SKIP_LIGHTS) or old == new:
            return
        if new not in {"on", "off"} or old not in {"on", "off"}:
            return
        key = f"{entity_id}|{new}"
        days = self.state["habits"].setdefault(key, {})
        days[now.date().isoformat()] = now.hour + now.minute / 60
        cutoff = (now.date() - timedelta(days=KEEP_DAYS)).isoformat()
        for d in [d for d in days if d < cutoff]:
            del days[d]
        self._save()

    def habit_notes(self, today: date) -> list[tuple[str, str]]:
        """Return (key, text) for habits not told yet."""
        out: list[tuple[str, str]] = []
        since = (today - timedelta(days=HABIT_WINDOW)).isoformat()
        for key, days in self.state["habits"].items():
            if key in self.state["told"]:
                continue
            hours = [h for d, h in days.items() if d >= since]
            if len(hours) < HABIT_DAYS:
                continue
            med = statistics.median(hours)
            close = [h for h in hours if abs(h - med) <= HABIT_SPREAD_H]
            if len(close) < HABIT_DAYS:
                continue
            entity, action = key.split("|")
            name = self._name(entity)
            verb = "pališ" if action == "on" else "gasiš"
            text = (
                f"Primetio sam: {verb} „{name}“ oko {int(med):02d}h "
                f"({len(close)} od poslednjih {HABIT_WINDOW} dana). "
                "Ako želiš, to može da bude pravilo, ali ga neću napraviti sam."
            )
            out.append((key, text))
        return out

    async def check_habits(self, now: datetime) -> None:
        """Tell one new habit per call (they are rare)."""
        notes = self.habit_notes(now.date())
        if not notes:
            return
        key, text = notes[0]
        if await self._tell("habit", text, now):
            self.state["told"].append(key)
            self._save()

    # -- energy ----------------------------------------------------------
    def _energy_now(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for st in self._hass.states.async_all("sensor"):
            if st.attributes.get("device_class") != "energy":
                continue
            try:
                out[st.entity_id] = float(st.state)
            except (TypeError, ValueError):
                continue
        return out

    def energy_lines(self) -> list[str]:
        """Return report lines: kWh since the last report, top users, standby."""
        now = self._energy_now()
        before: dict[str, float] = self.state["energy"].get("values", {})
        lines: list[str] = []
        deltas = {
            e: v - before[e] for e, v in now.items() if e in before and v >= before[e]
        }
        if deltas:
            total = sum(deltas.values())
            top = sorted(deltas.items(), key=lambda x: -x[1])[:MAX_LISTED]
            names = ", ".join(f"{self._name(e)} {d:.2f}" for e, d in top if d > 0)
            lines.append(
                f"od prošlog izveštaja: {total:.2f} kWh"
                + (f" (najviše: {names})" if names else "")
            )
        elif now:
            lines.append("prvo merenje je zabeleženo, poređenje stiže sutra")
        people = self._people()
        if people and not any(p.state == "home" for p in people):
            hungry = []
            for st in self._hass.states.async_all("sensor"):
                if st.attributes.get("device_class") != "power":
                    continue
                try:
                    w = float(st.state)
                except (TypeError, ValueError):
                    continue
                if w >= STANDBY_W:
                    hungry.append((w, self._name(st.entity_id)))
            hungry.sort(reverse=True)
            if hungry:
                lines.append(
                    "troši dok niko nije kod kuće: "
                    + ", ".join(f"{n} {w:g} W" for w, n in hungry[:MAX_LISTED])
                )
        return lines

    def review_lines(self) -> list[str]:
        """Return the brain's own review: what it did not understand or you refused."""
        lines: list[str] = []
        heard: list[str] = []
        for r in reversed(self._rt.audit.records(limit=5000)):
            text = str(r.get("text") or "").strip()
            if r.get("event") == "orchestrator_unrouted" and text and text not in heard:
                heard.append(text)
        if heard:
            lines.append(f"nisam razumeo {len(heard)} rečenica, npr. „{heard[0][:60]}“")
        refused = [
            t
            for t, yes, no in Grounding(getattr(self._rt, "memory", None)).answered()
            if no > yes
        ]
        if refused:
            lines.append(f"odbio si: {refused[0][:80]}")
        return lines

    def _name(self, entity_id: str) -> str:
        st = self._hass.states.get(entity_id)
        return str(st.attributes.get("friendly_name")) if st else entity_id

    def commit_energy(self, day: str) -> None:
        """Remember today's meter readings (after the report went out)."""
        self.state["energy"] = {"day": day, "values": self._energy_now()}
        self._save()
