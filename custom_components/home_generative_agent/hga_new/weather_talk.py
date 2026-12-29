"""
The weather, spoken unasked, and only when there is something to say.

Every half hour, by day, with somebody in front of the Echo Show, the forecast
is checked for a reason: rain or snow about to start, a sharp fall in
temperature, frost, strong gusts or bad air outside. Without a reason nothing
happens and no model is asked. With one, the large model decides whether it is
worth interrupting for and words it in one sentence. At most three a day, never
the same reason twice in a day. It only speaks; it controls nothing.

Storm warnings (MeteoAlarm) and the morning summary have their own paths.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.core import callback
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .devices import dev
from .model_router import TaskProfile
from .types import AgentIdentity, PermissionLevel, ToolCall, new_task_id

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

    from .runtime import HgaNewRuntime

LOGGER = logging.getLogger(__name__)

IDENTITY = AgentIdentity("weather_talk", PermissionLevel.RECOMMENDATION)

EVERY = timedelta(minutes=30)
DAY_FROM, DAY_TO = 8, 22
MAX_A_DAY = 3
MIN_GAP = timedelta(hours=2)
AFTER_SUMMARY = timedelta(minutes=30)
TIMEOUT_S = 20.0
MAX_CHARS = 200

RAIN_AHEAD = timedelta(hours=2)
RAIN_MM = 0.5
DROP_AHEAD = timedelta(hours=6)
DROP_C = 7.0
FROST_AHEAD = timedelta(hours=12)
GUSTS_KMH = 50.0
BAD_PM25 = 75.0

SATELLITE = "assist_satellite.echo_show_5_2nd_gen_assist_satellite"
PERSON = (
    dev("binary_sensor.echo_show_5_2nd_gen_person"),
    dev("binary_sensor.echo_show_5_2nd_gen_presence"),
)
AWAY = dev("input_boolean.rezim_odsustva")
SWITCH = dev("input_boolean.hga_vreme_obavestenja")  # missing means on
SUMMARY = "automation.echolice_jutarnji_pregled"
WEATHER = "weather.home"
RAINING = dev("binary_sensor.pada_napolju")
TEMPERATURE = dev("sensor.t_h_sensor_temperature")
GUSTS = dev("sensor.napolju_udari_vetra")
PM25 = dev("sensor.sepa_zemun_pm2_5")

_WET = {"rainy", "pouring", "lightning-rainy", "snowy-rainy", "hail"}
_SNOW = {"snowy", "snowy-rainy"}
_NUMBERS = re.compile(r"\d+")
_NO = re.compile(r"^\W*ne\W*$", re.IGNORECASE)

PERSONA = (
    "Ti si glas pametne kuće. Dobijaš povod u vezi sa vremenom napolju. Proceni "
    "da li vredi zbog toga prekinuti ukućanina. Ako ne vredi, odgovori samo: NE. "
    "Ako vredi, odgovori jednom kratkom rečenicom na srpskom (latinica, ekavica), "
    "prirodno, sa praktičnim savetom. Ne izmišljaj brojeve ni činjenice. Ništa "
    "ne uključuješ i ne gasiš."
)


@dataclass(frozen=True, slots=True)
class Reason:
    """One thing worth saying: its key, the facts and a plain sentence."""

    key: str
    facts: str
    plain: str


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _ahead(
    forecast: list[dict[str, Any]], now: datetime, span: timedelta
) -> list[dict[str, Any]]:
    out = []
    for row in forecast:
        when = dt_util.parse_datetime(str(row.get("datetime") or ""))
        if when is not None and now <= when <= now + span:
            out.append(row)
    return out


def find_reasons(  # noqa: PLR0913
    forecast: list[dict[str, Any]],
    now: datetime,
    *,
    raining: bool,
    temperature: float | None,
    gusts: float | None,
    pm25: float | None,
) -> list[Reason]:
    """Return what there is to say, the most useful first."""
    out: list[Reason] = []
    soon = _ahead(forecast, now, RAIN_AHEAD)
    if not raining:
        if any(str(r.get("condition")) in _SNOW for r in soon):
            out.append(
                Reason(
                    "sneg",
                    "U naredna dva sata počinje sneg.",
                    "Uskoro počinje sneg.",
                )
            )
        elif any(
            str(r.get("condition")) in _WET
            or (_number(r.get("precipitation")) or 0.0) >= RAIN_MM
            for r in soon
        ):
            out.append(
                Reason(
                    "kisa",
                    "U naredna dva sata počinje kiša, sada ne pada.",
                    "Uskoro će kiša, ako izlaziš, ponesi kišobran.",
                )
            )
    lows = [
        t
        for r in _ahead(forecast, now, FROST_AHEAD)
        if (t := _number(r.get("temperature"))) is not None
    ]
    if lows and min(lows) <= 0 and (temperature is None or temperature > 0):
        out.append(
            Reason(
                "mraz",
                "U narednih dvanaest sati temperatura pada ispod nule.",
                "Biće mraza, obuci se toplije.",
            )
        )
    near = [
        t
        for r in _ahead(forecast, now, DROP_AHEAD)
        if (t := _number(r.get("temperature"))) is not None
    ]
    if near and temperature is not None and temperature - min(near) >= DROP_C:
        low = round(min(near))
        out.append(
            Reason(
                "zahladjenje",
                f"Sada je {round(temperature)} °C, za nekoliko sati biće {low} °C.",
                f"Naglo zahlađuje, za nekoliko sati biće {low} stepeni.",
            )
        )
    if gusts is not None and gusts >= GUSTS_KMH:
        out.append(
            Reason(
                "vetar",
                f"Napolju su udari vetra {round(gusts)} km/h.",
                "Napolju duva jak vetar, zatvori prozore.",
            )
        )
    if pm25 is not None and pm25 >= BAD_PM25:
        out.append(
            Reason(
                "vazduh",
                f"Vazduh napolju je loš, PM2.5 je {round(pm25)}.",
                "Vazduh napolju je loš, drži prozore zatvorene.",
            )
        )
    return out


def judged(answer: str, reason: Reason) -> str | None:
    """Return the sentence to say, or None when the model declined."""
    text = answer.strip().strip('"')
    if _NO.match(text):
        return None
    known = set(_NUMBERS.findall(reason.facts))
    if (
        not text
        or len(text) > MAX_CHARS
        or "\n" in text
        or not set(_NUMBERS.findall(text)) <= known
    ):
        return reason.plain
    return text


class WeatherTalk:
    """Looks at the forecast now and then and speaks up when it matters."""

    def __init__(self, hass: HomeAssistant, runtime: HgaNewRuntime) -> None:
        """Bind to the runtime."""
        self._hass = hass
        self._rt = runtime
        self._store: Store = Store(
            hass, 1, "home_generative_agent.hga_new_weather_talk"
        )
        self._cancel: Callable[[], None] | None = None
        self.state: dict[str, Any] = {}

    async def async_start(self) -> None:
        """Load what was already said today and start looking."""
        self.state = await self._store.async_load() or {}
        self._cancel = async_track_time_interval(self._hass, self._tick, EVERY)

    @callback
    def async_stop(self) -> None:
        """Stop looking."""
        if self._cancel is not None:
            self._cancel()
            self._cancel = None

    async def _tick(self, _now: Any) -> None:
        try:
            await self.async_look()
        except Exception:
            LOGGER.exception("weather talk failed")

    def _is(self, entity_id: str, value: str) -> bool:
        st = self._hass.states.get(entity_id)
        return st is not None and st.state == value

    def _read(self, entity_id: str) -> float | None:
        st = self._hass.states.get(entity_id)
        return None if st is None else _number(st.state)

    def quiet(self, now: datetime) -> str | None:  # noqa: PLR0911
        """Return why nothing may be said now, or None when it may."""
        if not DAY_FROM <= now.hour < DAY_TO:
            return "night"
        if self._rt.night is not None and self._rt.night.active:
            return "night mode"
        if self._is(SWITCH, "off"):
            return "switched off"
        if self._is(AWAY, "on"):
            return "away"
        if not any(self._is(e, "on") for e in PERSON):
            return "nobody at the screen"
        if not self._is(SATELLITE, "idle"):
            return "satellite busy"
        summary = self._hass.states.get(SUMMARY)
        last = summary.attributes.get("last_triggered") if summary else None
        if isinstance(last, datetime) and now - last < AFTER_SUMMARY:
            return "morning summary just spoke"
        said = self.state.get("said") or []
        if self.state.get("day") == now.date().isoformat() and len(said) >= MAX_A_DAY:
            return "enough for today"
        at = dt_util.parse_datetime(str(self.state.get("at") or ""))
        if at is not None and now - at < MIN_GAP:
            return "spoke recently"
        return None

    async def _forecast(self) -> list[dict[str, Any]]:
        res = await self._hass.services.async_call(
            "weather",
            "get_forecasts",
            {"entity_id": WEATHER, "type": "hourly"},
            blocking=True,
            return_response=True,
        )
        row = res.get(WEATHER) if isinstance(res, dict) else None
        found = row.get("forecast") if isinstance(row, dict) else None
        if not isinstance(found, list):
            return []
        return [x for x in found if isinstance(x, dict)]

    async def _word(self, reason: Reason) -> str | None:
        router = getattr(self._rt, "router", None)
        if router is None:
            return reason.plain
        try:
            routed = await asyncio.wait_for(
                router.complete(
                    TaskProfile.FAST,
                    [
                        {"role": "system", "content": PERSONA},
                        {"role": "user", "content": reason.facts},
                    ],
                    max_tokens=120,
                    temperature=0.4,
                ),
                TIMEOUT_S,
            )
        except Exception:
            LOGGER.debug("weather talk model failed", exc_info=True)
            return reason.plain
        return judged(getattr(routed.result, "text", "") or "", reason)

    async def async_look(self) -> str | None:
        """Check once; return what was said, if anything."""
        now = dt_util.now()
        if self.quiet(now) is not None or self._hass.states.get(WEATHER) is None:
            return None
        today = now.date().isoformat()
        if self.state.get("day") != today:
            self.state = {"day": today, "said": [], "skipped": [], "at": None}
        done = {*self.state["said"], *self.state["skipped"]}
        reasons = find_reasons(
            await self._forecast(),
            now,
            raining=self._is(RAINING, "on"),
            temperature=self._read(TEMPERATURE),
            gusts=self._read(GUSTS),
            pm25=self._read(PM25),
        )
        reason = next((r for r in reasons if r.key not in done), None)
        if reason is None:
            return None
        text = await self._word(reason)
        if text is None:
            self.state["skipped"].append(reason.key)
            await self._store.async_save(self.state)
            self._rt.audit.record("weather_talk_skipped", why=reason.key)
            return None
        res = await self._rt.gateway.async_execute(
            IDENTITY,
            ToolCall(
                "assist_satellite",
                "announce",
                [SATELLITE],
                {"message": text, "preannounce": True},
                task_id=new_task_id(),
                reason=f"vreme: {reason.key}",
            ),
        )
        if not res.ok:
            return None
        self.state["said"].append(reason.key)
        self.state["at"] = now.isoformat()
        await self._store.async_save(self.state)
        self._rt.audit.record("weather_talk", why=reason.key)
        return text


__all__ = ["Reason", "WeatherTalk", "find_reasons", "judged"]
