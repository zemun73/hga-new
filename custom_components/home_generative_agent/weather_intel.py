"""
HGA weather intelligence: collector, memory and entities (MeteoAlarm).

Collector: polls the public national MeteoAlarm CAP feed (no key, free).
Parser and decision engine live in ``weather_core`` (pure Python, tested).
Output: states ``sensor.hga_upozorenje_<emma_id>`` and
``sensor.hga_meteoalarm_izvor`` plus the ``hga_weather_warning`` event for
the notification layer. This module sends nothing and controls no device.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import aiohttp
import voluptuous as vol
from homeassistant.core import HomeAssistant, ServiceCall, SupportsResponse
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from . import weather_core as core
from .const import DOMAIN
from .iceman_music import _merge as _merge_pack

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry

LOGGER = logging.getLogger(__name__)

EVENT_WARNING = "hga_weather_warning"
SERVICE_REFRESH = "weather_warnings_refresh"
SERVICE_SIMULATE = "weather_warnings_simulate"
SOURCE_ENTITY = "sensor.hga_meteoalarm_izvor"
POLL = timedelta(minutes=5)
_KEY = f"{DOMAIN}_weather_memory"
_DATA_KEY = f"{DOMAIN}_weather"
_MAX_ATTR_WARNINGS = 6
_PACK = Path(__file__).parent / "weather" / "weather.yaml"


def region_entity(emma_id: str) -> str:
    """Entity id for a region's summary sensor."""
    return f"sensor.hga_upozorenje_{emma_id.lower()}"


class WeatherIntel:
    """Collector + memory + entity publisher for the configured regions."""

    def __init__(self, hass: HomeAssistant, regions: dict[str, str]) -> None:
        """Create the collector."""
        self.hass = hass
        self.regions = regions
        self._store: Store[dict[str, Any]] = Store(hass, 1, _KEY)
        self._memory: dict[str, dict[str, Any]] = {}
        self.failures = 0
        self.last_success: str | None = None

    async def async_load(self) -> None:
        """Load the persisted dedup memory."""
        saved = await self._store.async_load() or {}
        self._memory = {
            code: saved.get(code) or core.new_memory() for code in self.regions
        }

    async def _fetch(self) -> Any:
        session = async_get_clientsession(self.hass)
        async with session.get(
            core.FEED_URL, timeout=aiohttp.ClientTimeout(total=30)
        ) as resp:
            if resp.status != 200:  # noqa: PLR2004
                msg = f"HTTP {resp.status}"
                raise RuntimeError(msg)
            return await resp.json(content_type=None)

    async def async_refresh(self) -> dict[str, Any]:
        """Fetch, evaluate and publish. Never clears state on a failure."""
        now = dt_util.now()
        tz = now.tzinfo
        try:
            data = await self._fetch()
            results = {code: core.parse_feed(data, code, tz) for code in self.regions}
        except Exception as err:  # noqa: BLE001 - any failure means "unknown"
            self.failures += 1
            LOGGER.warning("MeteoAlarm feed unavailable: %s", err)
            self._publish_error(now, str(err))
            return {"ok": False, "error": str(err)}

        self.failures = 0
        self.last_success = now.isoformat()
        summary: dict[str, Any] = {"ok": True, "regions": {}}
        for code, name in self.regions.items():
            parsed = results[code]
            active = core.resolve_active(parsed, now)
            events, self._memory[code] = core.evaluate(
                self._memory.get(code) or core.new_memory(),
                active,
                parsed,
                code,
                name,
                now,
            )
            self._publish_region(code, name, active, now)
            for event in events:
                self.hass.bus.async_fire(EVENT_WARNING, event)
            summary["regions"][code] = {
                "active": len(active),
                "events": [e["kind"] for e in events],
            }
        self._store.async_delay_save(lambda: self._memory, 10)
        self.hass.states.async_set(
            SOURCE_ENTITY,
            "ok",
            {
                "friendly_name": "MeteoAlarm izvor",
                "last_success": self.last_success,
                "source": core.FEED_URL,
                "regions": self.regions,
                "alerts_in_feed": results[next(iter(results))]["total"],
                "ignored_non_actual": sum(
                    r["ignored_non_actual"] for r in results.values()
                ),
            },
        )
        return summary

    def _publish_region(
        self, code: str, name: str, active: list[dict[str, Any]], now: Any
    ) -> None:
        top = active[0] if active else None
        attrs: dict[str, Any] = {
            "friendly_name": f"Upozorenja {name}",
            "region": name,
            "emma_id": code,
            "source_ok": True,
            "level": top["level"] if top else 0,
            "count": len(active),
            "warnings": [
                {**core.public(w), "text": core.short_text(name, w)}
                for w in active[:_MAX_ATTR_WARNINGS]
            ],
            "text": core.short_text(name, top) if top else f"{name}: nema upozorenja.",
            "last_update": now.isoformat(),
            "attribution": "MeteoAlarm / RHMZ Srbije",
        }
        state = core.LEVEL_NAMES.get(top["level"]) if top else "nema upozorenja"
        self.hass.states.async_set(region_entity(code), state, attrs)

    def _publish_error(self, now: Any, error: str) -> None:
        """Unknown, never "no danger": keep it clearly different."""
        self.hass.states.async_set(
            SOURCE_ENTITY,
            "greška",
            {
                "friendly_name": "MeteoAlarm izvor",
                "error": error,
                "last_attempt": now.isoformat(),
                "last_success": self.last_success,
                "failures": self.failures,
                "text": core.NO_DATA_TEXT,
            },
        )
        for code, name in self.regions.items():
            old = self.hass.states.get(region_entity(code))
            attrs = dict(old.attributes) if old else {"region": name, "emma_id": code}
            attrs.update(
                source_ok=False,
                level=None,
                text=core.NO_DATA_TEXT,
                friendly_name=f"Upozorenja {name}",
            )
            self.hass.states.async_set(region_entity(code), "nepoznato", attrs)


def _simulate(call: ServiceCall) -> dict[str, Any]:
    """Run the parser and engine on supplied test data. No side effects."""
    now = (
        dt_util.parse_datetime(call.data["now"]) if call.data.get("now") else None
    ) or dt_util.now()
    tz = now.tzinfo
    code = call.data.get("emma_id", "RS003")
    name = call.data.get("region_name", "Beograd")
    parsed = core.parse_feed(call.data["feed"], code, tz)
    active = core.resolve_active(parsed, now)
    events, mem = core.evaluate(
        call.data.get("memory") or core.new_memory(), active, parsed, code, name, now
    )
    return {
        "active": [core.public(a) for a in active],
        "events": events,
        "memory": mem,
        "text": core.short_text(name, active[0])
        if active
        else f"{name}: nema upozorenja.",
    }


async def _install_pack(hass: HomeAssistant) -> None:
    """Install the Echo Show / Telegram automations and the voice script."""
    try:
        s_changed, a_changed = await hass.async_add_executor_job(
            _merge_pack, hass, "", _PACK
        )
        if s_changed:
            await hass.services.async_call("script", "reload", blocking=True)
        if a_changed:
            await hass.services.async_call("automation", "reload", blocking=True)
        LOGGER.info(
            "HGA weather pack installed (scripts changed=%s, automations changed=%s)",
            s_changed,
            a_changed,
        )
    except Exception:
        LOGGER.exception("HGA weather pack install failed")


async def async_start_weather(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Start the collector, register services and schedule polling."""
    try:
        intel = WeatherIntel(hass, dict(core.DEFAULT_REGIONS))
        await intel.async_load()
        hass.data[_DATA_KEY] = intel

        if not hass.services.has_service(DOMAIN, SERVICE_REFRESH):

            async def _refresh(_: ServiceCall) -> dict[str, Any]:
                return await hass.data[_DATA_KEY].async_refresh()

            async def _sim(call: ServiceCall) -> dict[str, Any]:
                return _simulate(call)

            hass.services.async_register(
                DOMAIN,
                SERVICE_REFRESH,
                _refresh,
                supports_response=SupportsResponse.OPTIONAL,
            )
            hass.services.async_register(
                DOMAIN,
                SERVICE_SIMULATE,
                _sim,
                schema=vol.Schema(
                    {
                        vol.Required("feed"): dict,
                        vol.Optional("now"): str,
                        vol.Optional("memory"): dict,
                        vol.Optional("emma_id"): str,
                        vol.Optional("region_name"): str,
                    }
                ),
                supports_response=SupportsResponse.ONLY,
            )

        async def _tick(_: Any) -> None:
            await intel.async_refresh()

        entry.async_on_unload(async_track_time_interval(hass, _tick, POLL))
        await _install_pack(hass)
        await intel.async_refresh()
    except Exception:
        LOGGER.exception("HGA weather intelligence failed to start")
