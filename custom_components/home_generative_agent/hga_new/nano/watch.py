"""
Let Nano watch the house and remember what it saw.

Every five minutes (and at once for a safety sensor) the watch notes what left
the normal range: air, temperature, humidity, a device that stays down, a light
left on in an empty house. Each event is judged twice, by the fixed rules and by
the Nano model, and both answers go to its own journal. It only reads states: it
calls no service, sends no message and writes nothing to the HGA memory.
"""

from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING, Any

import aiohttp
from homeassistant.const import EVENT_STATE_CHANGED
from homeassistant.core import Event, callback
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from ..watch import collect_rows, faulty_groups  # noqa: TID252
from .core import SAFETY, NanoBrain, rules
from .tiny import decode, encode

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from datetime import datetime

    from homeassistant.core import HomeAssistant

LOGGER = logging.getLogger(__name__)

# The HGA Nano app on Home Assistant's internal network; no host port is used.
NANO_URL = "http://99d1e09d-hga-nano:8080/completion"
STORAGE_KEY = "home_generative_agent.hga_new_nano_journal"
STORAGE_VERSION = 1
INTERVAL_S = 300.0
TIMEOUT_S = 90.0  # nobody waits; the first question after a start takes ~50 s
JOURNAL_MAX = 300
MEMORY_DAYS = 7
LEFT_ON_MIN = 60
# (low, high) outside which a room value is worth noting.
LIMITS: dict[str, tuple[float | None, float]] = {
    "pm25": (None, 35.0),
    "temperature": (17.0, 26.0),
    "humidity": (30.0, 65.0),
}
_TOPIC = {"pm25": "air", "temperature": "climate", "humidity": "humidity"}
_SAFETY_CLASS = {
    "smoke": "smoke",
    "gas": "gas",
    "moisture": "water_leak",
    "carbon_monoxide": "carbon_monoxide",
}


def limit_event(kind: str, entity: str, raw: str) -> dict[str, Any] | None:
    """Return the event for a value outside its limits, else None."""
    try:
        value = float(raw)
    except ValueError:
        return None
    low, high = LIMITS[kind]
    if value > high:
        name, limit = "above_limit", high
    elif low is not None and value < low:
        name, limit = "below_limit", low
    else:
        return None
    return {
        "entity": entity,
        "topic": _TOPIC[kind],
        "event": name,
        "value": value,
        "limit": limit,
    }


async def ask_line(hass: HomeAssistant, line: str) -> str:
    """Send one line to the local llama.cpp server and return its answer."""
    body = {"prompt": line, "temperature": 0, "n_predict": 8, "stop": ["\n"]}
    try:
        async with async_get_clientsession(hass).post(
            NANO_URL, json=body, timeout=aiohttp.ClientTimeout(total=TIMEOUT_S)
        ) as response:
            response.raise_for_status()
            data = await response.json()
        return str(data["content"])
    except aiohttp.ClientError as err:
        raise OSError(str(err)) from err
    except (KeyError, TypeError) as err:
        msg = "unexpected answer from the Nano server"
        raise ValueError(msg) from err


def http_ask(
    hass: HomeAssistant,
) -> Callable[[list[dict[str, str]], dict[str, Any]], Awaitable[str]]:
    """
    Return the question function for the event watch.

    The fine-tuned model reads one short line, not the examples and the schema,
    so only the last message (the event) is used.
    """

    async def ask(messages: list[dict[str, str]], _schema: dict[str, Any]) -> str:
        answer = decode(
            await ask_line(hass, encode(json.loads(messages[-1]["content"])))
        )
        if answer is None:
            msg = "the Nano model gave no known answer"
            raise ValueError(msg)
        return json.dumps({"action": answer[0], "task": answer[1], "confidence": 1})

    return ask


class NanoWatch:
    """Notice events, ask rules and Nano, and keep a journal."""

    def __init__(
        self,
        hass: HomeAssistant,
        brain: NanoBrain,
        rooms: dict[str, str | None],
    ) -> None:
        """``rooms`` maps pm25, temperature and humidity to their sensors."""
        self._hass = hass
        self._brain = brain
        self._rooms = {k: v for k, v in rooms.items() if v}
        self._store: Store = Store(hass, STORAGE_VERSION, STORAGE_KEY)
        self._active: set[str] = set()  # episodes already written down
        self._busy = False
        self.journal: list[dict[str, Any]] = []
        self.counts = {"agree": 0, "differ": 0, "no_answer": 0, "safety": 0}
        self.listeners: list[Callable[[], None]] = []

    async def async_load(self) -> None:
        """Load the journal."""
        data = await self._store.async_load()
        if isinstance(data, dict):
            self.journal = list(data.get("journal") or [])
            self.counts.update(data.get("counts") or {})
            self._active = set(data.get("active") or [])

    def _save(self) -> None:
        self._store.async_delay_save(
            lambda: {
                "journal": self.journal,
                "counts": self.counts,
                "active": sorted(self._active),
            },
            5,
        )

    def async_listen(self) -> Callable[[], None]:
        """Listen for safety sensors; return the function that stops it."""
        return self._hass.bus.async_listen(
            EVENT_STATE_CHANGED,  # pyright: ignore[reportArgumentType]
            self._on_state,
        )

    @callback
    def _on_state(self, event: Event) -> None:
        state = event.data.get("new_state")
        old = event.data.get("old_state")
        if state is not None:
            self._react(state.entity_id, state.state)
        if state is None or state.domain != "binary_sensor" or state.state != "on":
            return
        kind = _SAFETY_CLASS.get(str(state.attributes.get("device_class")))
        if kind is None or (old is not None and old.state == "on"):
            return
        self.counts["safety"] += 1
        record = {"entity": state.entity_id, "topic": "safety", "event": kind}
        self._write(dt_util.now(), record, None, 0.0)

    def _react(self, entity: str, value: str) -> None:
        """Look at once when a room value newly leaves its range."""
        for kind, sensor in self._rooms.items():
            if sensor != entity or self._busy:
                continue
            event = limit_event(kind, entity, value)
            if event and f"{event['event']}|{entity}" not in self._active:
                self._hass.async_create_task(self.check(dt_util.now()))

    def current(self, now: datetime) -> dict[str, dict[str, Any]]:
        """Return what is out of the normal range right now, by episode key."""
        found: dict[str, dict[str, Any]] = {}
        for kind, entity in self._rooms.items():
            state = self._hass.states.get(entity)
            event = limit_event(kind, entity, state.state) if state else None
            if event:
                found[f"{event['event']}|{entity}"] = event
        for key, fault in faulty_groups(collect_rows(self._hass), now).items():
            found[f"unavailable|{key}"] = {
                "entity": fault["name"],
                "topic": "device",
                "event": "unavailable",
                "minutes": 60,
            }
        home = self._hass.states.get("zone.home")
        if home is not None and home.state == "0":
            for state in self._hass.states.async_all("light"):
                minutes = (now - state.last_changed).total_seconds() / 60
                if state.state == "on" and minutes >= LEFT_ON_MIN:
                    found[f"left_on|{state.entity_id}"] = {
                        "entity": state.entity_id,
                        "topic": "light",
                        "event": "left_on",
                        "minutes": LEFT_ON_MIN,
                        "anyone_home": False,
                    }
        return found

    def times_before(self, entity: str, name: str, now: datetime) -> int:
        """Return how often this happened in the last week, from the journal."""
        cutoff = now.timestamp() - MEMORY_DAYS * 86400
        return sum(
            1
            for r in self.journal
            if r["at"] >= cutoff and r["entity"] == entity and r["event"] == name
        )

    async def check(self, now: datetime) -> int:
        """Look once; judge and record what is new. Returns how many."""
        if self._busy:
            return 0
        self._busy = True
        try:
            found = self.current(now)
            new = [k for k in found if k not in self._active]
            self._active &= set(found)  # an ended episode may start again
            for key in new:
                event = dict(found[key])
                seen = self.times_before(event["entity"], event["event"], now)
                event["times"] = seen + 1
                start = time.monotonic()
                answer = await self._brain.decide(event)
                seconds = time.monotonic() - start
                self._active.add(key)
                self._write(
                    now, event, answer if answer.source == "model" else None, seconds
                )
            if not new:
                self._save()
            return len(new)
        finally:
            self._busy = False

    def _write(
        self,
        now: datetime,
        event: dict[str, Any],
        nano: Any,
        seconds: float,
    ) -> None:
        fixed = rules(event)
        if event["event"] not in SAFETY:
            if nano is None:
                self.counts["no_answer"] += 1
            elif (nano.action, nano.task) == (fixed.action, fixed.task):
                self.counts["agree"] += 1
            else:
                self.counts["differ"] += 1
        self.journal.append(
            {
                "at": int(now.timestamp()),
                "entity": event["entity"],
                "event": event["event"],
                "value": event.get("value"),
                "times": event.get("times", 1),
                "rules": f"{fixed.action}/{fixed.task}",
                "nano": f"{nano.action}/{nano.task}" if nano else None,
                "seconds": round(seconds, 1),
            }
        )
        del self.journal[:-JOURNAL_MAX]
        self._save()
        for listener in self.listeners:
            listener()


__all__ = ["NanoBrain", "NanoWatch", "http_ask", "limit_event"]
