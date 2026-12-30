"""
"Zašto si ugasio klimu", "ko je upalio svetlo": who changed a device and why.

Read-only. The answer is read out of the audit log, where the gateway writes
every command with its agent and reason, and compared with the last change of
the device: what the brain did not do is said to be somebody else's. Nothing is
guessed: without a record the answer says so.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util

from .memory.semantic import fold
from .orchestrator import BrainReply
from .tv import TV_ON_SCRIPT

if TYPE_CHECKING:
    from datetime import datetime

    from homeassistant.core import HomeAssistant, State

    from .gateway.audit import AuditLog

_ASKS = re.compile(r"\b(?:zasto|zbog cega|sto si|sto je|ko je)\b")
_NOT = re.compile(r"\b(?:nije|nisi|nisam|nisu|nece|neces|ne)\b")
_OFF = re.compile(
    r"\b(?:ugasi|iskljuci|pogasi|zaustavi|pauzira)(?:o|la|li|lo|le)\b|\bugasen\w*\b"
)
_ON = re.compile(r"\b(?:upali|ukljuci|popali|pusti)(?:o|la|li|lo|le)\b|\bupaljen\w*\b")
_OTHER = re.compile(
    r"\b(?:pojaca|smanji|utisa|promeni|prigusi|spusti|podesi)(?:o|la|li|lo|le)\b"
)
# what the sentence calls a device -> its domain
_DEVICES = (
    (re.compile(r"\bklim\w*"), "climate", "Klima"),
    (re.compile(r"\bprecistac\w*|\bprecisciva\w*"), "fan", "Prečišćivač"),
    (re.compile(r"\bovlaziva\w*"), "humidifier", "Ovlaživač"),
    (re.compile(r"\b(?:tv|televizor\w*)\b"), "tv", "Televizor"),
    (re.compile(r"\b(?:muzik\w*|pojacal\w*|strimer\w*)"), "music", "Muzika"),
    (re.compile(r"\b(?:svetl\w*|lamp\w*)"), "light", "Svetlo"),
)
# words that name one light or a room, as they stand in names and areas
_PLACES = ("kuhinj", "hodni", "slik", "radn", "glavn", "krevet", "dnevn")
_DONE = ("executed", "verified")
_AT_ONCE_S = 20.0  # a change this close to a command is that command
_STARTING_S = 300.0  # after a start every device "changes" once
_TV = re.compile(r"\b(?:tv|samsung|televizor)")
_MUSIC = re.compile(r"strimer|pojacal")
_WHO = {
    "music": "tvoja komanda za muziku",
    "warmth": "tvoja, rekao si da ti je hladno",
    "night": "noćni režim",
    "iceman": "veliki model",
    "nano_media": "Nano",
}
_VERBS = {
    "turn_on": "uključeno",
    "turn_off": "isključeno",
    "set_temperature": "podešena temperatura",
    "set_fan_mode": "podešen ventilator",
    "set_percentage": "podešena jačina",
    "volume_set": "podešen zvuk",
    "media_pause": "pauzirano",
    "media_stop": "zaustavljeno",
    "media_play": "pušteno",
    "play_media": "pušteno",
}


def _way(rec: dict[str, Any]) -> str | None:
    """Return "on" / "off" for a command that switches, else None."""
    service = str(rec.get("tool", "")).partition(".")[2]
    data = rec.get("data") or {}
    if service == "set_hvac_mode":
        return "off" if data.get("hvac_mode") == "off" else "on"
    if service == "set_percentage":
        return "off" if data.get("percentage") == 0 else None
    return {
        "turn_on": "on",
        "turn_off": "off",
        "play_media": "on",
        "media_play": "on",
        "media_pause": "off",
        "media_stop": "off",
    }.get(service)


def _asked_way(text: str) -> str | None:
    if _OFF.search(text):
        return "off"
    return "on" if _ON.search(text) else None


def who(rec: dict[str, Any]) -> str:
    """Name who decided a recorded command."""
    reason, origin = str(rec.get("reason") or ""), str(rec.get("origin") or "")
    if reason.startswith("Nano"):
        return "Nano"
    if reason.startswith("AI:"):
        return "veliki model"
    if "voice" in origin or reason.startswith("Glasovna naredba"):
        return "tvoja, glasom"
    return _WHO.get(str(rec.get("agent")), "pravila kuće")


def _when(ts: datetime) -> str:
    local = dt_util.as_local(ts)
    day = "" if local.date() == dt_util.now().date() else f"{local:%d.%m.} "
    return f"{day}u {local:%H:%M}"


class WhyAgent:
    """Answers who switched a device, and why, from the audit log."""

    def __init__(self, hass: HomeAssistant, audit: AuditLog) -> None:
        """Bind to Home Assistant and the audit log."""
        self._hass = hass
        self._audit = audit
        self._since = dt_util.utcnow().timestamp() + _STARTING_S

    def wants(self, text: str) -> bool:
        """Return whether the sentence asks who or what changed a device."""
        f = fold(text)
        return bool(
            _ASKS.search(f)
            and not _NOT.search(f)
            and (_OFF.search(f) or _ON.search(f) or _OTHER.search(f))
            and any(rx.search(f) for rx, _d, _n in _DEVICES)
        )

    def _names(self, state: State) -> str:
        """Return the names and the area of an entity, folded."""
        entry = er.async_get(self._hass).async_get(state.entity_id)
        area_id = entry.area_id if entry else None
        if entry and area_id is None and entry.device_id:
            device = dr.async_get(self._hass).async_get(entry.device_id)
            area_id = device.area_id if device else None
        area = ar.async_get(self._hass).async_get_area(area_id) if area_id else None
        return fold(
            f"{state.entity_id} {state.name} {area.name if area else ''}"
        ).replace("_", " ")

    def _devices(self, text: str, kind: str) -> list[State]:
        """Return the devices the sentence is about."""
        domain = "media_player" if kind in ("tv", "music") else kind
        found = self._hass.states.async_all(domain)
        if domain == "media_player":
            rx = _TV if kind == "tv" else _MUSIC
            return [s for s in found if rx.search(self._names(s))]
        places = [p for p in _PLACES if re.search(rf"\b{p}", text)]
        if kind != "light" or not places:
            return found
        return [s for s in found if all(p in self._names(s) for p in places)]

    async def run(self, text: str) -> BrainReply:
        """Return who changed the device last, when and why."""
        f = fold(text)
        kind, name = next((d, n) for rx, d, n in _DEVICES if rx.search(f))
        way = _asked_way(f)
        states = {s.entity_id: s for s in self._devices(f, kind)}
        volume = kind == "music" and way is None
        ids = set(states) | ({TV_ON_SCRIPT} if kind == "tv" else set())
        rec = self._last(ids, way, "volume_set" if volume else None)
        outside = self._outside(states, way, rec)
        if outside is not None:
            if kind == "light":
                name = outside.name
            by = (
                "neko iz aplikacije"
                if outside.context.user_id
                else "ručno, daljinskim, automatizacijom ili se uređaj sam javio"
            )
            return BrainReply(
                handled=True,
                text=f"{name}: nisam ja. Promenjeno je "
                f"{_when(outside.last_changed)}, {by}.",
                data={"entity": outside.entity_id, "by": "outside"},
            )
        if rec is None:
            return BrainReply(
                handled=True,
                text=f"{name}: u dnevniku nemam zapis da sam to uradio.",
                ok=False,
            )
        entity = next((e for e in rec.get("entities") or [] if e in states), "")
        if kind == "light" and entity:
            name = states[entity].name
        service = str(rec.get("tool", "")).partition(".")[2]
        verb = _VERBS.get(service) or (
            "isključeno" if _way(rec) == "off" else "uključeno"
        )
        reason = str(rec.get("reason") or "").removeprefix("Nano: ")
        reason = reason.removeprefix("AI: ").strip(" .")
        why = f" Razlog: {reason}." if reason else ""
        ts = dt_util.parse_datetime(str(rec["ts"])) or dt_util.utcnow()
        return BrainReply(
            handled=True,
            text=f"{name}: {verb} {_when(ts)}. Odluka: {who(rec)}.{why}",
            data={"entity": entity, "by": who(rec)},
        )

    def _last(
        self, entities: set[str], way: str | None, service: str | None
    ) -> dict[str, Any] | None:
        """Return the newest command on these devices, in the asked direction."""
        for rec in reversed(self._audit.records(limit=10**6)):
            if (
                rec.get("event") in _DONE
                and entities & set(rec.get("entities") or [])
                and (way is None or _way(rec) == way)
                and (service is None or str(rec.get("tool")).endswith(service))
            ):
                return rec
        return None

    def _outside(
        self, states: dict[str, State], way: str | None, rec: dict[str, Any] | None
    ) -> State | None:
        """Return the device that somebody else switched after the brain did."""
        if way is None:
            return None
        ts = dt_util.parse_datetime(str(rec["ts"])) if rec else None
        now_so = [
            s
            for s in states.values()
            if s.state not in ("unavailable", "unknown")
            and s.last_changed.timestamp() > self._since
            and (s.state in ("off", "idle", "paused", "standby")) == (way == "off")
        ]
        if not now_so:
            return None
        newest = max(now_so, key=lambda s: s.last_changed)
        if ts is None:
            return newest
        late = (newest.last_changed - ts).total_seconds() > _AT_ONCE_S
        return newest if late else None
