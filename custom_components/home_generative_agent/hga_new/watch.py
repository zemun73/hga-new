"""
Fault watch: the brain tells you when a device stays down, and after an update.

Every 15 minutes it looks at which devices have (nearly) all their entities
``unavailable``. A device that stays down for an hour is reported once on
Telegram, and again as recovered when it comes back. After Home Assistant
itself was updated it sends one short check of what is running. It only
reads states and sends through the Tool Gateway (``notify.send_message``, a
recommendation-level tool); it never touches a device. Entities Home
Assistant only remembers (``restored``), phones, players and TVs that are
often switched off are not faults and are left out.
"""

# ruff: noqa: RUF001
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from homeassistant.const import __version__ as HA_VERSION  # noqa: N812
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.storage import Store

from .report import MAX_CHARS, _clean, telegram_notifier
from .types import AgentIdentity, PermissionLevel, ToolCall, new_task_id

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .runtime import HgaNewRuntime

LOGGER = logging.getLogger(__name__)

STORAGE_KEY = "home_generative_agent.hga_new_fault_watch"
STORAGE_VERSION = 1
IDENTITY = AgentIdentity("watch", PermissionLevel.RECOMMENDATION)
INTERVAL_S = 900.0
START_GRACE_S = 600.0  # integrations are still loading after a restart
MIN_DOWN_S = 3600.0
DOWN_SHARE = 0.8  # share of a device's entities that must be unavailable
ASK_EVERY_S = 1800.0  # the model is asked about the same fault at most this often
HOLD_MAX_S = 6 * 3600.0  # a held-back fault is reported after this long anyway
QUIET_FROM, QUIET_TO = 23, 7  # no messages in between; they wait until morning
MAX_LISTED = 4
# Devices by name that are normally off (the PC) are not faults either.
IGNORE_NAMES = frozenset({"pc"})
# Devices that are normally off or carried around are not faults.
IGNORE_PLATFORMS = frozenset(
    {
        "mobile_app",
        "music_assistant",
        "samsungtv",
        "samsungtv_custom",
        "dlna_dmr",
        "dlna_dms",
        "cast",
        "wake_on_lan",
    }
)


@dataclass(slots=True)
class Row:
    """One entity, as the watch needs it."""

    group: str
    name: str
    down: bool
    since: datetime | None = None


def faulty_groups(
    rows: list[Row], now: datetime, min_down_s: float = MIN_DOWN_S
) -> dict[str, dict[str, Any]]:
    """Return the devices down long enough: key -> name, since, entities."""
    groups: dict[str, list[Row]] = {}
    for r in rows:
        groups.setdefault(r.group, []).append(r)
    out: dict[str, dict[str, Any]] = {}
    for key, items in groups.items():
        down = [r for r in items if r.down]
        if not down or len(down) / len(items) < DOWN_SHARE:
            continue
        since = min((r.since for r in down if r.since), default=None)
        if since is None or (now - since).total_seconds() < min_down_s:
            continue
        out[key] = {
            "name": items[0].name,
            "since": since.isoformat(),
            "entities": len(down),
        }
    return out


def down_keys(rows: list[Row]) -> set[str]:
    """
    Return the devices that are down right now, however briefly.

    A restart makes every state ``unavailable`` again with a fresh timestamp, so
    a reported fault looks young for an hour. It is only "back" when it really
    answers again, never because its timestamp restarted.
    """
    groups: dict[str, list[Row]] = {}
    for r in rows:
        groups.setdefault(r.group, []).append(r)
    return {
        key
        for key, items in groups.items()
        if sum(1 for r in items if r.down) / len(items) >= DOWN_SHARE
    }


def collect_rows(hass: HomeAssistant) -> list[Row]:
    """Read every entity's state next to its device (read-only)."""
    ents = er.async_get(hass)
    devs = dr.async_get(hass)
    rows: list[Row] = []
    for e in ents.entities.values():
        if e.disabled_by is not None or e.platform in IGNORE_PLATFORMS:
            continue
        st = hass.states.get(e.entity_id)
        if st is None or st.attributes.get("restored"):
            continue
        dev = devs.async_get(e.device_id) if e.device_id else None
        group = e.device_id or f"{e.platform}:{e.config_entry_id}"
        name = (
            ((dev.name_by_user or dev.name) if dev else None)
            or e.original_name
            or e.platform
        )
        if str(name).strip().lower() in IGNORE_NAMES:
            continue
        rows.append(Row(group, str(name), st.state == "unavailable", st.last_changed))
    return rows


def _when(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%d.%m. %H:%M")
    except ValueError:
        return iso


def compose_faults(
    new: dict[str, dict[str, Any]], back: list[str], total_down: int
) -> str:
    """Write the message for new faults and recoveries."""
    lines = ["🔧 HGA – Kvar uređaja"]
    items = list(new.values())
    lines.extend(
        f"• {_clean(i['name'], 40)}: nedostupan od {_when(i['since'])} "
        f"({i['entities']} entiteta)"
        for i in items[:MAX_LISTED]
    )
    if len(items) > MAX_LISTED:
        lines.append(f"• i još {len(items) - MAX_LISTED}")
    if back:
        lines.append("✅ Vratilo se: " + ", ".join(_clean(b, 30) for b in back[:3]))
    lines.append(f"Ukupno nedostupnih uređaja: {total_down}.")
    text = "\n".join(lines)
    return text if len(text) <= MAX_CHARS else text[: MAX_CHARS - 1] + "…"


def compose_update(old: str, new: str, status: str, down: int) -> str:
    """Write the one check sent after Home Assistant itself was updated."""
    return (
        "🔄 HGA – Provera posle ažuriranja\n"
        f"• Home Assistant: {old} → {new}\n"
        f"• Mozak: {status}\n"
        f"• Nedostupnih uređaja: {down}"
    )


class FaultWatch:
    """Remember what is down, and tell once when it starts and when it ends."""

    def __init__(self, hass: HomeAssistant, runtime: HgaNewRuntime) -> None:
        """Bind to the runtime."""
        self._hass = hass
        self._rt = runtime
        self._store: Store = Store(hass, STORAGE_VERSION, STORAGE_KEY)
        self.state: dict[str, Any] = {}
        self.last_text: str | None = None
        self._busy = False
        self._asked: dict[str, float] = {}
        self._held: set[str] = set()
        self.ai_note: dict[str, Any] = {}

    async def async_load(self) -> None:
        """Load what was already reported."""
        data = await self._store.async_load()
        self.state = data if isinstance(data, dict) else {}

    def _save(self) -> None:
        self._store.async_delay_save(lambda: dict(self.state), 1)

    def quiet(self, now: datetime) -> bool:
        """Return whether it is night (messages wait for the morning)."""
        return now.hour >= QUIET_FROM or now.hour < QUIET_TO

    async def check(self, now: datetime) -> dict[str, Any]:
        """Scan once; send what is new. Returns what happened."""
        if self._busy:
            return {"sent": False, "reason": "provera je u toku"}
        self._busy = True
        try:
            return await self._check(now)
        finally:
            self._busy = False

    async def _check(self, now: datetime) -> dict[str, Any]:
        rows = collect_rows(self._hass)
        faults = faulty_groups(rows, now)
        still_down = down_keys(rows)
        reported: dict[str, dict[str, Any]] = self.state.setdefault("reported", {})
        new = {k: v for k, v in faults.items() if k not in reported}
        new = await self._ai_filter(new, now)
        gone = [k for k in reported if k not in faults and k not in still_down]
        back = [reported[k]["name"] for k in gone]
        update = self._update_text(len(faults))
        if self.quiet(now) or not (new or back or update):
            return {"sent": False, "reason": "nema ničeg novog ili je noć"}
        texts = []
        if update:
            texts.append(update)
        if new or back:
            texts.append(compose_faults(new, back, len(faults)))
        sent = await self._send("\n\n".join(texts)[:MAX_CHARS])
        if sent["sent"]:
            reported.update(new)
            for key in gone:
                reported.pop(key)
            self.state["core_version"] = HA_VERSION
            self._save()
        return sent

    async def _ai_filter(
        self, new: dict[str, dict[str, Any]], now: datetime
    ) -> dict[str, dict[str, Any]]:
        """Let the model hold back faults not worth a message (never for long)."""
        from .climate_brain import ask_json, parse_json_object  # noqa: PLC0415

        if not new or getattr(self._rt, "router", None) is None:
            return new
        asked: dict[str, float] = self._asked
        ts = now.timestamp()
        fresh = {k: v for k, v in new.items() if ts - asked.get(k, 0.0) >= ASK_EVERY_S}
        held = {k for k in new if k not in fresh and k in self._held}
        if fresh:
            lines = "\n".join(
                f"- {k}: {_clean(v['name'], 40)}, nedostupan od {_when(v['since'])}, "
                f"{v['entities']} entiteta"
                for k, v in fresh.items()
            )
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Kućni asistent je našao uređaje koji su nedostupni. Odluči "
                        "koji zaslužuju poruku vlasniku na Telegram odmah (važni "
                        "uređaji: senzori, uređaji za bezbednost i klimu, mnogo "
                        "entiteta odjednom), a koji mogu da sačekaju (sitni, "
                        "povremeno nedostupni uređaji, pojedinačna sijalica ili "
                        "TV). Ako sumnjaš, pošalji. "
                        'Vrati SAMO JSON: {"send": [ključevi], "why": "kratko"}'
                    ),
                },
                {"role": "user", "content": lines + "\nOdgovori ODMAH samo JSON."},
            ]
            try:
                routed, _e = await ask_json(self._rt.router, messages, 25.0)
            except Exception:
                LOGGER.debug("watch: AI filter failed", exc_info=True)
                return new
            raw = parse_json_object(routed.result.text or "") if routed else None
            send = raw.get("send") if raw else None
            if not isinstance(send, list):
                return new  # no usable answer: tell everything, as before
            for k in fresh:
                asked[k] = ts
                if k in send:
                    self._held.discard(k)
                else:
                    self._held.add(k)
            self.ai_note = {"why": str((raw or {}).get("why", ""))[:160]}
        out = {}
        for k, v in new.items():
            if k in self._held and k in (held | set(fresh)):
                try:
                    age = (now - datetime.fromisoformat(v["since"])).total_seconds()
                except ValueError:
                    age = HOLD_MAX_S
                if age < HOLD_MAX_S:
                    continue  # held back for now; reported at the latest after 6 h
            out[k] = v
        return out

    def _update_text(self, down: int) -> str | None:
        old = self.state.get("core_version")
        if old is None:
            self.state["core_version"] = HA_VERSION  # first run: just remember
            self._save()
            return None
        if old == HA_VERSION:
            return None
        health = self._rt.health.report() if self._rt.health is not None else None
        status = health["status"] if health else "nepoznato"
        return compose_update(old, HA_VERSION, status, down)

    async def _send(self, text: str) -> dict[str, Any]:
        entity, why = telegram_notifier(self._hass)
        if entity is None:
            return self._failed(why)
        self.last_text = text
        res = await self._rt.gateway.async_execute(
            IDENTITY,
            ToolCall(
                "notify",
                "send_message",
                [entity],
                {"title": "HGA – Provera", "message": text},
                task_id=new_task_id(),
                reason="fault watch",
            ),
        )
        if not res.ok:
            return self._failed(f"{res.outcome.value}: {res.detail}"[:200])
        self.state.pop("last_error", None)
        self._rt.audit.record("fault_watch_sent", chars=len(text))
        return {"sent": True, "chars": len(text)}

    def _failed(self, reason: str) -> dict[str, Any]:
        self.state["last_error"] = reason
        self._save()
        self._rt.audit.record("fault_watch_failed", reason=reason)
        LOGGER.warning("Fault watch message not sent: %s", reason)
        return {"sent": False, "reason": reason}

    def status(self) -> dict[str, Any]:
        """Return what the status service shows."""
        reported = self.state.get("reported", {})
        return {
            "reported_down": {k: v["name"] for k, v in reported.items()},
            "core_version": self.state.get("core_version"),
            "last_error": self.state.get("last_error"),
            "ai_held": sorted(self._held),
            "ai_note": self.ai_note,
        }
