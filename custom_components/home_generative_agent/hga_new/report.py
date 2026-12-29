"""
Daily Telegram report: one message at 20:00 (Europe/Belgrade) about the last 24 h.

Everything in it is counted from what the brain really recorded (the audit
trail, the memory, the health supervisor, the planner). Where there is nothing,
it says so; nothing is guessed. The message goes out through the Tool Gateway
(``notify.send_message``, a recommendation-level tool) and is claimed as sent
only when the Gateway reports that the call ran. The day is marked as done
only after a real send, and the mark is stored, so a restart cannot send it
twice.
"""

# ruff: noqa: RUF001
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.storage import Store

from . import refs
from .gateway.audit import redact_text
from .types import AgentIdentity, PermissionLevel, ToolCall, new_task_id, utcnow

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .runtime import HgaNewRuntime

LOGGER = logging.getLogger(__name__)

STORAGE_KEY = "home_generative_agent.hga_new_daily_report"
STORAGE_VERSION = 1
REPORT_HOUR = 20
CATCH_UP_MIN = 180  # after a restart, still send today's report until 23:00
REPORT_BUDGET_POOL = "daily-report"  # its own hourly budget (set in the runtime)
REPORT_POOL_LIMIT = 4
RETRY_S = 600.0  # one retry after a failed send
WINDOW_H = 24.0
IDENTITY = AgentIdentity("reporter", PermissionLevel.RECOMMENDATION)
TITLE = "HGA – Dnevni izveštaj"
NOTHING = "Nema zabeleženih aktivnosti."
GOOD = {"executed", "verified"}
BAD = {"failed", "verification_failed"}
ENGINE_EVENTS = {"lights", "kitchen", "hallway_light", "picture_light", "environment"}
_MAX_LISTED = 3
MAX_CHARS = 480  # the Tool Gateway refuses a text field over 500 characters
_MAX_TEXT = 90
# Telegram's Markdown mode breaks on these, and entity ids are full of "_".
_STRIP = str.maketrans({"_": " ", "*": "", "`": "", "[": "(", "]": ")"})


def _clean(text: Any, limit: int = _MAX_TEXT) -> str:
    out = redact_text(str(text)).translate(_STRIP).replace("\n", " ").strip()
    return out if len(out) <= limit else out[: limit - 1] + "…"


def _ts(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


@dataclass
class Facts:
    """What really happened in the window (all counted, none guessed)."""

    day: str
    window_h: float = WINDOW_H
    covered_h: float | None = None  # shorter than the window: the log is younger
    routed: dict[str, int] = field(default_factory=dict)
    logic_decisions: dict[str, int] = field(default_factory=dict)
    engine_actions: dict[str, int] = field(default_factory=dict)
    tasks_ok: int = 0
    tasks_failed: int = 0
    executed: dict[str, int] = field(default_factory=dict)
    failed: list[str] = field(default_factory=list)
    failed_total: int = 0
    denied: int = 0
    memory_new: dict[str, int] = field(default_factory=dict)
    memory_notes: list[str] = field(default_factory=list)
    corrections: int = 0
    routines: int = 0
    backups: int = 0
    incidents_opened: list[str] = field(default_factory=list)
    incidents_open_now: int = 0
    unhealthy: list[str] = field(default_factory=list)
    broken_refs: list[str] = field(default_factory=list)
    energy: list[str] = field(default_factory=list)
    review: list[str] = field(default_factory=list)
    air_causes: list[str] = field(default_factory=list)
    next_step: str | None = None
    sources_missing: list[str] = field(default_factory=list)


def collect(  # noqa: PLR0912, PLR0913, PLR0915
    rows: list[dict[str, Any]],
    memory_items: list[Any] | None,
    health: dict[str, Any] | None,
    proposals: list[Any] | None,
    *,
    now: datetime,
    day: str,
    all_rows: list[dict[str, Any]] | None = None,
    broken_refs: list[dict[str, Any]] | None = None,
) -> Facts:
    """Count the last 24 h out of the audit rows, the memory and the health report."""
    cutoff = now - timedelta(hours=WINDOW_H)
    facts = Facts(day=day)
    rows = [r for r in rows if (t := _ts(r.get("ts"))) is not None and t >= cutoff]
    oldest = _ts((all_rows or rows)[0].get("ts")) if (all_rows or rows) else None
    if oldest is not None and oldest > cutoff:
        facts.covered_h = round((now - oldest).total_seconds() / 3600, 1)

    routed: Counter[str] = Counter()
    logic: Counter[str] = Counter()
    engines: Counter[str] = Counter()
    executed: Counter[str] = Counter()
    opened: dict[str, str] = {}
    resolved: set[str] = set()
    for r in rows:
        ev = str(r.get("event"))
        if ev == "orchestrator_route":
            routed[str(r.get("agent"))] += 1
        elif ev == "logic_decision":
            logic[str(r.get("outcome"))] += 1
        elif ev in ENGINE_EVENTS and r.get("action") not in (None, "", "none"):
            engines[ev] += 1
        elif ev == "task_succeeded":
            facts.tasks_ok += int(r.get("count") or 1)
        elif ev == "task_failed":
            facts.tasks_failed += 1
            facts.failed.append(
                f"zadatak {_clean(r.get('kind'), 30)}: {_clean(r.get('error'), 60)}"
            )
        elif ev in GOOD and not str(r.get("tool", "")).startswith("notify."):
            executed[str(r.get("agent"))] += 1
        elif ev in BAD:
            facts.failed_total += 1
            facts.failed.append(
                f"{_clean(r.get('tool'), 30)} "
                f"{_clean(','.join(r.get('entities') or []), 40)}: "
                f"{_clean(r.get('detail'), 50)}"
            )
        elif ev == "denied":
            facts.denied += 1
        elif ev == "user_correction":
            facts.corrections += 1
        elif ev == "routines_mined":
            facts.routines += 1
        elif ev == "memory_backup":
            facts.backups += 1
        elif ev == "incident_opened":
            opened[str(r.get("key"))] = _clean(r.get("title"), 70)
        elif ev == "incident_resolved":
            resolved.add(str(r.get("key")))
    facts.routed = dict(routed)
    facts.logic_decisions = dict(logic)
    facts.engine_actions = dict(engines)
    facts.executed = dict(executed)
    facts.failed_total += facts.tasks_failed
    facts.incidents_opened = [
        t + (" (rešeno)" if k in resolved else " (otvoreno)") for k, t in opened.items()
    ]

    if memory_items is None:
        facts.sources_missing.append("Memory")
    else:
        kinds: Counter[str] = Counter()
        for it in memory_items:
            made = _ts(it.created)
            if made is None or made < cutoff:
                continue
            kinds[it.kind] += 1
            if it.kind != "episodic" and len(facts.memory_notes) < _MAX_LISTED:
                facts.memory_notes.append(_clean(it.text))
        facts.memory_new = dict(kinds)

    if health is None:
        facts.sources_missing.append("Health")
    else:
        facts.unhealthy = [n for n, lvl in health["components"].items() if lvl != "ok"]
        facts.incidents_open_now = int(health.get("open_incidents") or 0)

    facts.broken_refs = [
        f"{_clean(b['name'], 40)} → {_clean(b['missing'][0], 50)}"
        + (f" (+{len(b['missing']) - 1})" if len(b["missing"]) > 1 else "")
        for b in broken_refs or []
    ]

    open_props = [p for p in proposals or [] if getattr(p, "state", "") == "open"]
    if open_props:
        facts.next_step = _clean(open_props[0].summary, 140)
    elif facts.broken_refs:
        facts.next_step = (
            f"popraviti pokvarene veze u automatizacijama: {len(facts.broken_refs)}"
        )
    elif facts.unhealthy:
        facts.next_step = "proveriti komponente: " + ", ".join(facts.unhealthy)
    elif facts.incidents_open_now:
        facts.next_step = "rešiti otvoreni incident"
    return facts


def _counts(d: dict[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(d.items(), key=lambda x: -x[1]))


def compose(f: Facts, listed: int = _MAX_LISTED) -> str:  # noqa: PLR0912
    """Write the message (short, Serbian, plain text)."""
    brain: list[str] = []
    if f.routed:
        brain.append(
            f"obrađeno zahteva: {sum(f.routed.values())} ({_counts(f.routed)})"
        )
    if f.logic_decisions:
        brain.append(
            f"odluke logike: {sum(f.logic_decisions.values())} "
            f"({_counts(f.logic_decisions)})"
        )
    if f.engine_actions:
        brain.append(
            f"radnje motora: {sum(f.engine_actions.values())} "
            f"({_counts(f.engine_actions)})"
        )
    if f.tasks_ok or f.tasks_failed:
        brain.append(f"zadaci: {f.tasks_ok} uspešno, {f.tasks_failed} neuspešno")

    mem: list[str] = []
    if f.memory_new:
        total = sum(f.memory_new.values())
        mem.append(f"novo ili ažurirano: {total} ({_counts(f.memory_new)})")
        mem.extend(f"• {n}" for n in f.memory_notes[:listed])
    if f.corrections:
        mem.append(f"tvojih ispravki zabeleženo: {f.corrections}")
    if f.routines:
        mem.append("pronađene nove rutine")
    if f.backups:
        mem.append("dnevna kopija memorije napravljena")

    act: list[str] = []
    if f.executed:
        act.append(
            f"uspešno izvršeno: {sum(f.executed.values())} ({_counts(f.executed)})"
        )
    if f.failed_total:
        act.append(f"neuspešno: {f.failed_total}")
    if f.denied:
        act.append(f"odbijeno od Gateway-a: {f.denied}")

    prob: list[str] = []
    prob.extend(f"• {x}" for x in f.failed[:listed])
    prob.extend(f"• incident: {x}" for x in f.incidents_opened[:listed])
    if f.unhealthy:
        prob.append("• komponente van reda: " + ", ".join(f.unhealthy))
    if f.broken_refs:
        prob.append(f"• pokvarene veze (entitet ne postoji): {len(f.broken_refs)}")
        prob.extend(f"  – {x}" for x in f.broken_refs[: max(listed - 1, 0)])
    prob.extend(f"• izvor nedostupan: {s}" for s in f.sources_missing)

    def block(lines: list[str], empty: str) -> str:
        return "\n".join(f"{x}" for x in lines) if lines else empty

    parts = [
        f"📊 {TITLE}",
        f"📅 Datum: {f.day}",
    ]
    if f.covered_h is not None:
        parts.append(f"ℹ️ Zapis pokriva poslednjih {f.covered_h:g} h (ne punih 24).")
    parts += [
        "🧠 Brain:\n" + block(["• " + x for x in brain], NOTHING),
        "💾 Memory:\n" + block(["• " + m.removeprefix("• ") for m in mem], NOTHING),
        "⚙️ Aktivnosti:\n" + block(["• " + x for x in act], NOTHING),
        "⚠️ Problemi:\n" + block(prob, "Nema zabeleženih problema."),
        *(
            ["🔌 Potrošnja:\n" + "\n".join(f"• {x}" for x in f.energy)]
            if f.energy
            else []
        ),
        *(
            ["🔎 Šta kvari vazduh:\n" + "\n".join(f"• {x}" for x in f.air_causes)]
            if f.air_causes
            else []
        ),
        "➡️ Sutra:\n" + (f.next_step or "Nema novog predloga."),
    ]
    return "\n\n".join(parts)


def compose_fit(f: Facts, limit: int = MAX_CHARS) -> str:
    """Write the message, listing fewer details until it fits the Gateway's limit."""
    text = ""
    for listed in range(_MAX_LISTED, -1, -1):
        text = compose(f, listed)
        if len(text) <= limit:
            return text
    return text[: limit - 1] + "…"


AI_ROOM = 150  # characters kept free for the model's conclusion
AI_SYSTEM = (
    "Dobijaš dnevni izveštaj kućnog asistenta (činjenice, izbrojane iz zapisa). "
    "Napiši JEDAN do dva kratka zaključka na srpskom (najviše 140 znakova ukupno): "
    "šta je u danu bilo važno i da li nešto traži pažnju vlasnika. Koristi SAMO "
    "ono što piše u izveštaju, ništa ne izmišljaj, ne navodi brojeve kojih nema. "
    'Vrati SAMO JSON: {"zakljucak": "..."}'
)


async def ai_conclusion(router: Any, text: str) -> str | None:
    """Ask the model for a short conclusion about the facts, or ``None``."""
    from .climate_brain import ask_json, parse_json_object  # noqa: PLC0415

    messages = [
        {"role": "system", "content": AI_SYSTEM},
        {"role": "user", "content": text + "\n\nOdgovori ODMAH samo JSON objektom."},
    ]
    routed, _err = await ask_json(router, messages, 30.0)
    raw = parse_json_object(routed.result.text or "") if routed else None
    value = raw.get("zakljucak") if raw else None
    if not isinstance(value, str) or not value.strip():
        return None
    return _clean(value, AI_ROOM - 20)


def telegram_notifier(hass: HomeAssistant) -> tuple[str | None, str]:
    """Return the one Telegram notify entity, or (None, why there is not one)."""
    ents = [
        e.entity_id
        for e in er.async_get(hass).entities.values()
        if e.platform == "telegram_bot"
        and e.domain == "notify"
        and e.disabled_by is None
    ]
    if len(ents) == 1:
        return ents[0], ""
    if not ents:
        return None, "nijedan Telegram notify entitet nije pronađen"
    return None, "više Telegram notify entiteta, nije jasno koji (nijedan nije izabran)"


class DailyReporter:
    """Sends the one report per day and remembers that it did."""

    def __init__(self, hass: HomeAssistant, runtime: HgaNewRuntime) -> None:
        """Bind to the runtime."""
        self._hass = hass
        self._rt = runtime
        self._store: Store = Store(hass, STORAGE_VERSION, STORAGE_KEY)
        self.state: dict[str, Any] = {}
        self._busy = False
        self.last_text: str | None = None

    async def async_load(self) -> None:
        """Load the record of what was sent."""
        data = await self._store.async_load()
        self.state = data if isinstance(data, dict) else {}

    def _save(self) -> None:
        self._store.async_delay_save(lambda: dict(self.state), 1)

    def facts(self, now: datetime) -> Facts:
        """Collect the facts for the last 24 h from the live components."""
        rt = self._rt
        everything = rt.audit.records(limit=5000)
        facts = collect(
            everything,
            rt.memory.peek() if rt.memory is not None else None,
            rt.health.report() if rt.health is not None else None,
            list(rt.planner.proposals.values()) if rt.planner is not None else None,
            now=utcnow(),
            day=now.strftime("%d.%m.%Y."),
            all_rows=everything,
            broken_refs=refs.scan(self._hass),
        )
        insight = getattr(rt, "insight", None)
        if insight is not None:
            facts.energy = insight.energy_lines()
            facts.review = insight.review_lines()
        model = getattr(rt, "house_model", None)
        if model is not None:
            facts.air_causes = model.lines()
        return facts

    def preview(self, now: datetime) -> str:
        """Return the text the next report would have (sends nothing)."""
        return compose_fit(self.facts(now))

    def due(self, now: datetime) -> bool:
        """Return whether today's report is still to be sent (20:00-23:00)."""
        if self.state.get("last_sent") == now.date().isoformat():
            return False
        start = now.replace(hour=REPORT_HOUR, minute=0, second=0, microsecond=0)
        return start <= now < start + timedelta(minutes=CATCH_UP_MIN)

    async def send(self, now: datetime) -> dict[str, Any]:
        """Send today's report once; return what really happened."""
        today = now.date().isoformat()
        if self.state.get("last_sent") == today:
            return {"sent": False, "reason": "današnji izveštaj je već poslat"}
        if self._busy:
            return {"sent": False, "reason": "slanje je u toku"}
        self._busy = True
        try:
            entity, why = telegram_notifier(self._hass)
            if entity is None:
                return self._failed(now, why)
            text = compose_fit(self.facts(now), MAX_CHARS - AI_ROOM)
            try:
                wise = await ai_conclusion(self._rt.router, text)
            except Exception:
                LOGGER.warning("Daily report: AI conclusion failed", exc_info=True)
                wise = None
            text = f"{text}\n\n🤖 {wise}" if wise else compose_fit(self.facts(now))
            self.last_text = text
            res = await self._rt.gateway.async_execute(
                IDENTITY,
                ToolCall(
                    "notify",
                    "send_message",
                    [entity],
                    {"title": TITLE, "message": text},
                    task_id=new_task_id(),
                    reason="daily report",
                    budget_pool=REPORT_BUDGET_POOL,
                ),
            )
            if not res.ok:
                return self._failed(now, f"{res.outcome.value}: {res.detail}"[:200])
            self.state.update(last_sent=today, last_sent_at=now.isoformat())
            self.state.pop("last_error", None)
            insight = getattr(self._rt, "insight", None)
            if insight is not None:
                insight.commit_energy(today)
            self._save()
            self._rt.audit.record("daily_report_sent", day=today, chars=len(text))
            return {"sent": True, "chars": len(text)}
        finally:
            self._busy = False

    def _failed(self, now: datetime, reason: str) -> dict[str, Any]:
        self.state["last_error"] = {"at": now.isoformat(), "reason": reason}
        self._save()
        self._rt.audit.record("daily_report_failed", reason=reason)
        LOGGER.warning("Daily report not sent: %s", reason)
        return {"sent": False, "reason": reason}

    def status(self) -> dict[str, Any]:
        """Return what the dashboard and the status service show."""
        return {
            "at": f"{REPORT_HOUR:02d}:00 Europe/Belgrade",
            "last_sent": self.state.get("last_sent"),
            "last_sent_at": self.state.get("last_sent_at"),
            "last_error": self.state.get("last_error"),
        }
