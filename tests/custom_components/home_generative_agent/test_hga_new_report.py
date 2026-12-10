"""The daily report: counted facts only, one send per day, no false confirmation."""

# ruff: noqa: S101, D101, ANN003
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

from homeassistant.helpers import entity_registry as er
from pytest_homeassistant.common import MockConfigEntry

from custom_components.home_generative_agent.hga_new.report import (
    DailyReporter,
    collect,
    compose,
    compose_fit,
    telegram_notifier,
)
from custom_components.home_generative_agent.hga_new.types import (
    ExecutionOutcome,
)

NOW = datetime(2026, 12, 11, 19, 0, tzinfo=UTC)


def row(event: str, hours_ago: float = 1, **kw: Any) -> dict[str, Any]:
    return {"ts": (NOW - timedelta(hours=hours_ago)).isoformat(), "event": event, **kw}


def mem(kind: str, text: str, hours_ago: float = 1) -> Any:
    return SimpleNamespace(
        kind=kind, text=text, created=(NOW - timedelta(hours=hours_ago)).isoformat()
    )


def facts(rows, items=None, health=None, props=None):
    return collect(
        rows,
        items,
        health or {"components": {"gateway": "ok"}, "open_incidents": 0},
        props or [],
        now=NOW,
        day="11.12.2026.",
        all_rows=rows,
    )


def test_an_empty_day_says_there_was_nothing_and_invents_nothing() -> None:
    text = compose(facts([row("authorize", 30)], items=[]))
    assert text.count("Nema zabeleženih aktivnosti.") == 3
    assert "Nema zabeleženih problema." in text
    assert "Nema novog predloga." in text
    assert "11.12.2026." in text


def test_counts_come_from_what_was_recorded_in_the_last_24_hours() -> None:
    rows = [
        row("orchestrator_route", agent="music"),
        row("orchestrator_route", agent="news"),
        row("orchestrator_route", agent="news", hours_ago=30),  # outside the window
        row("logic_decision", outcome="no_action"),
        row("hallway_light", action="turn_on"),
        row("hallway_light", action="none"),  # not an action
        row("verified", agent="lights", tool="light.turn_on"),
        row("executed", agent="lights", tool="light.turn_off"),
        row("verified", agent="reporter", tool="notify.send_message"),  # the report
        row("failed", tool="fan.turn_on", entities=["fan.x_y"], detail="timeout"),
        row("denied"),
        row("task_succeeded"),
        row("task_failed", kind="env", error="boom"),
    ]
    f = facts(rows)
    assert f.routed == {"music": 1, "news": 1}
    assert f.engine_actions == {"hallway_light": 1}
    assert f.executed == {"lights": 2}  # the report itself is not counted
    assert f.failed_total == 2
    assert f.denied == 1
    text = compose(f)
    assert "obrađeno zahteva: 2" in text
    assert "uspešno izvršeno: 2" in text
    assert "fan.turn on" in text  # underscores are removed for Telegram Markdown


def test_memory_news_and_corrections() -> None:
    items = [
        mem("semantic", "Svetlo u hodniku gori dva minuta"),
        mem("episodic", "nešto sitno"),
        mem("preference", "star zapis", hours_ago=40),
    ]
    f = facts([row("user_correction"), row("memory_backup")], items=items)
    assert f.memory_new == {"semantic": 1, "episodic": 1}
    text = compose(f)
    assert "• Svetlo u hodniku gori dva minuta" in text
    assert "nešto sitno" not in text  # episodic noise is counted, not listed
    assert "ispravki zabeleženo: 1" in text


def test_secrets_never_reach_the_message() -> None:
    f = facts([], items=[mem("semantic", "alarm PIN je 123456")])
    assert "123456" not in compose(f)


def test_a_missing_source_is_named_not_hidden() -> None:
    f = facts([], items=None)
    assert "Memory" in f.sources_missing
    assert "izvor nedostupan: Memory" in compose(f)


def test_short_log_is_admitted() -> None:
    rows = [row("authorize", 5)]
    f = facts(rows)
    assert f.covered_h == 5.0
    assert "pokriva poslednjih 5 h" in compose(f)


def test_next_step_from_open_proposal_then_unhealthy() -> None:
    prop = SimpleNamespace(state="open", summary="Uključi prečišćivač pre 22:00")
    assert facts([], props=[prop]).next_step == "Uključi prečišćivač pre 22:00"
    sick = {"components": {"music": "degraded"}, "open_incidents": 0}
    assert "music" in facts([], health=sick).next_step


class FakeGateway:
    def __init__(self, outcome=ExecutionOutcome.EXECUTED, detail="") -> None:
        self.calls: list[Any] = []
        self.outcome, self.detail = outcome, detail

    async def async_execute(self, ident, call, **_):
        self.calls.append((ident, call))
        return SimpleNamespace(
            ok=self.outcome in (ExecutionOutcome.EXECUTED, ExecutionOutcome.VERIFIED),
            outcome=self.outcome,
            detail=self.detail,
        )


class FakeAudit:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def record(self, event, **kw):
        self.rows.append({"event": event, **kw})

    def records(self, **_):
        return []


def make(hass, gateway):
    rt = SimpleNamespace(
        gateway=gateway,
        audit=FakeAudit(),
        memory=None,
        health=None,
        planner=None,
    )
    return DailyReporter(hass, rt), rt  # type: ignore[arg-type]


def add_telegram(hass, entity="notify.dusan") -> None:
    entry = MockConfigEntry(domain="telegram_bot")
    entry.add_to_hass(hass)
    er.async_get(hass).async_get_or_create(
        "notify",
        "telegram_bot",
        "u1",
        suggested_object_id=entity.split(".")[1],
        config_entry=entry,
    )


async def test_notifier_is_found_and_ambiguity_or_absence_is_reported(hass) -> None:
    assert telegram_notifier(hass)[0] is None
    add_telegram(hass)
    assert telegram_notifier(hass) == ("notify.dusan", "")
    er.async_get(hass).async_get_or_create("notify", "telegram_bot", "u2")
    ent, why = telegram_notifier(hass)
    assert ent is None
    assert "više" in why


async def test_sent_once_through_the_gateway_and_never_twice(hass) -> None:
    add_telegram(hass)
    gw = FakeGateway()
    rep, rt = make(hass, gw)
    now = datetime(2026, 12, 11, 20, 0, tzinfo=UTC)
    assert rep.due(now)
    res = await rep.send(now)
    assert res["sent"] is True
    ident, call = gw.calls[0]
    assert (call.domain, call.service, call.entity_ids) == (
        "notify",
        "send_message",
        ["notify.dusan"],
    )
    assert "Dnevni izveštaj" in call.data["title"]
    assert ident.granted.name == "RECOMMENDATION"
    assert rep.state["last_sent"] == "2026-12-11"
    assert not rep.due(now + timedelta(minutes=5))
    again = await rep.send(now + timedelta(minutes=5))
    assert again["sent"] is False
    assert len(gw.calls) == 1  # no second message
    assert any(r["event"] == "daily_report_sent" for r in rt.audit.rows)


async def test_a_failed_send_is_recorded_and_not_confirmed(hass) -> None:
    add_telegram(hass)
    gw = FakeGateway(ExecutionOutcome.FAILED, "Telegram nedostupan")
    rep, rt = make(hass, gw)
    now = datetime(2026, 12, 11, 20, 0, tzinfo=UTC)
    res = await rep.send(now)
    assert res["sent"] is False
    assert "Telegram nedostupan" in res["reason"]
    assert "last_sent" not in rep.state  # the day is NOT marked as done
    assert rep.state["last_error"]["reason"].startswith("failed")
    assert any(r["event"] == "daily_report_failed" for r in rt.audit.rows)
    assert rep.due(now)  # so the retry may still send it, once


async def test_no_telegram_entity_means_no_send_and_a_reason(hass) -> None:
    gw = FakeGateway()
    rep, _ = make(hass, gw)
    res = await rep.send(datetime(2026, 12, 11, 20, 0, tzinfo=UTC))
    assert res["sent"] is False
    assert "Telegram" in res["reason"]
    assert gw.calls == []


async def test_due_only_between_20_and_21(hass) -> None:
    rep, _ = make(hass, FakeGateway())
    d = datetime(2026, 12, 11, tzinfo=UTC)
    assert not rep.due(d.replace(hour=19, minute=59))
    assert rep.due(d.replace(hour=20, minute=0))
    assert rep.due(d.replace(hour=20, minute=59))
    assert not rep.due(d.replace(hour=21, minute=0))


async def test_the_sent_mark_survives_a_restart(hass) -> None:
    add_telegram(hass)
    rep, _ = make(hass, FakeGateway())
    now = datetime(2026, 12, 11, 20, 0, tzinfo=UTC)
    await rep.send(now)
    await rep._store.async_save(dict(rep.state))  # what the delayed save writes
    rep2, _ = make(hass, FakeGateway())
    await rep2.async_load()
    assert not rep2.due(now + timedelta(minutes=2))


def test_a_busy_day_is_cut_down_to_fit_the_gateway_limit() -> None:
    rows = [
        row("failed", tool=f"light.turn_on{i}", entities=["light.x"], detail="x" * 80)
        for i in range(9)
    ] + [row("orchestrator_route", agent=f"agent{i}") for i in range(8)]
    items = [mem("semantic", "dugačak zapis " * 10) for _ in range(5)]
    f = facts(rows, items=items)
    assert len(compose(f)) > 500
    text = compose_fit(f)
    assert len(text) <= 480
    assert "Brain" in text
    assert "Sutra" in text  # all five sections survive
