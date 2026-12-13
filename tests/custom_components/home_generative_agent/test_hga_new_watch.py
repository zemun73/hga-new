"""The watch reports a device once it stays down, and tells when it is back."""

# ruff: noqa: S101
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from custom_components.home_generative_agent.hga_new import watch
from custom_components.home_generative_agent.hga_new.watch import (
    FaultWatch,
    Row,
    compose_faults,
    compose_update,
    faulty_groups,
)

if TYPE_CHECKING:
    import pytest

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
LONG_AGO = NOW - timedelta(hours=5)


def _noop(*_args: Any, **_kw: Any) -> None:
    return None


def rows(group: str, down: int, up: int, since: datetime = LONG_AGO) -> list[Row]:
    return [Row(group, group, down=True, since=since) for _ in range(down)] + [
        Row(group, group, down=False, since=NOW) for _ in range(up)
    ]


def test_a_device_with_nearly_all_entities_down_for_hours_is_a_fault() -> None:
    got = faulty_groups(rows("voice", 26, 3), NOW)
    assert got["voice"]["entities"] == 26
    assert got["voice"]["name"] == "voice"


def test_one_dead_entity_of_a_working_device_is_not_a_fault() -> None:
    assert faulty_groups(rows("wiz", 1, 2), NOW) == {}


def test_a_device_that_just_went_down_waits_out_the_grace_time() -> None:
    assert faulty_groups(rows("tv", 3, 0, since=NOW - timedelta(minutes=10)), NOW) == {}


def test_messages_fit_the_gateway_and_say_what_is_back() -> None:
    new = {
        f"k{i}": {"name": f"Uredjaj {i}", "since": NOW.isoformat(), "entities": 9}
        for i in range(7)
    }
    text = compose_faults(new, ["Echo"], 7)
    assert len(text) <= 480
    assert "i još 3" in text
    assert "Vratilo se: Echo" in text
    assert "→" in compose_update("2026.12.1", "2026.12.2", "ok", 2)


def make_watch(monkeypatch: pytest.MonkeyPatch, found: list[Row]) -> tuple[Any, list]:
    sent: list[str] = []

    async def execute(_identity: Any, call: Any) -> Any:
        sent.append(call.data["message"])
        return SimpleNamespace(
            ok=True, outcome=SimpleNamespace(value="executed"), detail=""
        )

    rt = SimpleNamespace(
        gateway=SimpleNamespace(async_execute=execute),
        audit=SimpleNamespace(record=_noop),
        health=SimpleNamespace(report=lambda: {"status": "ok"}),
    )
    w = FaultWatch.__new__(FaultWatch)
    w._hass = SimpleNamespace()
    w._rt = rt
    w._store = SimpleNamespace(async_delay_save=_noop)
    w.state = {"core_version": watch.HA_VERSION}
    w.last_text = None
    w._busy = False
    monkeypatch.setattr(watch, "collect_rows", lambda _hass: found)
    monkeypatch.setattr(watch, "telegram_notifier", lambda _hass: ("notify.tg", ""))
    return w, sent


async def test_a_fault_is_sent_once_then_its_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    day = datetime(2026, 12, 12, 14, 0).astimezone()
    w, sent = make_watch(
        monkeypatch, rows("voice", 5, 0, since=day - timedelta(hours=5))
    )
    first = await w.check(day)
    again = await w.check(day)
    assert first["sent"] is True
    assert again["sent"] is False
    assert len(sent) == 1
    assert "nedostupan" in sent[0]
    monkeypatch.setattr(watch, "collect_rows", lambda _hass: rows("voice", 0, 5))
    back = await w.check(day)
    assert back["sent"] is True
    assert "Vratilo se" in sent[1]
    assert w.state["reported"] == {}


async def test_nothing_is_sent_at_night_and_it_waits_for_the_morning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    night = datetime(2026, 12, 12, 2, 0).astimezone()
    w, sent = make_watch(
        monkeypatch, rows("voice", 5, 0, since=night - timedelta(hours=5))
    )
    assert (await w.check(night))["sent"] is False
    assert sent == []
    morning = night.replace(hour=8)
    assert (await w.check(morning))["sent"] is True


async def test_an_updated_core_is_checked_once(monkeypatch: pytest.MonkeyPatch) -> None:
    day = datetime(2026, 12, 12, 14, 0).astimezone()
    w, sent = make_watch(monkeypatch, [])
    w.state["core_version"] = "2000.1.1"
    assert (await w.check(day))["sent"] is True
    assert "2000.1.1" in sent[0]
    assert (await w.check(day))["sent"] is False


def test_a_pc_that_is_switched_off_is_never_a_fault() -> None:
    assert "pc" in watch.IGNORE_NAMES


async def test_a_restart_does_not_fake_a_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    day = datetime(2026, 12, 12, 14, 0).astimezone()
    w, sent = make_watch(
        monkeypatch, rows("voice", 5, 0, since=day - timedelta(hours=5))
    )
    await w.check(day)
    # after a restart the states are unavailable again with a fresh timestamp
    monkeypatch.setattr(
        watch,
        "collect_rows",
        lambda _hass: rows("voice", 5, 0, since=day - timedelta(minutes=2)),
    )
    again = await w.check(day)
    assert again["sent"] is False
    assert len(sent) == 1
    assert "voice" in w.state["reported"]
