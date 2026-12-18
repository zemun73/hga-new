"""The brain notices presence, habits and energy; it only tells, never switches."""

# ruff: noqa: S101, ANN, D101, E501
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from custom_components.home_generative_agent.hga_new.insight import (
    COOLDOWN_S,
    EMPTY_S,
    Insight,
)
from custom_components.home_generative_agent.hga_new.situation import SituationAgent
from custom_components.home_generative_agent.hga_new.types import ExecutionOutcome

from .test_hga_new_report import FakeAudit, FakeGateway
from .test_hga_new_telegram import add_bot

TZ = ZoneInfo("Europe/Belgrade")


def at(day: int = 13, hour: int = 12) -> datetime:
    return datetime(2026, 12, day, hour, 0, tzinfo=TZ)


def make(hass):
    gw = FakeGateway()
    rt = SimpleNamespace(gateway=gw, audit=FakeAudit())
    return Insight(hass, rt), gw  # type: ignore[arg-type]


async def test_empty_house_without_away_suggests_it_once(hass) -> None:
    add_bot(hass)
    hass.states.async_set("person.a", "not_home")
    hass.states.async_set("input_boolean.rezim_odsustva", "off")
    ins, gw = make(hass)
    await ins.check_presence(at(), clock=1000.0)
    assert gw.calls == []
    await ins.check_presence(at(), clock=1000.0 + EMPTY_S)
    (_, call), *_ = gw.calls
    assert call.domain == "notify"
    assert "Niko nije kod kuće" in call.data["message"]
    await ins.check_presence(at(), clock=1000.0 + EMPTY_S + 60)
    assert len(gw.calls) == 1
    await ins.check_presence(at(), clock=1000.0 + EMPTY_S + COOLDOWN_S)
    assert len(gw.calls) == 2


async def test_somebody_home_while_away_suggests_release(hass) -> None:
    add_bot(hass)
    hass.states.async_set("person.a", "home")
    hass.states.async_set("input_boolean.rezim_odsustva", "on")
    ins, gw = make(hass)
    await ins.check_presence(at(), clock=10.0)
    await ins.check_presence(at(), clock=10.0 + 700)
    assert "isključi" in gw.calls[0][1].data["message"]


async def test_quiet_hours_send_nothing(hass) -> None:
    add_bot(hass)
    hass.states.async_set("person.a", "not_home")
    hass.states.async_set("input_boolean.rezim_odsustva", "off")
    ins, gw = make(hass)
    await ins.check_presence(at(hour=2), clock=1.0)
    await ins.check_presence(at(hour=2), clock=1.0 + EMPTY_S)
    assert gw.calls == []


async def test_a_habit_needs_five_user_days_at_about_the_same_hour(hass) -> None:
    add_bot(hass)
    hass.states.async_set("light.lampa_2", "on", {"friendly_name": "lampa 2"})
    ins, gw = make(hass)
    for d in range(8, 12):
        ins.on_light("light.lampa_2", "on", "off", by_user=True, now=at(d, 19))
    assert ins.habit_notes(at().date()) == []
    ins.on_light("light.lampa_2", "on", "off", by_user=True, now=at(12, 19))
    ins.on_light("light.lampa_2", "on", "off", by_user=False, now=at(13, 19))
    notes = ins.habit_notes(at().date())
    assert len(notes) == 1
    assert "gasiš" in notes[0][1]
    assert "19h" in notes[0][1]
    await ins.check_habits(at())
    assert len(gw.calls) == 1
    assert ins.habit_notes(at().date()) == []  # told once


async def test_automatic_or_protected_lights_are_not_habits(hass) -> None:
    ins, _ = make(hass)
    for d in range(1, 13):
        ins.on_light("light.lampa_2", "on", "off", by_user=False, now=at(d, 19))
        ins.on_light("light.wiz_x", "on", "off", by_user=True, now=at(d, 19))
    assert ins.state["habits"] == {}


async def test_energy_lines_compare_with_the_last_report(hass) -> None:
    ins, _ = make(hass)
    hass.states.async_set(
        "sensor.a_energy", "10", {"device_class": "energy", "friendly_name": "A"}
    )
    hass.states.async_set(
        "sensor.b_energy", "5", {"device_class": "energy", "friendly_name": "B"}
    )
    assert "prvo merenje" in ins.energy_lines()[0]
    ins.commit_energy("2026-12-13")
    hass.states.async_set(
        "sensor.a_energy", "12.5", {"device_class": "energy", "friendly_name": "A"}
    )
    hass.states.async_set(
        "sensor.b_energy", "5.5", {"device_class": "energy", "friendly_name": "B"}
    )
    line = ins.energy_lines()[0]
    assert "3.00 kWh" in line
    assert line.index("A 2.50") < line.index("B 0.50")


async def test_standby_is_listed_only_when_nobody_is_home(hass) -> None:
    ins, _ = make(hass)
    hass.states.async_set(
        "sensor.tv_power", "45", {"device_class": "power", "friendly_name": "TV"}
    )
    hass.states.async_set("person.a", "home")
    assert ins.energy_lines() == []
    hass.states.async_set("person.a", "not_home")
    assert "TV 45 W" in ins.energy_lines()[0]


async def test_dark_and_bright_mention_away() -> None:
    d = SimpleNamespace(lux=2.0, lamps=[{"entity": "light.a", "state": "off"}])
    hass = SimpleNamespace(
        states=SimpleNamespace(async_all=lambda _d: [], get=lambda _e: None)
    )
    env = SimpleNamespace(away=True)
    ag = SituationAgent(hass, lambda: env, lambda: d)  # type: ignore[arg-type]
    r = await ag.run("mrak je")
    assert "Odsustvo je uključeno" in r.text
    assert "proposal" not in r.data
    assert ExecutionOutcome.EXECUTED


async def test_coming_within_10_km_while_away_is_told_once(hass) -> None:
    add_bot(hass)
    hass.config.latitude, hass.config.longitude = 44.0, 20.0
    hass.states.async_set("zone.home", "0", {"latitude": 44.0, "longitude": 20.0})
    hass.states.async_set("input_boolean.rezim_odsustva", "on")
    hass.states.async_set("person.a", "not_home", {"latitude": 44.5, "longitude": 20.0})
    ins, gw = make(hass)
    await ins.check_approach(at(), clock=1.0)
    assert ins.distance_km is not None
    assert 50 < ins.distance_km < 60
    assert gw.calls == []
    hass.states.async_set(
        "person.a", "not_home", {"latitude": 44.05, "longitude": 20.0}
    )
    await ins.check_approach(at(), clock=400.0)
    assert "Približavaš se" in gw.calls[0][1].data["message"]
    await ins.check_approach(at(), clock=800.0)
    assert len(gw.calls) == 1


async def test_the_distance_question_is_answered_without_acting(hass) -> None:
    hass.config.latitude, hass.config.longitude = 44.0, 20.0
    hass.states.async_set("zone.home", "0", {"latitude": 44.0, "longitude": 20.0})
    hass.states.async_set("person.a", "not_home", {"latitude": 44.5, "longitude": 20.0})
    ag = SituationAgent(hass, lambda: None, lambda: None)
    r = await ag.run("koliko sam daleko od kuce")
    assert "km od kuće" in r.text
    assert r.data["acted"] is False


async def test_arrival_switches_away_off_only_when_armed_and_only_once(hass) -> None:
    add_bot(hass)
    hass.config.latitude, hass.config.longitude = 44.0, 20.0
    hass.states.async_set("input_boolean.rezim_odsustva", "on")
    hass.states.async_set("person.a", "not_home", {"latitude": 44.5, "longitude": 20.0})
    ins, gw = make(hass)
    ins._save = lambda: None
    ins.arm(at())
    assert ins.armed(at())
    assert not ins.armed(at(day=14))
    await ins.check_approach(at(), clock=1.0)
    hass.states.async_set(
        "person.a", "not_home", {"latitude": 44.05, "longitude": 20.0}
    )
    await ins.check_approach(at(), clock=400.0)
    kinds = [(c.domain, c.service) for _, c in gw.calls]
    assert kinds == [("input_boolean", "turn_off"), ("notify", "send_message")]
    assert gw.calls[0][1].entity_ids == ["input_boolean.rezim_odsustva"]
    assert not ins.armed(at())  # used up
    assert "isključio" in gw.calls[1][1].data["message"]


async def test_unarmed_arrival_only_suggests(hass) -> None:
    add_bot(hass)
    hass.config.latitude, hass.config.longitude = 44.0, 20.0
    hass.states.async_set("input_boolean.rezim_odsustva", "on")
    hass.states.async_set("person.a", "not_home", {"latitude": 44.5, "longitude": 20.0})
    ins, gw = make(hass)
    await ins.check_approach(at(), clock=1.0)
    hass.states.async_set(
        "person.a", "not_home", {"latitude": 44.05, "longitude": 20.0}
    )
    await ins.check_approach(at(), clock=400.0)
    assert [c.domain for _, c in gw.calls] == ["notify"]
    assert "isključi ga na tabli" in gw.calls[0][1].data["message"]


async def test_a_nearly_used_filter_is_told_once_then_at_10_then_weekly(hass) -> None:
    add_bot(hass)
    ins, gw = make(hass)
    hass.states.async_set("sensor.zhimi_mb5_e4cb_filter_life_level", "52")
    await ins.check_filter(at(), clock=1000.0)
    assert gw.calls == []  # plenty left
    hass.states.async_set("sensor.zhimi_mb5_e4cb_filter_life_level", "20")
    hass.states.async_set("sensor.zhimi_mb5_e4cb_filter_left_time", "30")
    await ins.check_filter(at(), clock=1000.0)
    (_, call), *_ = gw.calls
    assert "pri kraju" in call.data["message"]
    assert "20 %" in call.data["message"]
    await ins.check_filter(at(), clock=1000.0 + 3600)
    assert len(gw.calls) == 1  # not again the same day
    hass.states.async_set("sensor.zhimi_mb5_e4cb_filter_life_level", "10")
    await ins.check_filter(at(), clock=1000.0 + 7200)
    assert len(gw.calls) == 2  # worse: told at once
    assert "Zameni" in gw.calls[1][1].data["message"]
    await ins.check_filter(at(), clock=1000.0 + 7200 + 7 * 86400)
    assert len(gw.calls) == 3  # weekly reminder
    hass.states.async_set("sensor.zhimi_mb5_e4cb_filter_life_level", "100")
    await ins.check_filter(at(), clock=1.0e7)
    hass.states.async_set("sensor.zhimi_mb5_e4cb_filter_life_level", "18")
    await ins.check_filter(at(), clock=1.0e7 + 60)
    assert len(gw.calls) == 4  # a new filter arms the warning again


async def test_the_filter_is_in_the_daily_report_only_when_nearly_used_up(
    hass,
) -> None:
    ins, _ = make(hass)
    hass.states.async_set("sensor.zhimi_mb5_e4cb_filter_life_level", "52")
    assert ins.filter_line() is None
    hass.states.async_set("sensor.zhimi_mb5_e4cb_filter_life_level", "unavailable")
    assert ins.filter_line() is None
    hass.states.async_set("sensor.zhimi_mb5_e4cb_filter_life_level", "15")
    assert "ostalo 15 %" in (ins.filter_line() or "")
