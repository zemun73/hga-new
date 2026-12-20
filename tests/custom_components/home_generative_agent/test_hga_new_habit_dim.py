# ruff: noqa: S101  # noqa: RUF100
"""The evening dim: five matching evenings make a habit, then it acts alone."""

from __future__ import annotations

from types import SimpleNamespace

from custom_components.home_generative_agent.hga_new.habit_dim import (
    Habit,
    find_habit,
    is_due,
)

DAY = 86400.0
NOW = 1_800_000_000.0


def evening(days_ago: int, minute: int, a: int = 40, b: int = 35, c: int = 30):
    return {
        "ts": NOW - days_ago * DAY,
        "day": f"d{days_ago}",
        "minute": minute,
        "levels": {"light.lampa1": a, "light.lampa2": b, "light.lampa_3": c},
    }


def test_five_matching_evenings_make_a_habit() -> None:
    sessions = [evening(i, 21 * 60 + i * 5) for i in range(1, 6)]
    habit = find_habit(sessions, NOW)
    assert habit is not None
    assert abs(habit.minute - (21 * 60 + 15)) <= 10
    assert habit.levels == {"light.lampa1": 40, "light.lampa2": 35, "light.lampa_3": 30}


def test_four_evenings_are_not_enough() -> None:
    assert find_habit([evening(i, 21 * 60) for i in range(1, 5)], NOW) is None


def test_two_dimmings_on_one_day_count_once() -> None:
    sessions = [evening(i, 21 * 60) for i in range(1, 5)]
    sessions.append({**evening(4, 21 * 60 + 5), "ts": NOW - 4 * DAY + 60})
    assert find_habit(sessions, NOW) is None


def test_evenings_at_different_times_are_no_habit() -> None:
    times = [19 * 60, 21 * 60, 23 * 60, 20 * 60, 22 * 60]
    sessions = [evening(i + 1, t) for i, t in enumerate(times)]
    assert find_habit(sessions, NOW) is None


def test_old_evenings_do_not_count() -> None:
    assert find_habit([evening(30 + i, 21 * 60) for i in range(6)], NOW) is None


def test_a_lamp_with_scattered_levels_is_left_out() -> None:
    sessions = [
        evening(i, 21 * 60, a=a)
        for i, a in zip(range(1, 6), (10, 40, 70, 20, 90))  # noqa: B905
    ]
    habit = find_habit(sessions, NOW)
    assert habit is not None
    assert "light.lampa1" not in habit.levels
    assert "light.lampa2" in habit.levels


def test_it_acts_only_around_the_usual_time() -> None:
    habit = Habit(21 * 60, {"light.lampa1": 40})
    assert is_due(habit, 21 * 60)
    assert is_due(habit, 21 * 60 - 5)
    assert is_due(habit, 21 * 60 + 10)
    assert not is_due(habit, 21 * 60 - 6)
    assert not is_due(habit, 21 * 60 + 11)


async def test_the_dim_goes_through_the_gateway_once_a_day(hass) -> None:
    import datetime as dt  # noqa: PLC0415

    from custom_components.home_generative_agent.hga_new.habit_dim import EveningDim  # noqa: PLC0415
    from custom_components.home_generative_agent.hga_new.types import ExecutionOutcome  # noqa: PLC0415

    calls = []

    class Gateway:
        async def async_execute(self, agent, call):  # noqa: ANN202
            calls.append(call)
            return SimpleNamespace(outcome=ExecutionOutcome.VERIFIED, detail="")

    class Audit:
        def record(self, *a, **k):  # noqa: ANN002, ANN003, ANN202
            return {}

    items = [
        SimpleNamespace(data=evening(i, 21 * 60 + 5), tags=["habit", "habit:dim"])
        for i in range(1, 6)
    ]

    class Memory:
        def peek(self, tags):  # noqa: ANN202
            return [i for i in items if set(tags) <= set(i.tags)]

    hass.states.async_set("person.d", "home")
    for eid in ("lampa1", "lampa2", "lampa_3"):
        hass.states.async_set(f"light.{eid}", "on", {"brightness": 255})
        hass.states.async_set(f"input_boolean.hga_preuzima_light_{eid}", "on")
    dim = EveningDim(hass, Gateway(), Audit(), Memory(), wall=lambda: NOW)
    tz = dt.UTC
    at = dt.datetime(2026, 12, 20, 21, 5, tzinfo=tz)
    out = await dim.async_check(at)
    assert sorted(out) == ["light.lampa1", "light.lampa2", "light.lampa_3"]
    assert [c.data["brightness_pct"] for c in calls] == [40, 35, 30]
    assert await dim.async_check(at) == {}  # once an evening
    assert len(calls) == 3


async def test_nothing_happens_when_nobody_is_home_or_the_lamp_is_not_owned(
    hass,
) -> None:
    import datetime as dt  # noqa: PLC0415

    from custom_components.home_generative_agent.hga_new.habit_dim import EveningDim  # noqa: PLC0415

    class Gateway:
        async def async_execute(self, agent, call):  # noqa: ANN202
            raise AssertionError("no command expected")  # noqa: EM101, TRY003

    items = [
        SimpleNamespace(data=evening(i, 21 * 60), tags=["habit", "habit:dim"])
        for i in range(1, 6)
    ]

    class Memory:
        def peek(self, tags):  # noqa: ANN202
            return [i for i in items if set(tags) <= set(i.tags)]

    for eid in ("lampa1", "lampa2", "lampa_3"):
        hass.states.async_set(f"light.{eid}", "on", {"brightness": 255})
    dim = EveningDim(
        hass,
        Gateway(),
        SimpleNamespace(record=lambda *a, **k: {}),  # noqa: ARG005
        Memory(),
        wall=lambda: NOW,
    )
    at = dt.datetime(2026, 12, 20, 21, 0, tzinfo=dt.UTC)
    assert await dim.async_check(at) == {}  # nobody home
    hass.states.async_set("person.d", "home")
    assert await dim.async_check(at) == {}  # the lamps are not owned by the brain


async def test_it_starts_and_stops_in_a_real_home(hass) -> None:
    from custom_components.home_generative_agent.hga_new.habit_dim import EveningDim  # noqa: PLC0415

    dim = EveningDim(hass, None, None, None)  # noqa: PLC0415, RUF100
    dim.async_start()  # the event filter must be a callback, or HA refuses it
    hass.states.async_set("light.lampa1", "on", {"brightness": 255})
    await hass.async_block_till_done()
    dim.async_stop()
