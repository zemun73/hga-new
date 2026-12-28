# ruff: noqa: S101
"""The humidifier that stops by itself while the air is dry is "no water"."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from custom_components.home_generative_agent.hga_new.water import WaterWatch

HUM = "humidifier.test"
SENSORS = ("binary_sensor.fault", "binary_sensor.tank")


def _state(state: str, user_id: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(state=state, context=SimpleNamespace(user_id=user_id))


def _event(eid: str, old: str, new: str, user_id: str | None = None) -> MagicMock:
    ev = MagicMock()
    ev.data = {
        "entity_id": eid,
        "old_state": _state(old),
        "new_state": _state(new, user_id),
    }
    return ev


def _watch(*, dry: bool = True, ours: bool = False) -> tuple[WaterWatch, MagicMock]:
    engine = MagicMock()
    engine.last = SimpleNamespace(humidity=40 if dry else 60, away=False)
    engine.policy.humidity_off_at = 45.0
    engine.recently_commanded.return_value = ours
    rt = MagicMock()
    w = WaterWatch(MagicMock(), rt, engine, HUM, SENSORS)
    w._hass.async_create_task = MagicMock()
    return w, rt


def test_self_shutoff_while_dry_is_suspected() -> None:
    """It stopped by itself and the room is dry: probably no water."""
    w, rt = _watch()
    w._changed(_event(HUM, "on", "off"))
    assert w.low
    rt.audit.record.assert_called()


def test_our_own_switch_off_is_not() -> None:
    """The engine switched it off: nothing to say."""
    w, _ = _watch(ours=True)
    w._changed(_event(HUM, "on", "off"))
    assert not w.low


def test_humid_enough_or_your_own_hand_is_not() -> None:
    """Switched off in the app, or the goal was reached: nothing to say."""
    w, _ = _watch(dry=False)
    w._changed(_event(HUM, "on", "off"))
    assert not w.low
    w2, _ = _watch()
    w2._changed(_event(HUM, "on", "off", user_id="me"))
    assert not w2.low


def test_unavailable_is_not_a_signal() -> None:
    """Coming back from unavailable tells nothing."""
    w, _ = _watch()
    w._changed(_event(HUM, "unavailable", "off"))
    assert not w.low


def test_water_sensor_on_is_suspected() -> None:
    """The device's own sensor says there is no water."""
    w, _ = _watch(dry=False)
    w._changed(_event(SENSORS[0], "off", "on"))
    assert w.low


def test_sensor_already_on_after_a_restart_is_told() -> None:
    """The sensor comes back from unavailable as "on"."""
    w, _ = _watch()
    w._changed(_event(SENSORS[0], "unavailable", "on"))
    assert w.low
