# ruff: noqa: S101
"""A one-shot listener's remover is harmless after the event has fired."""

from __future__ import annotations

from unittest.mock import MagicMock

from custom_components.home_generative_agent.core.lifecycle import listen_once_safe


def _hass() -> tuple[MagicMock, MagicMock]:
    hass = MagicMock()
    remove = MagicMock()
    hass.bus.async_listen_once.return_value = remove
    return hass, remove


def test_remover_removes_the_listener_before_the_event() -> None:
    """Unloading before the event removes the listener."""
    hass, remove = _hass()
    stop = listen_once_safe(hass, "homeassistant_started", MagicMock())
    stop()
    remove.assert_called_once()


def test_remover_does_nothing_after_the_event_fired() -> None:
    """HA already dropped a fired one-shot listener: removing it again logs an error."""
    hass, remove = _hass()
    seen = MagicMock()
    stop = listen_once_safe(hass, "homeassistant_started", seen)
    fire = hass.bus.async_listen_once.call_args.args[1]
    fire(MagicMock())
    stop()
    remove.assert_not_called()
    hass.async_run_hass_job.assert_called_once()
