"""The shipped scripts and automations are written only when asked for."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest
from homeassistant.core import Context, ServiceCall
from homeassistant.exceptions import Unauthorized

from custom_components.home_generative_agent import packs

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

COMPONENT = Path(packs.__file__).parent


def test_nothing_installs_a_pack_at_setup() -> None:
    """Setup used to rewrite the user's YAML at every start."""
    for name in ("__init__.py", "weather_intel.py"):
        text = (COMPONENT / name).read_text(encoding="utf-8")
        assert "_merge" not in text
    assert "notify.dusan" not in (COMPONENT / "weather" / "weather.yaml").read_text()


async def test_without_music_and_telegram_nothing_is_written(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    merge = MagicMock()
    monkeypatch.setattr(packs, "_merge", merge)
    got = await packs.async_install_packs(hass, ServiceCall(hass, "x", "y", {}))
    assert got["music"].startswith("skipped")
    assert got["weather"].startswith("skipped")
    merge.assert_not_called()


async def test_only_an_administrator_may_ask(
    hass: HomeAssistant, hass_read_only_user
) -> None:
    call = ServiceCall(
        hass, "x", "y", {}, context=Context(user_id=hass_read_only_user.id)
    )
    with pytest.raises(Unauthorized):
        await packs.async_install_packs(hass, call)
