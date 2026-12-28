"""
Write the shipped scripts and automations into the user's YAML, on request.

This used to run at every start, which put back anything the user had changed in
them. Now it runs only when an administrator calls ``install_packs``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from homeassistant.exceptions import Unauthorized

from .hga_new.report import telegram_notifier
from .iceman_music import _ma_entry, _merge

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant, ServiceCall

_WEATHER = Path(__file__).parent / "weather" / "weather.yaml"


async def async_install_packs(hass: HomeAssistant, call: ServiceCall) -> dict[str, Any]:
    """Install or refresh the music and weather packs, then reload what changed."""
    if call.context.user_id:
        user = await hass.auth.async_get_user(call.context.user_id)
        if user is None or not user.is_admin:
            raise Unauthorized(context=call.context)

    report: dict[str, Any] = {}
    changed: set[str] = set()

    async def merge(name: str, *args: Any) -> None:
        scripts, automations = await hass.async_add_executor_job(_merge, hass, *args)
        changed.update(
            d for d, hit in (("script", scripts), ("automation", automations)) if hit
        )
        report[name] = {"scripts": scripts, "automations": automations}

    entry = _ma_entry(hass)
    if entry is None:
        report["music"] = "skipped: Music Assistant is not loaded"
    else:
        await merge("music", entry.entry_id)

    notify, why = telegram_notifier(hass)
    if notify is None:
        report["weather"] = f"skipped: {why}"
    else:
        await merge("weather", "", _WEATHER, notify)

    for domain in sorted(changed):
        await hass.services.async_call(domain, "reload", blocking=True)
    return report
