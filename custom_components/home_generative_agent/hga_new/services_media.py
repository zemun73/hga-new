"""Music and news."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import voluptuous as vol
from homeassistant.core import SupportsResponse
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import config_validation as cv

from .config import (
    SERVICE_MUSIC,
    SERVICE_MUSIC_SEARCH,
    SERVICE_MUSIC_STATUS,
    SERVICE_NEWS,
)
from .music.adapter import MusicAssistantError

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant, ServiceCall, ServiceResponse

    from .runtime import HgaNewRuntime


def register(
    _hass: HomeAssistant, runtime: Callable[[], HgaNewRuntime], reg: Callable[..., None]
) -> None:
    """Register the services of this group."""

    async def music(call: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.music is None:
            msg = "The music assistant is not running."
            raise HomeAssistantError(msg)
        reply = await rt.music.handle(call.data["text"])
        rt.notify()
        return {
            "reply": reply.text,
            "ok": reply.ok,
            "action": reply.action,
            "asked": reply.asked,
            "data": reply.data,
        }

    reg(
        SERVICE_MUSIC,
        music,
        vol.Schema({vol.Required("text"): vol.All(cv.string, vol.Length(max=300))}),
        SupportsResponse.ONLY,
    )

    async def music_status(_: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.music_monitor is None:
            msg = "The music assistant is not running."
            raise HomeAssistantError(msg)
        return rt.music_monitor.status()

    reg(SERVICE_MUSIC_STATUS, music_status, vol.Schema({}), SupportsResponse.ONLY)

    async def music_search(call: ServiceCall) -> dict[str, Any]:
        rt = runtime()
        if rt.music_adapter is None:
            msg = "The music assistant is not running."
            raise HomeAssistantError(msg)
        try:
            items = await rt.music_adapter.search(
                call.data["query"],
                call.data.get("types")
                or ["artist", "album", "track", "playlist", "radio"],
                library_only=call.data["library_only"],
                limit=call.data["limit"],
            )
        except MusicAssistantError as err:
            raise HomeAssistantError(str(err)) from err
        return {
            "items": [i.as_dict() for i in items],
            "providers": sorted({i.provider for i in items}),
        }

    reg(
        SERVICE_MUSIC_SEARCH,
        music_search,
        vol.Schema(
            {
                vol.Required("query"): vol.All(cv.string, vol.Length(min=1, max=100)),
                vol.Optional("types"): vol.All(
                    cv.ensure_list,
                    [vol.In(["artist", "album", "track", "playlist", "radio"])],
                ),
                vol.Optional("library_only", default=False): cv.boolean,
                vol.Optional("limit", default=5): vol.All(
                    vol.Coerce(int), vol.Range(min=1, max=25)
                ),
            }
        ),
        SupportsResponse.ONLY,
    )

    async def news_service(_: ServiceCall) -> ServiceResponse:
        rt = runtime()
        if rt.news is None:
            msg = "The news agent is not running."
            raise HomeAssistantError(msg)
        reply = await rt.news.headlines()
        return {"ok": reply.ok, "text": reply.text, **reply.data}

    reg(SERVICE_NEWS, news_service, vol.Schema({}), SupportsResponse.ONLY)
