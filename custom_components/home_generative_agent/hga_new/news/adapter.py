"""Reads the feed entries the ``news_card`` integration keeps (read only)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from homeassistant.exceptions import HomeAssistantError

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant


class NewsError(Exception):
    """The headlines could not be read."""


class NewsAdapter:
    """Only ever reads: ``news_card.get_entries`` returns data and changes nothing."""

    def __init__(self, hass: HomeAssistant) -> None:
        """Bind to Home Assistant."""
        self._hass = hass

    def exists(self, entity_id: str) -> bool:
        """Return whether the feed sensor exists."""
        return self._hass.states.get(entity_id) is not None

    async def entries(self, entity_id: str, limit: int) -> list[dict[str, Any]]:
        """Return the newest ``limit`` entries of one feed."""
        try:
            res = await self._hass.services.async_call(
                "news_card",
                "get_entries",
                {"entity_id": entity_id, "limit": limit},
                blocking=True,
                return_response=True,
            )
        except HomeAssistantError as err:
            msg = f"{entity_id}: {err}"
            raise NewsError(msg) from err
        feed = cast("dict[str, Any]", (res or {}).get(entity_id) or {})
        if feed.get("error"):
            raise NewsError(f"{entity_id}: {feed['error']}")  # noqa: EM102, TRY003
        return [e for e in feed.get("entries", []) if e.get("title")]
