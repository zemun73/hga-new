"""
The one door to Music Assistant.

Only documented Home Assistant services are used (checked against the
running instance on 2026-12-09):

- ``music_assistant.search``      name, media_type[], artist, album, ...
- ``music_assistant.get_library`` media_type, favorite, search, order_by, ...
- ``music_assistant.get_queue``   (target: a Music Assistant player)

Reads only. Everything that changes playback goes through the Tool Gateway
(``playback.py``), never through this adapter.

Providers are not assumed: the ones that answered (the scheme of the URIs in
the answers) are what is available, and a failed call marks the source as
failing for the status view.
"""

# ruff: noqa: PLR0913, PLC0415

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

from homeassistant.exceptions import HomeAssistantError

from .models import MEDIA_TYPES, MusicItem, PlayerInfo, fold

if TYPE_CHECKING:
    from collections.abc import Iterable

    from homeassistant.core import HomeAssistant

LOGGER = logging.getLogger(__name__)
DOMAIN = "music_assistant"
_PLAY_MEDIA = 512  # MediaPlayerEntityFeature.PLAY_MEDIA
_PLURAL = {
    "artist": "artists",
    "album": "albums",
    "track": "tracks",
    "playlist": "playlists",
    "radio": "radio",
}
_UNAVAILABLE = {"unavailable", "unknown"}


class MusicAssistantError(Exception):
    """Music Assistant did not answer, or answered with an error."""


def parse_item(raw: dict[str, Any], media_type: str | None = None) -> MusicItem | None:
    """Turn one Music Assistant item into a ``MusicItem`` (None if unusable)."""
    uri = raw.get("uri")
    name = raw.get("name")
    mtype = raw.get("media_type") or media_type
    if not uri or not name or mtype not in MEDIA_TYPES:
        return None
    album = raw.get("album")
    return MusicItem(
        uri=str(uri),
        name=str(name),
        media_type=str(mtype),
        artists=[str(a["name"]) for a in raw.get("artists") or [] if a.get("name")]
        or ([str(raw["artist"])] if raw.get("artist") else []),
        album=str(album["name"]) if isinstance(album, dict) else None,
        version=str(raw.get("version") or ""),
        favorite=bool(raw.get("favorite")),
        image=raw.get("image"),
    )


class MusicAssistantAdapter:
    """Search, library, queue and players of Music Assistant."""

    def __init__(self, hass: HomeAssistant, entry_id: str | None = None) -> None:
        """``entry_id`` is found when omitted (the only loaded MA entry)."""
        self._hass = hass
        self._entry_id = entry_id
        self.providers_seen: set[str] = set()
        self.last_error: str | None = None

    # -- discovery ---------------------------------------------------------

    def forget_entry(self) -> None:
        """Drop the remembered config entry so the next call finds it again."""
        self._entry_id = None

    def entry_id(self) -> str:
        """Return the Music Assistant config entry id."""
        if self._entry_id:
            return self._entry_id
        entries = [
            e
            for e in self._hass.config_entries.async_entries(DOMAIN)
            if e.state.value == "loaded"
        ]
        if not entries:
            msg = "Music Assistant is not set up (no loaded config entry)."
            raise MusicAssistantError(msg)
        self._entry_id = entries[0].entry_id
        return self._entry_id

    def players(self) -> list[PlayerInfo]:
        """Return the Music Assistant players, from their real states."""
        from homeassistant.helpers import (
            area_registry as ar,
        )
        from homeassistant.helpers import (
            device_registry as dr,
        )
        from homeassistant.helpers import (
            entity_registry as er,
        )

        ent_reg = er.async_get(self._hass)
        dev_reg = dr.async_get(self._hass)
        area_reg = ar.async_get(self._hass)
        out: list[PlayerInfo] = []
        for st in self._hass.states.async_all("media_player"):
            reg = ent_reg.async_get(st.entity_id)
            is_ma = (reg is not None and reg.platform == DOMAIN) or (
                "mass_player_type" in st.attributes or "active_queue" in st.attributes
            )
            if not is_ma:
                continue
            area_id = reg.area_id if reg else None
            if reg and not area_id and reg.device_id:
                dev = dev_reg.async_get(reg.device_id)
                area_id = dev.area_id if dev else None
            area = area_reg.async_get_area(area_id) if area_id else None
            features = int(st.attributes.get("supported_features") or 0)
            out.append(
                PlayerInfo(
                    entity_id=st.entity_id,
                    name=str(st.attributes.get("friendly_name") or st.entity_id),
                    state=st.state,
                    area=area.name if area else None,
                    playing=st.state in ("playing", "buffering"),
                    available=st.state not in _UNAVAILABLE,
                    features=features,
                    group_members=list(st.attributes.get("group_members") or []),
                    active_queue=st.attributes.get("active_queue"),
                    media_title=st.attributes.get("media_title"),
                    media_artist=st.attributes.get("media_artist"),
                )
            )
        return out

    def can_play(self, player: PlayerInfo) -> bool:
        """Return whether the player is available and can play media."""
        return player.available and bool(player.features & _PLAY_MEDIA)

    # -- reads -------------------------------------------------------------

    async def _call(self, service: str, data: dict[str, Any]) -> dict[str, Any]:
        try:
            res = await self._hass.services.async_call(
                DOMAIN, service, data, blocking=True, return_response=True
            )
        except HomeAssistantError as err:
            self.last_error = f"{service}: {err}"
            raise MusicAssistantError(self.last_error) from err
        if not isinstance(res, dict):
            self.last_error = f"{service}: unexpected answer"
            raise MusicAssistantError(self.last_error)
        return res

    async def search(
        self,
        name: str,
        media_types: Iterable[str] = MEDIA_TYPES,
        *,
        artist: str | None = None,
        album: str | None = None,
        library_only: bool = False,
        limit: int = 5,
    ) -> list[MusicItem]:
        """Search all providers; return normalized items (never invented)."""
        data: dict[str, Any] = {
            "config_entry_id": self.entry_id(),
            "name": name,
            "media_type": [t for t in media_types if t in MEDIA_TYPES],
        }
        if artist:
            data["artist"] = artist
        if album:
            data["album"] = album
        # services.yaml groups limit/library_only in a UI section; section
        # fields are sent flat (the nested form is refused with HTTP 400).
        data["limit"] = limit
        if library_only:
            data["library_only"] = True
        res = await self._call("search", data)
        return self._items(res, data["media_type"])

    async def library(
        self,
        media_type: str,
        *,
        favorite: bool | None = None,
        search: str | None = None,
        order_by: str | None = None,
        limit: int = 25,
    ) -> list[MusicItem]:
        """Read the Music Assistant library."""
        data: dict[str, Any] = {
            "config_entry_id": self.entry_id(),
            "media_type": media_type,
            "limit": limit,
        }
        if favorite is not None:
            data["favorite"] = favorite
        if search:
            data["search"] = search
        if order_by:
            data["order_by"] = order_by
        res = await self._call("get_library", data)
        out: list[MusicItem] = []
        for raw in res.get("items") or []:
            item = parse_item(raw, media_type)
            if item:
                out.append(item)
        self.providers_seen.update(i.provider for i in out)
        return out

    async def queue(self, entity_id: str, limit: int = 10) -> dict[str, Any]:
        """Return the queue of a player (details and the first ``limit`` items)."""
        try:
            res = await self._hass.services.async_call(
                DOMAIN,
                "get_queue",
                {"entity_id": entity_id, "limit": limit},
                blocking=True,
                return_response=True,
            )
        except HomeAssistantError as err:
            self.last_error = f"get_queue: {err}"
            raise MusicAssistantError(self.last_error) from err
        data = (res or {}).get(entity_id)
        if not isinstance(data, dict):
            msg = f"get_queue: no queue for {entity_id}"
            raise MusicAssistantError(msg)
        return data

    def _items(self, res: dict[str, Any], types: list[str]) -> list[MusicItem]:
        out: list[MusicItem] = []
        for mtype in types:
            for raw in res.get(_PLURAL[mtype]) or []:
                item = parse_item(raw, mtype)
                if item:
                    out.append(item)
        self.providers_seen.update(i.provider for i in out)
        return out


def match_player(
    words: str | None, players: list[PlayerInfo]
) -> tuple[PlayerInfo | None, list[PlayerInfo]]:
    """
    Find the player the words name.

    Returns (player, candidates): ``player`` when exactly one fits, otherwise
    None and the candidates (empty when nothing fits). Words are compared with
    names and areas, ignoring diacritics; a known spelling variant of the
    Cambridge streamer ("kembridz", "cambridge") also fits.
    """
    if not words:
        return None, []
    want = re.sub(r"\btelevizor\w*", "tv", fold(words))
    for alias in ("cambridge", "kembridz", "kembridz", "cambrige"):
        want = want.replace(alias, "cambr")
    tokens = [t[:4] for t in want.split() if len(t) > 3]  # noqa: PLR2004
    hits: list[PlayerInfo] = []
    for p in players:
        hay = fold(f"{p.name} {p.area or ''}").replace("cambrige", "cambr")
        hay = hay.replace("cambridge", "cambr")
        if any(t in hay for t in tokens) or (
            re.search(r"\btv\b", want) and re.search(r"\btv\b", hay)
        ):
            hits.append(p)
    exact = [p for p in hits if fold(p.name).replace("cambrige", "cambr") in want]
    if len(exact) == 1:
        return exact[0], exact
    if len(hits) == 1:
        return hits[0], hits
    return None, hits
