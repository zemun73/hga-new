"""Shared shapes and text helpers of the music subsystem."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any

MEDIA_TYPES = ("artist", "album", "track", "playlist", "radio")
_SPECIAL = str.maketrans({"đ": "dj", "Đ": "dj"})
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def fold(text: str) -> str:
    """Lower-case, no diacritics (š→s, đ→dj), no punctuation, single spaces."""
    text = unicodedata.normalize("NFKD", text.translate(_SPECIAL).lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(_PUNCT.sub(" ", text).split())


def provider_of(uri: str) -> str:
    """Return the provider of a Music Assistant URI (``deezer--X://`` → deezer)."""
    scheme = uri.split("://", 1)[0] if "://" in uri else ""
    name = scheme.split("--", 1)[0] or "unknown"
    # YouTube Music instances are named ytmusic_free / ytmusic_premium...
    return "ytmusic" if name.startswith("ytmusic") else name


@dataclass(slots=True)
class MusicItem:
    """One search or library result, as Music Assistant reported it."""

    uri: str
    name: str
    media_type: str
    artists: list[str] = field(default_factory=list)
    album: str | None = None
    version: str = ""
    favorite: bool = False
    image: str | None = None
    provider: str = ""
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Derive the provider from the URI."""
        if not self.provider:
            self.provider = provider_of(self.uri)

    @property
    def artist(self) -> str:
        """Return the first artist, or an empty string."""
        if self.artists:
            return self.artists[0]
        return self.name if self.media_type == "artist" else ""

    @property
    def key(self) -> tuple[str, str, str]:
        """Return the identity used to remove duplicates across providers."""
        return (fold(self.name), fold(self.artist), self.media_type)

    def label(self) -> str:
        """Return a short human label, e.g. ``Sultans Of Swing - Dire Straits``."""
        base = self.name + (f" ({self.version})" if self.version else "")
        return f"{base} - {self.artist}" if self.artist else base

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict (without the image)."""
        out = asdict(self)
        out.pop("image", None)
        return out


@dataclass(slots=True)
class MusicIntent:
    """What the user wants, as far as the words say."""

    action: str = "unknown"
    text: str = ""
    language: str = "sr"
    query: str = ""
    artist: str | None = None
    track: str | None = None
    album: str | None = None
    media_type: str | None = None
    genre: str | None = None
    era: str | None = None
    origin: str | None = None  # domestic | foreign
    mood: str | None = None
    occasion: str | None = None  # slava, svadba, ples, vecera...
    energy: str | None = None  # calmer | livelier
    vocals: str | None = None  # none | female | male
    similar_to: str | None = None
    source: str | None = None  # deezer | youtube | library | radio
    player: str | None = None  # the words naming a player
    all_players: bool = False
    enqueue: str | None = None  # next | add | replace
    refers_previous: bool = False
    surprise: bool = False
    favorite_mix: bool = False
    own_favorites: bool = False  # "what I love": the favourite songs, no name
    long_unplayed: bool = False
    resume_last: bool = False
    best_of: bool = False
    volume: int | None = None
    volume_delta: int | None = None
    flag: bool | None = None  # shuffle / repeat on or off

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict without empty values."""
        return {k: v for k, v in asdict(self).items() if v not in (None, "", False)}


@dataclass(slots=True)
class PlayerInfo:
    """One Music Assistant player as Home Assistant shows it."""

    entity_id: str
    name: str
    state: str
    area: str | None = None
    playing: bool = False
    available: bool = True
    features: int = 0
    group_members: list[str] = field(default_factory=list)
    active_queue: str | None = None
    media_title: str | None = None
    media_artist: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict."""
        return asdict(self)
