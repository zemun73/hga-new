"""
Music memory, inside the existing Memory Store.

Nothing here keeps its own database: every fact is a ``MemoryItem`` tagged
``music``, so recall, decay, redaction and the ``hga_memory`` service apply as
they do to every other memory. What kind of knowledge it is stays visible:

- ``scope:explicit``  the user said it ("ovaj album zapamti", "ne sviđa mi se")
- ``scope:assumed``   inferred from behavior (several full plays, early skips);
                       low confidence, never treated as "loves"
- ``scope:session``   what happened in this sitting (not kept long)
- ``scope:long``      repeated, confirmed over days

One play never makes a favorite. An explicit negative always wins.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from .models import MusicItem, fold

if TYPE_CHECKING:
    from ..memory import MemoryStore  # noqa: TID252

SOURCE = "muzički asistent"
ASSUME_AFTER_PLAYS = 4  # full plays of one artist before an assumed liking
SKIP_EARLY_SECONDS = 30


def _day(hours: float) -> str:
    return (datetime.now(UTC) - timedelta(hours=hours)).isoformat()


class MusicMemory:
    """Taste, history and explicit feedback about music."""

    def __init__(self, memory: MemoryStore) -> None:
        """Wrap the shared memory store."""
        self._m = memory

    # -- writing -----------------------------------------------------------

    def record_play(
        self, item: MusicItem, player: str | None, *, full: bool = False
    ) -> None:
        """Remember that ``item`` was played (episodic, short-term)."""
        self._m.remember(
            "episodic",
            f"Pušteno: {item.label()}",
            source=SOURCE,
            tags=["music", "play", "scope:session", f"artist:{fold(item.artist)}"],
            data={
                "uri": item.uri,
                "name": item.name,
                "artist": item.artist,
                "type": item.media_type,
                "provider": item.provider,
                "player": player,
                "full": full,
            },
            confidence=0.6,
        )
        if full and item.artist:
            self._maybe_assume_liking(item.artist)

    def record_skip(self, item: MusicItem, seconds: float | None) -> None:
        """Remember a skip. An early skip is a weak negative, never a ban."""
        early = seconds is not None and seconds < SKIP_EARLY_SECONDS
        self._m.remember(
            "episodic",
            f"Preskočeno{' odmah' if early else ''}: {item.label()}",
            source=SOURCE,
            tags=["music", "skip", "scope:assumed", f"artist:{fold(item.artist)}"],
            data={
                "uri": item.uri,
                "name": item.name,
                "artist": item.artist,
                "early": early,
            },
            confidence=0.4 if early else 0.2,
        )

    def like(self, item: MusicItem, *, why: str = "korisnik je rekao") -> None:
        """Remember an explicit liking (a song, album or artist)."""
        key = f"music-like-{item.media_type}-{fold(item.name)}-{fold(item.artist)}"
        self._m.remember(
            "preference",
            f"Korisniku se sviđa: {item.label()} ({item.media_type})",
            source=f"{SOURCE}: {why}",
            tags=["music", "like", "scope:explicit", f"artist:{fold(item.artist)}"],
            data={
                "uri": item.uri,
                "name": item.name,
                "artist": item.artist,
                "type": item.media_type,
            },
            confidence=0.95,
            key=key,
        )
        # a liking cancels an earlier dislike of the same thing
        for old in self._m.recall_quiet("", tags=["music", "dislike"], limit=200):
            if (
                old.data.get("name") == item.name
                and old.data.get("artist") == item.artist
            ):
                self._m.forget(old.id)

    def dislike(self, item: MusicItem) -> None:
        """Remember that the user does not like this (explicit)."""
        key = f"music-dislike-{item.media_type}-{fold(item.name)}-{fold(item.artist)}"
        self._m.remember(
            "preference",
            f"Korisniku se NE sviđa: {item.label()} ({item.media_type})",
            source=f"{SOURCE}: korisnik je rekao",
            tags=["music", "dislike", "scope:explicit", f"artist:{fold(item.artist)}"],
            data={
                "uri": item.uri,
                "name": item.name,
                "artist": item.artist,
                "type": item.media_type,
            },
            confidence=0.95,
            key=key,
        )
        for old in self._m.recall_quiet("", tags=["music", "like"], limit=200):
            if (
                old.data.get("name") == item.name
                and old.data.get("artist") == item.artist
            ):
                self._m.forget(old.id)

    def block(
        self,
        *,
        artist: str | None = None,
        style: str | None = None,
        item: MusicItem | None = None,
    ) -> str:
        """Never suggest this again (artist, style word, or the current sound)."""
        if item is not None and not artist and not style:
            artist = item.artist or None
            style = None if artist else item.name
        what = artist or style or ""
        if not what:
            return ""
        self._m.remember(
            "preference",
            f"Korisnik ne želi da mu se predlaže: {what}",
            source=f"{SOURCE}: korisnik je rekao",
            tags=[
                "music",
                "block",
                "scope:explicit",
                f"artist:{fold(what)}" if artist else f"style:{fold(what)}",
            ],
            data={"artist": artist, "style": style},
            confidence=1.0,
            key=f"music-block-{fold(what)}",
        )
        return what

    def _maybe_assume_liking(self, artist: str) -> None:
        plays = [
            m
            for m in self._m.recall_quiet(
                "", tags=["music", "play", f"artist:{fold(artist)}"], limit=200
            )
            if m.data.get("full")
        ]
        if len(plays) >= ASSUME_AFTER_PLAYS:
            self._m.remember(
                "preference",
                f"Verovatno voli izvođača: {artist} (pretpostavka, {len(plays)}x)",
                source=f"{SOURCE}: pretpostavka iz ponašanja",
                tags=["music", "like", "scope:assumed", f"artist:{fold(artist)}"],
                data={"artist": artist, "plays": len(plays)},
                confidence=0.5,
                key=f"music-assumed-{fold(artist)}",
            )

    # -- reading -----------------------------------------------------------

    def _tagged(self, *tags: str) -> list:
        return self._m.recall_quiet("", tags=["music", *tags], limit=500)

    def blocked(self) -> tuple[set[str], set[str]]:
        """Return (artists, style words) the user never wants suggested."""
        artists, styles = set(), set()
        for m in self._tagged("block"):
            if m.data.get("artist"):
                artists.add(fold(m.data["artist"]))
            if m.data.get("style"):
                styles.add(fold(m.data["style"]))
        return artists, styles

    def disliked(self) -> set[tuple[str, str]]:
        """Return (name, artist) pairs the user said they do not like."""
        return {
            (fold(m.data.get("name", "")), fold(m.data.get("artist", "")))
            for m in self._tagged("dislike")
        }

    def liked_artists(self, *, explicit_only: bool = False) -> dict[str, float]:
        """Return folded artist -> confidence of the user liking them."""
        out: dict[str, float] = {}
        for m in self._tagged("like"):
            if explicit_only and "scope:explicit" not in m.tags:
                continue
            a = fold(m.data.get("artist", ""))
            if a:
                out[a] = max(out.get(a, 0.0), m.confidence)
        return out

    def last_played(self, item: MusicItem) -> datetime | None:
        """Return when this item (or its track) was last played."""
        best: datetime | None = None
        for m in self._tagged("play"):
            same = m.data.get("uri") == item.uri or (
                fold(m.data.get("name", "")) == fold(item.name)
                and fold(m.data.get("artist", "")) == fold(item.artist)
            )
            if same:
                ts = datetime.fromisoformat(m.created)
                if best is None or ts > best:
                    best = ts
        return best

    def played_since(self, hours: float) -> set[str]:
        """Return the URIs played in the last ``hours`` hours."""
        cutoff = _day(hours)
        return {
            m.data.get("uri", "") for m in self._tagged("play") if m.created >= cutoff
        }

    def play_count(self, artist: str) -> int:
        """Return how many plays of the artist are remembered."""
        return len(self._tagged("play", f"artist:{fold(artist)}"))

    def affinity(self, item: MusicItem) -> tuple[float, list[str]]:
        """
        Return (score, reasons) of how well the item fits what is known.

        Explicit liking adds the most, an assumed one less; a dislike or a
        block removes the item (score -10); an early skip lowers it a little.
        """
        reasons: list[str] = []
        artists, styles = self.blocked()
        if fold(item.artist) in artists:
            return -10.0, ["izvođač je blokiran"]
        if any(s and s in fold(item.name) for s in styles):
            return -10.0, ["stil je blokiran"]
        if (fold(item.name), fold(item.artist)) in self.disliked():
            return -10.0, ["korisnik je rekao da mu se ne sviđa"]
        score = 0.0
        liked = self.liked_artists()
        conf = liked.get(fold(item.artist), 0.0)
        if conf >= 0.9:  # noqa: PLR2004
            score += 2.0
            reasons.append("izričito voli ovog izvođača")
        elif conf:
            score += 0.8
            reasons.append("pretpostavka: verovatno voli ovog izvođača")
        if item.favorite:
            score += 1.5
            reasons.append("u omiljenim")
        skips = [m for m in self._tagged("skip") if m.data.get("uri") == item.uri]
        if skips:
            score -= 0.5 * len(skips)
            reasons.append("ranije preskočeno")
        return score, reasons
