"""
Unified search: all providers in parallel, merged, de-duplicated and ranked.

Only what Music Assistant returned is ever offered; nothing is invented. A
provider that fails does not fail the search (the others still answer); when
every call fails the error is raised so the caller can say so honestly.
Ranking weighs: how well the name matches, whether the type is what was
asked for, favorites, what memory knows (likes, skips, blocks), where the
item comes from and how recently it was played (for "long unplayed").
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from .adapter import MusicAssistantError
from .models import MusicItem, fold, provider_of

if TYPE_CHECKING:
    from .adapter import MusicAssistantAdapter
    from .reasoning import Query, SearchPlan
    from .taste import MusicMemory

TIMEOUT = 12
AMBIGUITY_GAP = 0.35
_QUALITY = {
    "library": 0.4,
    "filesystem": 0.4,
    "plex": 0.4,
    "deezer": 0.3,
    "ytmusic": 0.1,  # last resort: lossy, used when nothing else has the song
}


@dataclass(slots=True)
class SearchResult:
    """The merged, ranked answer of one plan."""

    items: list[MusicItem] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    providers: list[str] = field(default_factory=list)
    ambiguous: bool = False
    options: list[MusicItem] = field(default_factory=list)
    filtered_by_provider: str | None = None


def match_score(want: str, item: MusicItem) -> float:
    """Return 0..1 how well ``item`` matches the wanted words."""
    w = fold(want)
    if not w:
        return 0.0
    names = [fold(item.name), fold(f"{item.artist} {item.name}"), fold(item.artist)]
    if w in names[:1] or w == names[2]:
        return 1.0
    if any(w == n for n in names):
        return 0.95
    tokens = set(w.split())
    best = 0.0
    for n in names:
        nt = set(n.split())
        if not nt:
            continue
        overlap = len(tokens & nt) / max(len(tokens), 1)
        if n.startswith(w):
            overlap = max(overlap, 0.85)
        elif w in n:
            overlap = max(overlap, 0.75)
        best = max(best, overlap)
    return best


_STREAMING = {"ytmusic": "YouTube Music", "deezer": "Deezer"}


class UnifiedSearch:
    """Runs a ``SearchPlan`` against Music Assistant."""

    def __init__(self, adapter: MusicAssistantAdapter, memory: MusicMemory) -> None:
        """Bind to the adapter and the music memory."""
        self._a = adapter
        self._mem = memory

    async def _one(self, q: Query) -> list[MusicItem]:
        async with asyncio.timeout(TIMEOUT):
            if q.favorite or q.random or not q.text:
                out: list[MusicItem] = []
                for mtype in q.types:
                    if mtype == "artist" or mtype == "radio":  # noqa: PLR1714
                        continue
                    out += await self._a.library(
                        mtype,
                        favorite=True if q.favorite else None,
                        order_by="random" if q.random else None,
                        limit=40 if q.random else 25,
                    )
                return out
            return await self._a.search(
                q.text,
                q.types,
                artist=q.artist,
                album=q.album,
                library_only=q.library_only,
            )

    async def run(self, plan: SearchPlan) -> SearchResult:
        """Search in parallel, merge, drop blocked/unwanted, rank."""
        res = SearchResult()
        if not plan.queries:
            return res
        answers = await asyncio.gather(
            *(self._one(q) for q in plan.queries), return_exceptions=True
        )
        merged: dict[tuple[str, str, str], MusicItem] = {}
        for q, ans in zip(plan.queries, answers, strict=True):
            if isinstance(ans, BaseException):
                text = "timeout" if isinstance(ans, TimeoutError) else str(ans)
                res.errors.append(f"{q.text or q.types}: {text}")
                continue
            for item in ans:
                item.score = 0.0
                prev = merged.get(item.key)
                if prev is None or self._better_source(item, prev):
                    if prev is not None and prev.favorite:
                        item.favorite = True
                    merged[item.key] = item
        if res.errors and len(res.errors) == len(plan.queries):
            raise MusicAssistantError("; ".join(res.errors))
        items = list(merged.values())
        res.providers = sorted({i.provider for i in items})
        if plan.provider:
            items = [i for i in items if i.provider == plan.provider]
            res.filtered_by_provider = plan.provider
        if plan.unplayed_days:
            cutoff = datetime.now(UTC) - timedelta(days=plan.unplayed_days)
            items = [
                i
                for i in items
                if (lp := self._mem.last_played(i)) is None or lp < cutoff
            ]
            random.shuffle(items)
        if plan.exclude_uris:
            items = [i for i in items if i.uri not in plan.exclude_uris]
        if plan.avoid_artist:
            items = [i for i in items if fold(i.artist) != fold(plan.avoid_artist)]
        ranked = self._rank(items, plan)
        res.items = [i for i in ranked if i.score > -5]  # noqa: PLR2004
        if plan.blend and not plan.provider:
            await self._blend_streaming(res, plan.blend)
        self._ambiguity(res, plan)
        return res

    async def _blend_streaming(self, res: SearchResult, count: int) -> None:
        """
        Mix YouTube Music and Deezer songs by the mix's own artists into the list.

        Plex stays the base (best sound); the two streaming services add variety,
        so one mix draws on all three. Best effort: a slow or failing service
        never touches the Plex mix.
        """
        artists: list[str] = []
        for it in res.items[:15]:
            if it.artist and it.artist not in artists:
                artists.append(it.artist)
        random.shuffle(artists)
        artists = artists[:4]
        if not artists:
            return

        async def one(artist: str) -> list[MusicItem]:
            async with asyncio.timeout(TIMEOUT):
                return await self._a.search(artist, ["track"], artist=artist, limit=20)

        answers = await asyncio.gather(
            *(one(a) for a in artists), return_exceptions=True
        )
        have = {i.key for i in res.items}
        heard = {(fold(i.name), fold(i.artist)) for i in res.items}
        extra: dict[str, list[MusicItem]] = {"ytmusic": [], "deezer": []}
        for artist, ans in zip(artists, answers, strict=True):
            if isinstance(ans, BaseException):
                continue
            taken = {"ytmusic": 0, "deezer": 0}
            for item in ans:
                song = (fold(item.name), fold(item.artist))
                if (
                    item.provider in extra
                    and fold(item.artist) == fold(artist)
                    and item.key not in have
                    and song not in heard
                    and taken[item.provider] < 2  # noqa: PLR2004
                ):
                    item.reasons = [f"{_STREAMING[item.provider]}, radi raznovrsnosti"]
                    extra[item.provider].append(item)
                    have.add(item.key)
                    heard.add(song)
                    taken[item.provider] += 1
        for songs in extra.values():
            random.shuffle(songs)
        picked: list[MusicItem] = []
        while len(picked) < count and (extra["ytmusic"] or extra["deezer"]):
            for provider in ("deezer", "ytmusic"):  # alternate: both are heard
                if extra[provider] and len(picked) < count:
                    picked.append(extra[provider].pop())
        for item in picked:
            res.items.insert(random.randint(1, max(1, min(len(res.items), 20))), item)  # noqa: S311

    @staticmethod
    def _better_source(new: MusicItem, old: MusicItem) -> bool:
        return _QUALITY.get(new.provider, 0.1) > _QUALITY.get(old.provider, 0.1)

    def _rank(self, items: list[MusicItem], plan: SearchPlan) -> list[MusicItem]:
        want = plan.want_track or plan.want_album or plan.want_artist or ""
        for it in items:
            s = 0.0
            reasons: list[str] = []
            if want:
                m = match_score(want, it)
                s += 3.0 * m
                if m >= 0.95:  # noqa: PLR2004
                    reasons.append("tačno poklapanje imena")
            if (
                plan.want_artist
                and plan.want_track
                and fold(it.artist) == fold(plan.want_artist)
            ):
                s += 1.5
                reasons.append("izvođač se poklapa")
            if plan.prefer_types and it.media_type in plan.prefer_types:
                s += 1.0 - 0.15 * plan.prefer_types.index(it.media_type)
            s += _QUALITY.get(it.provider, 0.1)
            if plan.boost_words and any(
                fold(w) in fold(f"{it.name} {it.version}") for w in plan.boost_words
            ):
                s += 2.0
                reasons.append("poklapa traženi stil")
            aff, why = self._mem.affinity(it)
            s += aff
            reasons += why
            if it.favorite and "u omiljenim" not in reasons:
                s += 1.0
                reasons.append("u omiljenim")
            it.score, it.reasons = round(s, 3), reasons
        return sorted(items, key=lambda i: i.score, reverse=True)

    @staticmethod
    def _ambiguity(res: SearchResult, plan: SearchPlan) -> None:
        """Mark real ambiguity: same name, different artists, near-equal score."""
        top = res.items[:3]
        if len(top) < 2:  # noqa: PLR2004
            return
        if plan.want_artist and any(
            fold(i.artist) == fold(plan.want_artist) for i in top
        ):
            return  # the user named the artist: nothing to ask
        a, b = top[0], top[1]
        same_kind = a.media_type == b.media_type and fold(a.name) == fold(b.name)
        if (
            same_kind
            and fold(a.artist) != fold(b.artist)
            and a.score - b.score < AMBIGUITY_GAP
        ):
            res.ambiguous = True
            res.options = [i for i in top if fold(i.name) == fold(a.name)][:3]


def providers_of(uris: list[str]) -> list[str]:
    """Return the sorted distinct providers of some URIs."""
    return sorted({provider_of(u) for u in uris})
