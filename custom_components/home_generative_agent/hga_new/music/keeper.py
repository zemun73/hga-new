"""
Keep the music going: when the queue runs low, the model finds more songs.

Every minute, while a player we started is playing, the queue is read. When
only a few songs are left, the model is asked for search phrases that fit
what has been playing (and the hour); Music Assistant searches them; the model
then picks the best songs among the REAL results (it can only choose from the
numbered list, never name a song itself); the songs are added to the end of
the queue through the Tool Gateway. There is no hurry: the queue still holds
minutes of music, so the models get a long time to answer. If they do not
answer, the best songs by the usual ranking (taste, favourites) are added.
Music Assistant's own radio mode, when on, keeps the queue full and this does
nothing.
"""

from __future__ import annotations

import logging
import time
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.helpers.event import async_track_time_interval

from ..climate_brain import ask_json, parse_json_object  # noqa: TID252
from ..model_router.router import TaskProfile  # noqa: TID252
from .models import fold
from .reasoning import Query, SearchPlan

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .adapter import MusicAssistantAdapter
    from .models import MusicItem, PlayerInfo
    from .playback import PlaybackOrchestrator
    from .search import UnifiedSearch
    from .session import MusicSession

LOGGER = logging.getLogger(__name__)

INTERVAL_S = 60
LOW = 3  # songs left at which more are found
READ_LIMIT = 60  # a longer queue is left alone
ADD_MAX = 5
ALBUM_MAX = 25  # songs of one album lined up at once
THEME_ADD = 10  # songs the model lines up at once for a free-text request
MIN_GAP_S = 240.0  # after a round, wait before the next one
MAX_ROUNDS_PER_HOUR = 8
PER_ARTIST = 2
ASK_TIMEOUT_S = 90.0  # the queue still holds minutes of music: no hurry
# Best quality: the planning (strongest) models are asked first, the quick ones
# only if those do not answer. The advisers' usual "iceman first" is dropped.
BEST_PROFILES = (TaskProfile.PLAN, TaskProfile.PLAN, TaskProfile.FAST)


def _item_list(queue: dict[str, Any]) -> list[Any]:
    """Return the queue's songs: ``queue_items`` (``items`` is only a count)."""
    for key in ("queue_items", "items"):
        got = queue.get(key)
        if isinstance(got, list):
            return got
    return []


def queue_left(queue: dict[str, Any], limit: int = READ_LIMIT) -> int | None:
    """Return how many songs are left after the current one (None: unknown)."""
    total = queue.get("items")
    index = queue.get("current_index")
    if not isinstance(total, int | list):
        total = queue.get("queue_items")
    if isinstance(total, list):
        total = len(total) if len(total) < limit else None
    if isinstance(total, int) and isinstance(index, int):
        return max(total - index - 1, 0)
    if "next_item" in queue:
        return 0 if not queue.get("next_item") else None
    return None


def queue_uris(queue: dict[str, Any]) -> set[str]:
    """Return every uri the queue holds."""
    out: set[str] = set()
    for raw in _item_list(queue):
        if not isinstance(raw, dict):
            continue
        media: dict[str, Any] = (
            raw["media_item"] if isinstance(raw.get("media_item"), dict) else raw
        )
        uri = media.get("uri") or raw.get("uri")
        if uri:
            out.add(str(uri))
    return out


PHRASES = (
    "Pomažeš da muzika nastavi da svira. Dobijaš šta se do sada slušalo i sat. "
    "Predloži 3 kratke fraze za pretragu pesama (izvođač, pesma ili žanr, "
    "2-4 reči) koje se nastavljaju na to što svira, a ako je navedeno šta je "
    "korisnik tražio, drži se toga, bez ponavljanja istih "
    'pesama. Vrati SAMO JSON: {"search": ["...", "...", "..."]}'
)
PICK = (
    "Biraš koje pesme da se dodaju na kraj reda da muzika nastavi da svira "
    "prirodno posle onoga što se slušalo. Dobijaš numerisan spisak PRAVIH "
    "rezultata pretrage. Izaberi najviše {n} brojeva sa spiska, redom kojim "
    "treba da sviraju: da se uklapaju u raspoloženje i sat, da se ne ponavlja "
    "isti izvođač i da ne budu loše obrade ili uživo snimci ako ima boljih. "
    "Ako je navedeno šta je korisnik tražio, to je glavno merilo. "
    'Vrati SAMO JSON: {{"pick": [3, 1, 7]}}'
)


ALBUM_PICK = (
    "Slažeš ostatak albuma u red za slušanje. Dobijaš numerisan spisak PRAVIH "
    "rezultata pretrage za pesme tog albuma, svaki sa izvorom u uglastoj "
    "zagradi: library/filesystem/plex je lokalni server, deezer (FLAC), "
    "ytmusic (sa gubicima, samo ako pesme nema drugde). Isti naslov može da "
    "stoji na više izvora: uzmi JEDNU "
    "verziju, onu najboljeg kvaliteta zvuka (prvo lokalni server ako je "
    "lossless, pa Deezer, pa YouTube Music), osim ako je ta verzija uživo ili "
    "loša obrada. Najviše {n} brojeva, redom kojim pesme idu na albumu. "
    'Vrati SAMO JSON: {{"pick": [3, 1, 7]}}'
)
SOURCE_RANK = {"library": 0, "filesystem": 0, "plex": 0, "deezer": 1, "ytmusic": 2}


def album_messages(labels: list[str], album: str, count: int) -> list[dict[str, str]]:
    """Return the question that asks the model to pick the best copies."""
    listing = "\n".join(f"{n}. {c}" for n, c in enumerate(labels, 1))
    return [
        {"role": "system", "content": ALBUM_PICK.format(n=count)},
        {
            "role": "user",
            "content": (
                f"Album: {album[:120]}.\nSpisak:\n{listing}\nOdgovori samo JSON."
            ),
        },
    ]


def _asked(theme: str) -> str:
    return f"Korisnik je tražio: „{theme[:120]}“. " if theme else ""


def phrases_messages(
    history: list[str], hour: str, theme: str = ""
) -> list[dict[str, str]]:
    """Return the question that asks the model for search phrases."""
    return [
        {"role": "system", "content": PHRASES},
        {
            "role": "user",
            "content": (
                f"{_asked(theme)}Sat: {hour}. Slušalo se (od starijeg ka novijem): "
                f"{'; '.join(history) or 'ništa'}.\nOdgovori samo JSON."
            ),
        },
    ]


def parse_phrases(text: str) -> list[str]:
    """Return up to three search phrases from the model's answer."""
    raw = parse_json_object(text)
    words = raw.get("search") if raw else None
    if not isinstance(words, list):
        return []
    return [w.strip()[:40] for w in words if isinstance(w, str) and w.strip()][:3]


def pick_messages(
    labels: list[str],
    history: list[str],
    hour: str,
    theme: str = "",
    count: int = ADD_MAX,
) -> list[dict[str, str]]:
    """Return the question that asks the model to pick songs from a list."""
    listing = "\n".join(f"{n}. {c}" for n, c in enumerate(labels, 1))
    return [
        {"role": "system", "content": PICK.format(n=count)},
        {
            "role": "user",
            "content": (
                f"{_asked(theme)}Sat: {hour}. "
                f"Slušalo se: {'; '.join(history) or 'ništa'}.\n"
                f"Spisak:\n{listing}\nOdgovori samo JSON."
            ),
        },
    ]


def parse_picks(text: str, count: int) -> list[int]:
    """Return the distinct valid 1-based numbers the model picked."""
    raw = parse_json_object(text)
    nums = raw.get("pick") if raw else None
    if not isinstance(nums, list):
        return []
    out: list[int] = []
    for n in nums:
        if isinstance(n, int) and 1 <= n <= count and n not in out:
            out.append(n)
    return out


class QueueKeeper:
    """Watches the queue of the player in use and refills it with the model."""

    def __init__(  # noqa: PLR0913
        self,
        hass: HomeAssistant,
        adapter: MusicAssistantAdapter,
        playback: PlaybackOrchestrator,
        session: MusicSession,
        search: UnifiedSearch,
        router: Any,
    ) -> None:
        """Bind the pieces."""
        self._hass = hass
        self._a = adapter
        self._pb = playback
        self._s = session
        self._search = search
        self._router = router
        self.best_quality = True
        self._models: list[str] = []
        self._busy = False
        self._last_round = 0.0
        self._rounds: list[float] = []
        self._cancel: Any = None
        self.status: dict[str, Any] = {
            "rounds": 0,
            "added": 0,
            "last": None,
            "models": [],
            "best_quality": True,
        }

    def async_start(self) -> None:
        """Start the minute check."""
        self._cancel = async_track_time_interval(
            self._hass,
            self._tick,
            timedelta(seconds=INTERVAL_S),
            cancel_on_shutdown=True,
        )

    def async_stop(self) -> None:
        """Stop the minute check."""
        if self._cancel:
            self._cancel()
            self._cancel = None

    def _player(self) -> PlayerInfo | None:
        eid = self._s.player
        if not eid or self._s.current is None:
            return None
        player = next((p for p in self._pb.players() if p.entity_id == eid), None)
        if player is None or not player.playing or not player.available:
            return None
        return player

    async def _tick(self, _now: Any = None) -> None:
        if self._busy:
            return
        player = self._player()
        if player is None:
            return
        now = time.monotonic()
        self._rounds = [t for t in self._rounds if now - t < 3600]  # noqa: PLR2004
        if (
            now - self._last_round < MIN_GAP_S
            or len(self._rounds) >= MAX_ROUNDS_PER_HOUR
        ):
            return
        queue = await self._pb.queue_of(player, READ_LIMIT)
        if not queue:
            return
        left = queue_left(queue)
        if left is None or left > LOW:
            return
        self._busy = True
        self._last_round = now
        self._rounds.append(now)
        try:
            await self._refill(player, queue)
        except Exception as err:  # noqa: BLE001  music must never break the house
            self.status["last"] = f"greška: {err}"[:200]
            LOGGER.warning("music keeper failed: %s", err)
        finally:
            self._busy = False

    def fill_now(self, player: PlayerInfo, theme: str, start: bool = False) -> None:  # noqa: FBT001, FBT002
        """
        Line up songs for a free-text request now.

        With ``start`` nothing is playing yet: the first pick is played, the rest
        are added behind it.
        """
        if self._busy:
            return
        self._hass.async_create_task(self._fill_theme(player, theme, start))

    async def _fill_theme(
        self,
        player: PlayerInfo,
        theme: str,
        start: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        self._busy = True
        try:
            queue = await self._pb.queue_of(player, READ_LIMIT) or {}
            await self._refill(
                player, queue, theme=theme, add_max=THEME_ADD, start=start
            )
        except Exception as err:  # noqa: BLE001  music must never break the house
            self.status["last"] = f"greška: {err}"[:200]
            LOGGER.warning("music keeper failed: %s", err)
        finally:
            self._busy = False

    def fill_album(self, player: PlayerInfo, album: MusicItem, first_uri: str) -> None:
        """Line up the rest of an album; the model picks the best-sounding copy."""
        self._hass.async_create_task(self._fill_album(player, album, first_uri))

    async def _fill_album(
        self, player: PlayerInfo, album: MusicItem, first_uri: str
    ) -> None:
        try:
            await self._album_round(player, album, first_uri)
        except Exception as err:  # noqa: BLE001  music must never break the house
            self.status["last"] = f"greška: {err}"[:200]
            LOGGER.warning("music keeper failed: %s", err)

    async def _album_round(
        self, player: PlayerInfo, album: MusicItem, first_uri: str
    ) -> None:
        self.status["rounds"] += 1
        self._models = []
        want = fold(album.name)
        found = await self._a.search(
            album.name,
            ["track"],
            artist=album.artist or None,
            album=album.name,
            limit=40,
        )
        cands = [
            t
            for t in found
            if t.media_type == "track"
            and t.uri != first_uri
            and (not t.album or want in fold(t.album))
        ]
        if not cands:
            self.status["last"] = f"album {album.label()}: nema više pesama"
            return
        labels = [f"{c.label()} [{c.provider}]" for c in cands]
        routed = await self._ask(album_messages(labels, album.label(), ALBUM_MAX))
        nums = parse_picks(routed.result.text or "", len(cands)) if routed else []
        picks = [cands[n - 1] for n in nums] or self._album_by_rule(cands)
        how = "AI izbor" if nums else "pravilo izvora"
        added: list[str] = []
        for item in picks[:ALBUM_MAX]:
            res = await self._pb.play(item, player, enqueue="add")
            if not res.ok:
                break
            self._s.recommended.append(item.uri)
            added.append(f"{item.label()} [{item.provider}]")
        self.status["added"] += len(added)
        self.status["models"] = list(self._models)
        who = ", ".join(dict.fromkeys(self._models)) or "bez modela"
        self.status["last"] = (
            f"[{who}] album {album.label()}, {how}: " + "; ".join(added)
        )[:500]

    @staticmethod
    def _album_by_rule(cands: list[MusicItem]) -> list[MusicItem]:
        """One copy of each title: the best source (server, Deezer, YouTube)."""
        best: dict[str, MusicItem] = {}
        for c in cands:
            key = fold(c.name)
            cur = best.get(key)
            rank = SOURCE_RANK.get(c.provider, 3)
            if cur is None or rank < SOURCE_RANK.get(cur.provider, 3):
                best[key] = c
        return list(best.values())

    async def _refill(
        self,
        player: PlayerInfo,
        queue: dict[str, Any],
        theme: str = "",
        add_max: int = ADD_MAX,
        start: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        from homeassistant.util import dt as dt_util  # noqa: PLC0415

        self.status["rounds"] += 1
        self._models = []
        self.status["best_quality"] = self.best_quality
        history = [i.label() for i in list(self._s.history)[-8:]]
        if self._s.current:
            history.append(self._s.current.label())
        phrases = await self._phrases(history, f"{dt_util.now():%H:%M}", theme)
        used = "AI"
        if not phrases and not theme:
            phrases = [self._s.artist] if self._s.artist else []
            used = "pravila"
        if not phrases:
            self.status["last"] = "nema šta da se traži"
            return
        skip = (
            queue_uris(queue)
            | {i.uri for i in self._s.history}
            | set(self._s.recommended)
        )
        if self._s.current:
            skip.add(self._s.current.uri)
        plan = SearchPlan(
            queries=[Query(text=p, types=["track"]) for p in phrases[:3]],
            prefer_types=["track"],
            exclude_uris=sorted(skip),
        )
        found = await self._search.run(plan)
        cands = [i for i in found.items if i.media_type == "track"][:25]
        if not cands:
            self.status["last"] = (
                f"pretraga ({', '.join(phrases)}) nije dala ništa novo"
            )
            return
        chosen = await self._pick(
            cands, history, f"{dt_util.now():%H:%M}", theme, add_max
        )
        how = "AI izbor" if chosen else "poredak po ukusu"
        picks = chosen or self._by_rank(cands)[:add_max]
        added: list[str] = []
        for n, item in enumerate(picks):
            first = start and n == 0
            res = await self._pb.play(item, player, enqueue=None if first else "add")
            if not res.ok:
                self.status["last"] = f"dodavanje stalo: {res.message}"[:200]
                break
            self._s.recommended.append(item.uri)
            added.append(item.label())
        self.status["added"] += len(added)
        self.status["models"] = list(self._models)
        if added:
            who = ", ".join(dict.fromkeys(self._models)) or "bez modela"
            self.status["last"] = (
                f"[{who}] {used} fraze [{', '.join(phrases)}], {how}"
                + (f", tema '{theme}'" if theme else "")
                + ": "
                + "; ".join(added)
            )[:500]

    async def _ask(self, messages: list[dict[str, str]]) -> Any:
        """Ask the model (best quality first when asked); remember who answered."""
        if self.best_quality:
            routed, _err = await ask_json(
                self._router, messages, ASK_TIMEOUT_S, prefer=(), profiles=BEST_PROFILES
            )
        else:
            routed, _err = await ask_json(self._router, messages, ASK_TIMEOUT_S)
        if routed is not None:
            self._models.append(str(routed.model_key))
        return routed

    async def _phrases(
        self, history: list[str], hour: str, theme: str = ""
    ) -> list[str]:
        routed = await self._ask(phrases_messages(history, hour, theme))
        return parse_phrases(routed.result.text or "") if routed else []

    async def _pick(
        self,
        cands: list[MusicItem],
        history: list[str],
        hour: str,
        theme: str = "",
        add_max: int = ADD_MAX,
    ) -> list[MusicItem]:
        labels = [c.label() for c in cands]
        routed = await self._ask(pick_messages(labels, history, hour, theme, add_max))
        nums = parse_picks(routed.result.text or "", len(cands)) if routed else []
        return self._limit_artists([cands[n - 1] for n in nums])[:add_max]

    def _by_rank(self, cands: list[MusicItem]) -> list[MusicItem]:
        return self._limit_artists(cands)[:ADD_MAX]

    @staticmethod
    def _limit_artists(items: list[MusicItem]) -> list[MusicItem]:
        count: dict[str, int] = {}
        out: list[MusicItem] = []
        for i in items:
            key = fold(i.artist)
            if count.get(key, 0) >= PER_ARTIST:
                continue
            count[key] = count.get(key, 0) + 1
            out.append(i)
        return out
