"""
Music Agent: one sentence in, one honest short answer out.

Pipeline: understand (intent) -> session context -> reasoning (plan) ->
unified search -> choice -> playback through the Tool Gateway -> check what
the player did -> remember. Asks only when something is really ambiguous
(several players, the same title by different artists, "this" with nothing to
refer to) and keeps the open question in the session, so "prvi" or "u dnevnu
sobu" answers it. Replies are short and in the language of the request.
"""

# ruff: noqa: FBT003, PLR0911, PLR0913, ARG002

from __future__ import annotations

import logging
import random
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .adapter import MusicAssistantError
from .intent import parse
from .models import MusicIntent, MusicItem, PlayerInfo, fold
from .monitor import FULL_PLAY_SECONDS
from .playback import PlayResult
from .reasoning import Query, SearchPlan, build_plan
from .search import UnifiedSearch
from .session import MusicSession, Pending

if TYPE_CHECKING:
    from .adapter import MusicAssistantAdapter
    from .monitor import MusicMonitor
    from .playback import PlaybackOrchestrator
    from .recommend import Recommender
    from .taste import MusicMemory

LOGGER = logging.getLogger(__name__)

_T: dict[str, dict[str, str]] = {
    "sr": {
        "playing": "Puštam {what}.",
        "playing_on": "Puštam {what} na {player}.",
        "favorites": "Puštam tvoje omiljene, prva je {what}.",
        "queued": "Dodato u red na {player}: {what}.",
        "theme_ai": (
            "Tačno to nisam našao, pa AI bira pesme po tvom zahtevu i uskoro počinje."
        ),
        "paused": "Pauzirano na {player}.",
        "resumed": "Nastavljam na {player}.",
        "stopped": "Zaustavljeno na {player}.",
        "stopped_all": "Ugašeno svuda gde je svirala muzika.",
        "nothing_playing": "Nigde ne svira.",
        "tv_volume": "Televizor je na {level} posto.",
        "tv_volume_music": "Pauzirao sam muziku. Televizor je na {level} posto.",
        "tv_off": "Televizor nije uključen.",
        "tv_muted": "Ugasio sam ton na televizoru.",
        "tv_muted_music": "Ugasio sam ton na televizoru, muzika se nastavlja.",
        "tv_sound": "Pauzirao sam muziku, ton je na televizoru.",
        "tv_sound_idle": "Muzika ne svira, ton je na televizoru.",
        "tv_failed": "Nisam uspeo da promenim jačinu televizora.",
        "now_playing": "Na {player} svira {what}.",
        "next": "Sledeća na {player}.",
        "previous": "Prethodna na {player}.",
        "volume": "Glasnoća {level} na {player}.",
        "flag": "{kind}: {state} na {player}.",
        "queue_cleared": "Red je obrisan na {player} (mogu da ga vratim).",
        "queue_restored": "Vratio sam prethodni red na {player}.",
        "no_queue": "Nemam sačuvan prethodni red.",
        "moved": "Prebačeno na {player}.",
        "liked": "Zapamćeno: sviđa ti se {what}.",
        "disliked": "Zapamćeno: ne sviđa ti se {what}. Preskačem.",
        "blocked": "Više neću predlagati: {what}.",
        "not_found": "Nisam našao '{q}'.",
        "not_found_src": "Nisam našao '{q}' na izvoru {src}.",
        "search_failed": "Pretraga ne radi trenutno ({err}).",
        "no_player": "Nijedan plejer nije dostupan.",
        "which_player": "Na kom plejeru? {opts}",
        "which_item": "Više rezultata, koji? {opts}",
        "need_context": "Na šta misliš? Nemam šta da povežem sa tim.",
        "nothing_current": "Ne znam šta trenutno svira.",
        "no_previous": "Nemam prethodnu pesmu u ovoj sesiji.",
        "suggest": "Predlog: {opts}",
        "unknown": "Nisam razumeo. Reci npr. 'pusti Dire Straits'.",
        "not_playing": "{msg}",
        "offer_albums": " Hoćeš neki album? {opts}",
        "why": " ({why})",
    },
    "en": {
        "playing": "Playing {what}.",
        "playing_on": "Playing {what} on {player}.",
        "favorites": "Playing your favourites, first {what}.",
        "queued": "Added to the queue on {player}: {what}.",
        "album_rest": "The model lines up the rest of the album, best sound first.",
        "theme_rest": "While this plays, the model lines up the rest of the queue.",
        "theme_ai": (
            "I found nothing by that name, so the model is picking songs for you."
        ),
        "paused": "Paused on {player}.",
        "resumed": "Resuming on {player}.",
        "stopped": "Stopped on {player}.",
        "stopped_all": "Music is off everywhere.",
        "nothing_playing": "Nothing is playing.",
        "now_playing": "{player} is playing {what}.",
        "next": "Next track on {player}.",
        "previous": "Previous track on {player}.",
        "tv_volume": "The television is at {level} percent.",
        "tv_volume_music": "Music paused. The television is at {level} percent.",
        "tv_off": "The television is not on.",
        "tv_muted": "The television is muted.",
        "tv_muted_music": "The television is muted, the music goes on.",
        "tv_sound": "Music paused, the sound is on the television.",
        "tv_sound_idle": "No music is playing, the sound is on the television.",
        "tv_failed": "I could not change the television volume.",
        "volume": "Volume {level} on {player}.",
        "flag": "{kind}: {state} on {player}.",
        "queue_cleared": "Queue cleared on {player} (I can restore it).",
        "queue_restored": "Restored the previous queue on {player}.",
        "no_queue": "I have no saved queue.",
        "moved": "Moved to {player}.",
        "liked": "Remembered: you like {what}.",
        "disliked": "Remembered: you don't like {what}. Skipping.",
        "blocked": "I won't suggest this again: {what}.",
        "not_found": "I couldn't find '{q}'.",
        "not_found_src": "I couldn't find '{q}' on {src}.",
        "search_failed": "Search isn't working right now ({err}).",
        "no_player": "No player is available.",
        "which_player": "On which player? {opts}",
        "which_item": "Several matches, which one? {opts}",
        "need_context": "What do you mean? I have nothing to connect that to.",
        "nothing_current": "I don't know what is playing.",
        "no_previous": "I have no earlier song in this session.",
        "suggest": "Suggestions: {opts}",
        "unknown": "I didn't get that. Try 'play Dire Straits'.",
        "not_playing": "{msg}",
        "offer_albums": " Want an album? {opts}",
        "why": " ({why})",
    },
}
_MUSIC_WORDS = (
    r"\b(pusti|zasviraj|pustaj|muzik\w*|pesm\w*|pesama|album\w*|plejer\w*|"
    r"play|music|song|songs|track|playlist|plejlist\w*|radio|cambr\w*|kembridz|strimer\w*|"
    r"deezer|youtube|jutjub\w*)\b"
)
_CONTROLS = {
    "pause",
    "resume",
    "stop",
    "next",
    "previous",
    "volume",
    "shuffle",
    "repeat",
    "like",
    "dislike",
    "block",
    "back",
    "queue_add",
}
_PROVIDER_NAME = {
    "deezer": "Deezer",
    "ytmusic": "YouTube Music",
    "library": "biblioteci",
}


@dataclass(slots=True)
class MusicReply:
    """The answer to one sentence."""

    text: str
    ok: bool = True
    action: str = "unknown"
    asked: bool = False
    data: dict[str, Any] = field(default_factory=dict)


_HOUSE_WORDS = (
    r"\b(svetl\w*|lamp\w*|osvetlj\w*|rasvet\w*|klim\w*|grejanj\w*|"
    r"ovlaziv\w*|precisc\w*|televizor\w*|tv|tvu|tiv\w*|ventilator\w*|"
    r"rolet\w*|zaves\w*)\b"
)


_TV_WORD = re.compile(r"\b(?:tv|tvu|televizor\w*)\b")
_TV_UP = re.compile(r"\b(?:pojacaj\w*|pojacati|glasnije|jace|podigni|dodaj)\b")
_TV_DOWN = re.compile(r"\b(?:smanji\w*|utisaj\w*|stisaj\w*|tise|spusti|snizi)\b")
_TV_LEVEL = re.compile(r"\bna\s+(\d{1,3})\b")
TV_STEP = 0.05  # one "pojačaj" is five points of the television's 0-100 scale


def tv_volume_request(folded: str) -> tuple[float | None, float | None] | None:
    """
    Return ``(delta, level)`` for a spoken television volume command, else None.

    "pojačaj televizor" is +5 points, "smanji tv" -5, "stavi televizor na 20"
    is level 0.20. Sentences that only mention the television while asking for
    music ("pusti ... na tv") are not this.
    """
    if not _TV_WORD.search(folded) or re.search(r"\bpust\w*", folded):
        return None
    m = _TV_LEVEL.search(folded)
    if m:
        return None, min(int(m.group(1)), 100) / 100
    if _TV_UP.search(folded):
        return TV_STEP, None
    if _TV_DOWN.search(folded):
        return -TV_STEP, None
    return None


_TV_PLAY = re.compile(r"\b(?:pusti|pustite|pustaj|vrati|prebaci|daj)\b")
_TV_NOT_MUSIC = re.compile(
    r"\b(?:muzik\w*|pesm\w*|pesama|album\w*|radio|plejlist\w*|playlist|strimer\w*|"
    r"kembridz|netflix|youtube|jutjub\w*|sledec\w*|prethodn\w*)\b"
)


_TV_SOUND_NOUN = re.compile(r"\b(?:ton|tona|tonu|zvuk\w*)\b")
_TV_OFF_VERB = re.compile(r"\b(?:ugasi\w*|iskljuci\w*|skini|ukini|prekini)\b")
_TV_ON_VERB = re.compile(r"\b(?:ukljuci\w*|upali)\b")
_TV_MUTE_WORD = re.compile(r"\b(?:mute|mjut\w*|mutiraj)\b")
_TV_QUESTION = re.compile(r"\b(?:da li|dal|jel|je li|zasto|kako|sta)\b")


def tv_mute_request(folded: str) -> bool:
    """Return whether a sentence asks for a silent television (not switched off)."""
    if not _TV_WORD.search(folded) or _TV_QUESTION.search(folded):
        return False
    return bool(
        _TV_MUTE_WORD.search(folded)
        or (_TV_OFF_VERB.search(folded) and _TV_SOUND_NOUN.search(folded))
    )


def tv_sound_request(folded: str) -> bool:
    """
    Return whether a sentence hands the sound to the television.

    "pusti televizor", "pusti ton na tv", "prebaci na televizor": the music is
    paused and the television has the sound. Sentences that name music, the
    streamer or a TV app are not this.
    """
    return bool(
        _TV_WORD.search(folded)
        and (
            _TV_PLAY.search(folded)
            or (_TV_ON_VERB.search(folded) and _TV_SOUND_NOUN.search(folded))
        )
        and not _TV_NOT_MUSIC.search(folded)
        and not re.search(r"\b(?:da li|dal|jel|je li|zasto|kako|sta)\b", folded)
    )


FAVORITES = 25  # songs in one go for "pusti ono što volim"
THEME_TRACKS = (
    1  # one song from our search; the model has its whole length to line up the rest
)
_THEME_SKIP = frozenset({"muziku", "muzika", "muzike", "pesme", "pesmu", "nesto"})


def _theme_words(intent: MusicIntent) -> list[str]:
    """Return the significant words of a free-text wish (none for a plain name)."""
    return [
        w
        for w in fold(intent.query or intent.artist or "").split()
        if len(w) > 3 and w not in _THEME_SKIP  # noqa: PLR2004
    ]


def _is_wish(intent: MusicIntent) -> bool:
    """Return whether only free words were said (no name, mood, genre, ...)."""
    return not (
        intent.track
        or intent.album
        or intent.media_type
        or intent.mood
        or intent.genre
        or intent.occasion
        or intent.era
        or intent.origin
        or intent.energy
        or intent.vocals
        or intent.similar_to
        or intent.surprise
        or intent.enqueue
    ) and bool(_theme_words(intent))


def is_theme(intent: MusicIntent, item: MusicItem) -> bool:
    """
    Return whether a request is a free-text theme, not a name we found.

    "pusti audiofilsku muziku" names no artist, song or genre: the words are
    only a wish. The search finds something that merely sounds alike, so the
    model should line up the music. "pusti Dire Straits" finds the artist, whose
    name holds the words, and is left alone.
    """
    if not _is_wish(intent):
        return False
    words = _theme_words(intent)
    if not words:
        return False
    if item.media_type in {"playlist", "radio"}:
        return True  # a ready-made list that merely carries the words
    hay = fold(item.label())
    return not all(w[:6] in hay for w in words)


class MusicAgent:
    """Understands music requests and carries them out."""

    stage: str = ""
    last_failure: dict[str, Any] | None = None
    tv_muter: Any = None  # the TvMuter, set by the runtime (television volume)
    album_filler: Any = (
        None  # (player, album, first_uri) -> None: model picks the copies
    )
    queue_filler: Any = None  # (player, theme) -> None: the model lines up the rest

    def __init__(
        self,
        adapter: MusicAssistantAdapter,
        playback: PlaybackOrchestrator,
        memory: MusicMemory,
        recommender: Recommender,
        session: MusicSession,
        monitor: MusicMonitor,
    ) -> None:
        """Wire the pieces; each can be replaced (tests use mocks)."""
        self._a = adapter
        self._pb = playback
        self._mem = memory
        self._rec = recommender
        self.session = session
        self._mon = monitor
        self._search = UnifiedSearch(adapter, memory)
        self.suggest: Any = (
            None  # async (intent, session) -> list[str]: AI search words
        )

    async def _ai_extend(self, plan: Any, intent: MusicIntent) -> None:
        """Add the model's own search phrases to a mood/genre/occasion search."""
        if self.suggest is None or plan.prefer_types != ["playlist"]:
            return
        try:
            words = await self.suggest(intent, self.session)
        except Exception:  # noqa: BLE001  the model must never break music
            return
        for w in words[:2]:
            plan.queries.append(Query(text=w, types=["playlist", "radio"]))
        if words:
            plan.notes.append("AI predlog pretrage: " + ", ".join(words[:2]))

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _t(lang: str, key: str, **kw: Any) -> str:
        return _T.get(lang, _T["sr"])[key].format(**kw)

    def _opts(self, items: list[MusicItem]) -> str:
        return "; ".join(f"{n}. {i.label()}" for n, i in enumerate(items, 1))

    def _reply(
        self,
        intent: MusicIntent,
        text: str,
        *,
        ok: bool = True,
        asked: bool = False,
        **data: Any,
    ) -> MusicReply:
        self._mon.note(
            intent.action,
            intent.text,
            ok=ok,
            asked=asked,
            detail=text if not ok else "",
        )
        return MusicReply(text, ok, intent.action, asked, data)

    def _current_item(self, player: PlayerInfo | None = None) -> MusicItem | None:
        if self.session.current:
            return self.session.current
        if player is not None and player.media_title:
            return MusicItem(
                uri=f"heard://{player.entity_id}",
                name=player.media_title,
                media_type="track",
                artists=[player.media_artist] if player.media_artist else [],
            )
        for p in self._pb.players():
            if p.playing and p.media_title:
                return self._current_item(p)
        return None

    def _player_names(self) -> list[str]:
        out: list[str] = []
        for p in self._pb.players():
            out += [p.name] + ([p.area] if p.area else [])
        return out

    def _target(self, intent: MusicIntent) -> PlayResult:
        return self._pb.choose(
            intent.player,
            self.session.player,
            for_play=intent.action in {"play", "recommend", "queue_add"},
        )

    def _ask_player(self, intent: MusicIntent, res: PlayResult) -> MusicReply:
        cands = res.candidates
        if not cands:
            return self._reply(
                intent, res.message or self._t(intent.language, "no_player"), ok=False
            )
        self.session.pending = Pending(
            "choose_player", player_options=[p.entity_id for p in cands], intent=intent
        )
        opts = ", ".join(f"{n}. {p.name}" for n, p in enumerate(cands, 1))
        return self._reply(
            intent, self._t(intent.language, "which_player", opts=opts), asked=True
        )

    # -- entry point -------------------------------------------------------

    def wants(self, text: str) -> bool:
        """
        Return whether a spoken sentence is clearly for the music assistant.

        Music words ("pusti", "muziku", "play", "plejer"...) always qualify.
        Bare controls ("pojačaj", "sledeća", "stop", "ne sviđa mi se") qualify
        only while some player is playing or a music question is open, so
        "ugasi" or "pojačaj" about the house is never taken for music.
        """
        folded = fold(text)
        pending = self.session.pending is not None and not self.session.expired
        if pending:
            return True
        if (
            tv_mute_request(folded)
            or tv_volume_request(folded) is not None
            or tv_sound_request(folded)
        ):
            return True  # a hard rule: never left to a model that may only claim it
        intent = parse(text, self._player_names())
        if intent.action == "unknown":
            return False
        if intent.action == "now_playing":
            return True
        if re.search(_MUSIC_WORDS, folded):
            return True
        if re.search(_HOUSE_WORDS, folded):
            return False  # "pojačaj lampe" is about the lights, not the volume
        playing = any(p.playing for p in self._pb.players())
        if intent.action == "play" and intent.surprise:
            # "iznenadi me" alone: music only while music is on or was just used
            return playing or (
                self.session.current is not None and not self.session.expired
            )
        return playing and intent.action in _CONTROLS

    async def handle(self, text: str) -> MusicReply:
        """Handle one sentence."""
        if self.session.expired:
            self.session.reset()
        self.session.touch()
        names = self._player_names()
        pending = self.session.pending
        if pending is not None:
            answered = await self._answer_pending(pending, text, names)
            if answered is not None:
                return answered
        intent = parse(text, names)
        self.session.last_intent = intent
        if tv_mute_request(fold(text)):
            return await self._tv_mute(intent)
        tv_req = tv_volume_request(fold(text))
        if tv_req is not None:
            return await self._tv_volume(intent, *tv_req)
        if tv_sound_request(fold(text)):
            return await self._tv_sound(intent)
        self.stage = "obrada"
        started = time.monotonic()
        try:
            return await self._dispatch(intent)
        except TimeoutError:
            took = time.monotonic() - started
            self.last_failure = {
                "stage": self.stage,
                "action": intent.action,
                "seconds": round(took, 1),
            }
            LOGGER.warning("music request timed out: %s", self.last_failure)
            return self._reply(
                intent,
                f"Muzika: korak '{self.stage}' nije odgovorio ni posle {took:.0f} s "
                f"(zahtev: {intent.action}).",
                ok=False,
            )
        except MusicAssistantError as err:
            return self._reply(
                intent,
                self._t(intent.language, "search_failed", err=str(err)),
                ok=False,
            )

    async def _answer_pending(
        self, pending: Pending, text: str, names: list[str]
    ) -> MusicReply | None:
        intent = pending.intent or MusicIntent(text=text)
        if pending.kind == "choose_item":
            item = self.session.pick_offered(text)
            if item is None:
                return None
            self.session.pending = None
            return await self._play_item(intent, item)
        if pending.kind == "choose_player":
            players = [
                p for p in self._pb.players() if p.entity_id in pending.player_options
            ]
            chosen = None
            for tok in fold(text).split():
                if tok.isdigit() and 0 < int(tok) <= len(players):
                    chosen = players[int(tok) - 1]
            if chosen is None:
                from .adapter import match_player  # noqa: PLC0415

                chosen, _ = match_player(text, players)
            if chosen is None:
                return None
            self.session.pending = None
            self.session.player = chosen.entity_id
            intent.player = chosen.name
            return await self._dispatch(intent)
        return None

    async def _tv_sound(self, intent: MusicIntent) -> MusicReply:
        """
        Pause the music and give the television its sound.

        The sound is given back explicitly (unmuted, at the volume it had, and
        read back): waiting for the muter to do it by itself left a set that
        was muted before the music silent. The level is only reported once the
        television confirmed it.
        """
        muter = self.tv_muter
        lang = intent.language
        if muter is None or not muter.has_tv():
            return self._reply(intent, self._t(lang, "tv_off"), ok=False)
        playing = [p for p in self._pb.players() if p.playing]
        failed = ""
        for player in playing:
            res = await self._pb.simple("pause", player)
            if res.ok:
                muter.paused.add(player.entity_id)
            else:
                failed = res.message
        if failed:
            return self._reply(intent, failed, ok=False)
        now = await muter.async_tv_sound()
        if now is None:
            return self._reply(intent, self._t(lang, "tv_failed"), ok=False)
        key = "tv_volume_music" if playing else "tv_volume"
        return self._reply(intent, self._t(lang, key, level=round(now * 100)))

    async def _tv_mute(self, intent: MusicIntent) -> MusicReply:
        """Mute the television and go on with the music paused for it."""
        muter = self.tv_muter
        lang = intent.language
        if muter is None or not muter.has_tv():
            return self._reply(intent, self._t(lang, "tv_off"), ok=False)
        if not await muter.async_tv_mute():
            return self._reply(intent, self._t(lang, "tv_failed"), ok=False)
        resumed = await muter.async_resume_after_tv()
        key = "tv_muted_music" if resumed else "tv_muted"
        return self._reply(intent, self._t(lang, key))

    async def _tv_volume(
        self, intent: MusicIntent, delta: float | None, level: float | None
    ) -> MusicReply:
        """
        Change the television volume; pause the music so it can be heard.

        The television is muted while music plays, so a louder television with
        music still on would not be heard. The change is read back and only a
        confirmed volume is reported.
        """
        muter = self.tv_muter
        lang = intent.language
        if muter is None or not muter.has_tv():
            return self._reply(intent, self._t(lang, "tv_off"), ok=False)
        playing = [p for p in self._pb.players() if p.playing]
        for player in playing:
            if (await self._pb.simple("pause", player)).ok:
                muter.paused.add(player.entity_id)
        now = await muter.async_tv_volume(delta=delta, level=level)
        if now is None:
            return self._reply(intent, self._t(lang, "tv_failed"), ok=False)
        key = "tv_volume_music" if playing else "tv_volume"
        return self._reply(intent, self._t(lang, key, level=round(now * 100)))

    async def _dispatch(self, intent: MusicIntent) -> MusicReply:
        act = intent.action
        if act in {"pause", "resume", "stop", "next", "previous"} and not (
            act == "resume" and (intent.query or intent.similar_to)
        ):
            return await self._simple(intent)
        if act == "play":
            return await self._play(intent)
        if act == "recommend":
            return await self._recommend(intent)
        handlers = {
            "now_playing": self._now_playing,
            "volume": self._volume,
            "shuffle": self._flag,
            "repeat": self._flag,
            "queue_add": self._queue_add,
            "clear_queue": self._clear_queue,
            "restore_queue": self._restore_queue,
            "transfer": self._transfer,
            "like": self._feedback,
            "dislike": self._feedback,
            "block": self._feedback,
            "back": self._back,
        }
        if act in handlers:
            return await handlers[act](intent)
        return self._reply(intent, self._t(intent.language, "unknown"), ok=False)

    # -- simple controls ---------------------------------------------------

    async def _simple(self, intent: MusicIntent) -> MusicReply:
        lang = intent.language
        if intent.action == "stop" and intent.all_players:
            res = await self._pb.stop_all()
            text = (
                self._t(lang, "stopped_all")
                if res.ok and res.players
                else (self._t(lang, "nothing_playing") if res.ok else res.message)
            )
            return self._reply(intent, text, ok=res.ok)
        tgt = self._target(intent)
        if not tgt.ok or tgt.player is None:
            return (
                self._ask_player(intent, tgt)
                if tgt.outcome == "ambiguous"
                else self._reply(intent, tgt.message, ok=False)
            )
        player = tgt.player
        heard = self.session.seconds_into_track()
        # Skipping a song that was already heard is not a dislike.
        if (
            intent.action == "next"
            and self.session.current
            and (heard is None or heard < FULL_PLAY_SECONDS)
        ):
            self._mem.record_skip(self.session.current, heard)
        res = await self._pb.simple(intent.action, player)
        if not res.ok:
            return self._reply(intent, res.message, ok=False)
        self.session.player = player.entity_id
        key = {
            "pause": "paused",
            "resume": "resumed",
            "stop": "stopped",
            "next": "next",
            "previous": "previous",
        }[intent.action]
        text = (
            res.message
            if res.outcome == "already"
            else self._t(lang, key, player=player.name)
        )
        return self._reply(intent, text, player=player.entity_id)

    async def _volume(self, intent: MusicIntent) -> MusicReply:
        tgt = self._target(intent)
        if not tgt.ok or tgt.player is None:
            return (
                self._ask_player(intent, tgt)
                if tgt.outcome == "ambiguous"
                else self._reply(intent, tgt.message, ok=False)
            )
        res = await self._pb.volume(
            tgt.player, level=intent.volume, delta=intent.volume_delta
        )
        if not res.ok:
            return self._reply(intent, res.message, ok=False)
        level = res.message.split()[-1].rstrip(".") if res.outcome == "done" else ""
        text = (
            res.message
            if res.outcome == "sent"
            else self._t(intent.language, "volume", level=level, player=tgt.player.name)
        )
        return self._reply(intent, text)

    async def _flag(self, intent: MusicIntent) -> MusicReply:
        tgt = self._target(intent)
        if not tgt.ok or tgt.player is None:
            return (
                self._ask_player(intent, tgt)
                if tgt.outcome == "ambiguous"
                else self._reply(intent, tgt.message, ok=False)
            )
        on = bool(intent.flag)
        res = await self._pb.flag(intent.action, on, tgt.player)
        if not res.ok:
            return self._reply(intent, res.message, ok=False)
        state = (
            ("on" if on else "off")
            if intent.language == "en"
            else ("uključeno" if on else "isključeno")
        )
        return self._reply(
            intent,
            self._t(
                intent.language,
                "flag",
                kind=intent.action,
                state=state,
                player=tgt.player.name,
            ),
        )

    # -- queue -------------------------------------------------------------

    async def _queue_add(self, intent: MusicIntent) -> MusicReply:
        item = await self._item_for(intent)
        if isinstance(item, MusicReply):
            return item
        return await self._play_item(intent, item, enqueue="add")

    async def _clear_queue(self, intent: MusicIntent) -> MusicReply:
        tgt = self._target(intent)
        if not tgt.ok or tgt.player is None:
            return (
                self._ask_player(intent, tgt)
                if tgt.outcome == "ambiguous"
                else self._reply(intent, tgt.message, ok=False)
            )
        queue = await self._pb.queue_of(tgt.player, 100)
        if queue:
            self.session.queue_snapshot = {
                "player": tgt.player.entity_id,
                "queue": queue,
            }
        res = await self._pb.clear_queue(tgt.player)
        if not res.ok:
            return self._reply(intent, res.message, ok=False)
        return self._reply(
            intent, self._t(intent.language, "queue_cleared", player=tgt.player.name)
        )

    async def _restore_queue(self, intent: MusicIntent) -> MusicReply:
        snap = self.session.queue_snapshot
        uris = _queue_uris(snap["queue"]) if snap else []
        if not uris:
            return self._reply(intent, self._t(intent.language, "no_queue"), ok=False)
        player = next(
            (p for p in self._pb.players() if snap and p.entity_id == snap["player"]),
            None,
        )
        if player is None:
            return self._reply(intent, self._t(intent.language, "no_player"), ok=False)
        for n, (uri, mtype) in enumerate(uris):
            item = MusicItem(uri=uri, name=uri, media_type=mtype)
            res = await self._pb.play(
                item, player, enqueue="replace" if n == 0 else "add"
            )
            if not res.ok and n == 0:
                return self._reply(intent, res.message, ok=False)
        self.session.queue_snapshot = None
        return self._reply(
            intent, self._t(intent.language, "queue_restored", player=player.name)
        )

    async def _transfer(self, intent: MusicIntent) -> MusicReply:
        if not intent.player:
            return self._ask_player(
                intent,
                PlayResult(
                    False,
                    "ambiguous",
                    candidates=[p for p in self._pb.players() if self._a.can_play(p)],
                ),
            )
        tgt = self._pb.choose(intent.player)
        if not tgt.ok or tgt.player is None:
            return (
                self._ask_player(intent, tgt)
                if tgt.candidates
                else self._reply(intent, tgt.message, ok=False)
            )
        playing = [
            p
            for p in self._pb.players()
            if p.playing and p.entity_id != tgt.player.entity_id
        ]
        src = next(
            (p for p in playing if p.entity_id == self.session.player), None
        ) or (playing[0] if playing else None)
        if src is None:
            return self._reply(
                intent, self._t(intent.language, "nothing_playing"), ok=False
            )
        res = await self._pb.transfer(src, tgt.player)
        if not res.ok:
            return self._reply(intent, res.message, ok=False)
        self.session.player = tgt.player.entity_id
        return self._reply(
            intent, self._t(intent.language, "moved", player=tgt.player.name)
        )

    async def _now_playing(self, intent: MusicIntent) -> MusicReply:
        """Say what plays now, straight from the players' states (no search)."""
        lang = intent.language
        parts = []
        for p in self._pb.players():
            if not p.playing:
                continue
            what = " - ".join(x for x in (p.media_title, p.media_artist) if x)
            parts.append(self._t(lang, "now_playing", player=p.name, what=what or "?"))
        if not parts:
            return self._reply(intent, self._t(lang, "nothing_playing"))
        return self._reply(intent, " ".join(parts))

    # -- feedback ----------------------------------------------------------

    async def _feedback(self, intent: MusicIntent) -> MusicReply:
        lang = intent.language
        item = self._current_item()
        if item is None:
            return self._reply(intent, self._t(lang, "nothing_current"), ok=False)
        if intent.action == "like":
            target = item
            if intent.media_type == "album" and item.album:
                target = MusicItem(
                    uri=item.uri,
                    name=item.album,
                    media_type="album",
                    artists=item.artists,
                )
            self._mem.like(target)
            return self._reply(intent, self._t(lang, "liked", what=target.label()))
        if intent.action == "dislike":
            self._mem.dislike(item)
            tgt = self._pb.choose(None, self.session.player)
            if tgt.ok and tgt.player is not None and tgt.player.playing:
                await self._pb.simple("next", tgt.player)
            return self._reply(intent, self._t(lang, "disliked", what=item.label()))
        what = self._mem.block(item=item)
        return self._reply(intent, self._t(lang, "blocked", what=what or item.label()))

    async def _back(self, intent: MusicIntent) -> MusicReply:
        item = self.session.previous()
        if item is None:
            return self._reply(
                intent, self._t(intent.language, "no_previous"), ok=False
            )
        return await self._play_item(intent, item)

    # -- recommending ------------------------------------------------------

    async def _recommend(self, intent: MusicIntent) -> MusicReply:
        picks = await self._rec.candidates(self.session, count=3, mood=intent.mood)
        if not picks:
            return self._reply(
                intent,
                self._t(intent.language, "not_found", q=intent.mood or ""),
                ok=False,
            )
        self.session.pending = Pending(
            "choose_item", options=[p.item for p in picks], intent=intent
        )
        opts = "; ".join(
            f"{n}. {p.item.label()} ({p.why})" for n, p in enumerate(picks, 1)
        )
        return self._reply(
            intent,
            self._t(intent.language, "suggest", opts=opts),
            asked=True,
            options=[p.item.as_dict() for p in picks],
        )

    # -- playing -----------------------------------------------------------

    async def _item_for(self, intent: MusicIntent) -> MusicItem | MusicReply:
        """Return the item the intent names, or a reply that asks/explains."""
        self.stage = "pretraga"
        if intent.refers_previous and not (
            intent.query or intent.artist or intent.album
        ):
            cur = self._current_item()
            if cur is None:
                return self._reply(
                    intent, self._t(intent.language, "need_context"), asked=True
                )
            if intent.media_type == "album" and cur.album:
                return MusicItem(
                    uri=cur.uri, name=cur.album, media_type="album", artists=cur.artists
                )
            return cur
        plan = build_plan(intent, self.session)
        await self._ai_extend(plan, intent)
        if plan.needs_context:
            return self._reply(
                intent, self._t(intent.language, "need_context"), asked=True
            )
        res = await self._search.run(plan)
        if not res.items:
            return self._not_found(intent, plan.provider, res.errors)
        if res.ambiguous:
            self.session.pending = Pending(
                "choose_item", options=res.options, intent=intent
            )
            return self._reply(
                intent,
                self._t(intent.language, "which_item", opts=self._opts(res.options)),
                asked=True,
            )
        return res.items[0]

    def _not_found(
        self, intent: MusicIntent, provider: str | None, errors: list[str]
    ) -> MusicReply:
        q = intent.query or intent.similar_to or intent.mood or intent.genre or ""
        if provider:
            src = _PROVIDER_NAME.get(provider, provider)
            return self._reply(
                intent,
                self._t(intent.language, "not_found_src", q=q, src=src),
                ok=False,
            )
        return self._reply(intent, self._t(intent.language, "not_found", q=q), ok=False)

    async def _play(self, intent: MusicIntent) -> MusicReply:  # noqa: PLR0912
        lang = intent.language
        tgt = self._target(intent)
        if not tgt.ok or tgt.player is None:
            return (
                self._ask_player(intent, tgt)
                if tgt.outcome == "ambiguous" or tgt.candidates
                else self._reply(intent, tgt.message, ok=False)
            )
        if intent.resume_last:
            item = (
                self.session.current
                or self.session.previous()
                or self._last_from_memory()
            )
            if item is None:
                return self._reply(intent, self._t(lang, "nothing_current"), ok=False)
            return await self._play_item(intent, item, tgt.player)
        if intent.enqueue and intent.refers_previous and not intent.query:
            cur = self._current_item()
            if cur is None:
                return self._reply(intent, self._t(lang, "need_context"), asked=True)
            return await self._play_item(
                intent, cur, tgt.player, enqueue=intent.enqueue
            )
        if intent.own_favorites and not (intent.source or intent.enqueue):
            favorites = await self._play_favorites(intent, tgt.player)
            if favorites is not None:
                return favorites
        plan = build_plan(intent, self.session)
        await self._ai_extend(plan, intent)
        if plan.needs_context:
            return self._reply(intent, self._t(lang, "need_context"), asked=True)
        if not plan.queries:
            picks = await self._rec.candidates(self.session, count=1, mood=intent.mood)
            if not picks:
                return self._reply(intent, self._t(lang, "not_found", q=""), ok=False)
            return await self._play_item(
                intent, picks[0].item, tgt.player, why=picks[0].why
            )
        res = await self._search.run(plan)
        if not res.items:
            if self.queue_filler is not None and _is_wish(intent):
                theme = intent.query or intent.artist or intent.text
                self.queue_filler(tgt.player, theme, start=True)
                return self._reply(intent, self._t(lang, "theme_ai"))
            return self._not_found(intent, plan.provider, res.errors)
        if res.ambiguous:
            self.session.pending = Pending(
                "choose_item", options=res.options, intent=intent
            )
            return self._reply(
                intent,
                self._t(lang, "which_item", opts=self._opts(res.options)),
                asked=True,
            )
        item = res.items[0]
        if plan.radio_of:
            item = next((i for i in res.items if i.media_type == "artist"), item)
        if (
            self.album_filler is not None
            and item.media_type == "album"
            and not intent.enqueue
        ):
            first = await self._album_first(item)
            if first is not None:
                return await self._play_album(intent, tgt.player, item, first)
        if self.queue_filler is not None and is_theme(intent, item):
            tracks = [i for i in res.items if i.media_type == "track"]
            if not tracks:  # a wish is searched as an artist: look for songs too
                tracks = await self._theme_tracks(intent)
            if tracks:
                return await self._play_theme(intent, tgt.player, tracks[:THEME_TRACKS])
        offered = [
            i for i in res.items if i.media_type == "album" and i.uri != item.uri
        ][:3]
        self.session.offered = offered
        why = ""
        if item.reasons and (intent.mood or intent.surprise or intent.energy):
            why = ", ".join(item.reasons)
        if plan.notes and intent.energy:
            why = (why + "; " if why else "") + plan.notes[0]
        reply = await self._play_item(
            intent,
            item,
            tgt.player,
            radio=bool(plan.radio_of),
            why=why,
            offer=intent.artist is not None
            and item.media_type == "artist"
            and not intent.refers_previous,
        )
        if (
            reply.ok
            and self.queue_filler is not None
            and item.media_type == "track"
            and not (intent.query or intent.artist or intent.album)
        ):
            # "pusti neku muziku": this song starts now, the model lines up the
            # rest of the queue while it plays.
            fill, player = self.queue_filler, tgt.player
            self._pb.when_playing(lambda: fill(player, ""))
        return reply

    async def _album_first(self, album: MusicItem) -> MusicItem | None:
        """Return the album's first song from the best source (our own rule)."""
        found = await self._search.run(
            SearchPlan(
                queries=[
                    Query(
                        text=album.name,
                        types=["track"],
                        artist=album.artist or None,
                        album=album.name,
                    )
                ],
                prefer_types=["track"],
                want_album=album.name,
                want_artist=album.artist or None,
            )
        )
        want = fold(album.name)
        tracks = [
            i
            for i in found.items
            if i.media_type == "track" and (not i.album or want in fold(i.album))
        ]
        return tracks[0] if tracks else None

    async def _play_album(
        self,
        intent: MusicIntent,
        player: PlayerInfo,
        album: MusicItem,
        first: MusicItem,
    ) -> MusicReply:
        """Play the first song; the model lines up the rest, best sound first."""
        reply = await self._play_item(intent, first, player)
        if not reply.ok:
            return reply
        fill = self.album_filler
        self._pb.when_playing(lambda: fill(player, album, first.uri))
        return reply

    async def _theme_tracks(self, intent: MusicIntent) -> list[MusicItem]:
        """Search songs for the words of a free-text wish."""
        text = intent.query or intent.artist or ""
        if not text:
            return []
        plan = SearchPlan(
            queries=[Query(text=text, types=["track"])], prefer_types=["track"]
        )
        found = await self._search.run(plan)
        return [i for i in found.items if i.media_type == "track"]

    async def _play_theme(
        self, intent: MusicIntent, player: PlayerInfo, tracks: list[MusicItem]
    ) -> MusicReply:
        """Play the first song our search found; the model lines up the rest."""
        reply = await self._play_item(intent, tracks[0], player)
        if not reply.ok:
            return reply
        for item in tracks[1:]:
            res = await self._pb.play(item, player, enqueue="add")
            if not res.ok:
                break
            self.session.recommended.append(item.uri)
        theme = intent.query or intent.artist or intent.text
        fill = self.queue_filler
        self._pb.when_playing(lambda: fill(player, theme))
        return reply

    async def _play_favorites(
        self, intent: MusicIntent, player: PlayerInfo
    ) -> MusicReply | None:
        """Play songs marked as favourites, mixed; None when there are none."""
        found = await self._search.run(
            SearchPlan(
                queries=[
                    Query(
                        types=["track"], library_only=True, favorite=True, random=True
                    )
                ]
            )
        )
        tracks = [i for i in found.items if i.media_type == "track"]
        if not tracks:
            return None
        random.shuffle(tracks)  # the search ranks them: always the same first song
        first, rest = tracks[0], tracks[1:FAVORITES]
        reply = await self._play_item(intent, first, player, more=rest)
        if not reply.ok:
            return reply
        reply.text = self._t(intent.language, "favorites", what=first.label())
        return reply

    def _last_from_memory(self) -> MusicItem | None:
        for m in self._mem._m.recall_quiet("", tags=["music", "play"], limit=1):  # noqa: SLF001
            uri = m.data.get("uri", "")
            if uri and not uri.startswith("heard://"):
                return MusicItem(
                    uri=uri,
                    name=m.data.get("name", uri),
                    media_type=m.data.get("type", "track"),
                    artists=[m.data["artist"]] if m.data.get("artist") else [],
                )
        return None

    async def _play_item(
        self,
        intent: MusicIntent,
        item: MusicItem,
        player: PlayerInfo | None = None,
        *,
        enqueue: str | None = None,
        radio: bool = False,
        why: str = "",
        offer: bool = False,
        more: list[MusicItem] | None = None,
    ) -> MusicReply:
        lang = intent.language
        if player is None:
            tgt = self._target(intent)
            if not tgt.ok or tgt.player is None:
                return (
                    self._ask_player(intent, tgt)
                    if tgt.candidates
                    else self._reply(intent, tgt.message, ok=False)
                )
            player = tgt.player
        if intent.energy is None and intent.mood is None:
            pass
        self.stage = "puštanje"
        how = enqueue or intent.enqueue
        res = await (
            self._pb.play(item, player, enqueue=how, radio=radio)
            if how
            else self._pb.play_quick(item, player, radio=radio, more=more)
        )
        if not res.ok:
            return self._reply(
                intent,
                res.message or self._t(lang, "not_playing", msg=res.outcome),
                ok=False,
            )
        if res.outcome == "queued":
            return self._reply(
                intent, self._t(lang, "queued", player=player.name, what=item.label())
            )
        self.session.played(item, player.entity_id)
        eid = player.entity_id
        self._pb.when_playing(lambda: self._mem.record_play(item, eid))
        usual = eid == self._pb.default_player and not intent.player
        key = "playing" if usual else "playing_on"
        text = self._t(lang, key, what=item.label(), player=player.name)
        if why:
            text += self._t(lang, "why", why=why)
        if offer and self.session.offered:
            text += self._t(lang, "offer_albums", opts=self._opts(self.session.offered))
        return self._reply(intent, text, item=item.as_dict(), player=player.entity_id)


def _queue_uris(queue: dict[str, Any]) -> list[tuple[str, str]]:
    """Pull (uri, media_type) pairs out of a ``get_queue`` answer."""
    out: list[tuple[str, str]] = []
    for raw in next(
        (v for k in ("queue_items", "items") if isinstance(v := queue.get(k), list)),
        [],
    ):
        media = (
            raw.get("media_item") if isinstance(raw.get("media_item"), dict) else raw
        )
        uri = media.get("uri") or raw.get("uri")
        if uri:
            out.append((str(uri), str(media.get("media_type") or "track")))
    return out
