"""
Music reasoning: from an intent (plus the session) to a search plan.

"Kao Pink Floyd ali življe", "nešto što nisam dugo slušao", "kao prethodna ali
bez vokala" are turned into concrete, checkable searches. Where Music
Assistant has no direct way to answer (it has no "livelier" filter), the plan
uses plain search words (``acoustic``, ``live``) and says so in ``notes``: it
is a stated heuristic, never presented as a fact about the music.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .models import MusicIntent, fold

if TYPE_CHECKING:
    from .session import MusicSession

_MOOD_TERMS = {
    "relaxed": ["relax", "chill"],
    "calm": ["calm", "acoustic"],
    "romantic": ["romantic", "love songs"],
    "driving": ["road trip", "driving"],
    "sad": ["sad songs"],
    "happy": ["happy", "feel good"],
    "sleep": ["sleep", "lullaby"],
    "party": ["party"],
    "focus": ["focus", "instrumental"],
}
_GENRE_TERMS = {
    "rock": "rock",
    "pop": "pop",
    "jazz": "jazz",
    "blues": "blues",
    "classical": "classical",
    "folk": "folk",
    "hip hop": "hip hop",
    "electronic": "electronic",
    "metal": "metal",
    "reggae": "reggae",
    "soul": "soul",
    "funk": "funk",
    "disco": "disco",
    "country": "country",
}
_CALMER = ["acoustic", "unplugged", "ballads"]
_LIVELIER = ["live", "best of", "up tempo"]
_ALL_TYPES = ["artist", "album", "track", "playlist", "radio"]
# What to search for each occasion (stated heuristics, never facts about the music).
_OCCASION_TERMS = {
    "slava": ["slavske pesme", "narodna muzika", "starogradske pesme"],
    "svadba": ["svadbene pesme", "narodna kola"],
    "rodjendan": ["rodjendanske pesme", "birthday party"],
    "vecera": ["dinner jazz", "restoran muzika"],
    "rucak": ["lunch music", "restoran muzika"],
    "jutro": ["morning coffee", "jutarnja muzika"],
    "zurka": ["ex yu zurka", "party hits"],
    "spavanje": ["sleep", "lullaby"],
    "trening": ["workout", "running"],
    "ucenje": ["focus", "instrumental"],
    "put": ["road trip", "driving"],
    "deca": ["decije pesme", "pesme za decu"],
    "bozic": ["bozicne pesme", "christmas songs"],
    "nova godina": ["novogodisnje pesme", "new year party"],
}

BLEND_SONGS = 8  # at most this many streaming songs join a Plex discovery mix


@dataclass(slots=True)
class Query:
    """One Music Assistant search or library read."""

    text: str = ""
    types: list[str] = field(default_factory=lambda: list(_ALL_TYPES))
    artist: str | None = None
    album: str | None = None
    library_only: bool = False
    favorite: bool = False
    random: bool = False


@dataclass(slots=True)
class SearchPlan:
    """Everything the search step needs, and why."""

    queries: list[Query] = field(default_factory=list)
    want_artist: str | None = None
    want_track: str | None = None
    want_album: str | None = None
    radio_of: str | None = None  # play "similar to" this artist (radio mode)
    provider: str | None = None  # explicit source: no fallback to another
    unplayed_days: int | None = None
    blend: int = 0  # YouTube Music and Deezer songs mixed into a library discovery mix
    avoid_artist: str | None = None
    prefer_types: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    boost_words: list[str] = field(default_factory=list)
    exclude_uris: list[str] = field(default_factory=list)
    needs_context: bool = False  # refers to something the session does not know


def build_plan(intent: MusicIntent, session: MusicSession | None) -> SearchPlan:  # noqa: C901, PLR0912, PLR0915
    """Turn an intent into a plan; the session fills "this artist" and the like."""
    p = SearchPlan()
    artist = intent.artist
    track, album = intent.track, intent.album
    ctx_artist = session.artist if session else None
    if intent.refers_previous and not artist and not intent.similar_to:
        artist = ctx_artist
        if not artist and not (intent.mood or intent.genre or intent.favorite_mix):
            p.needs_context = True
    p.want_artist, p.want_track, p.want_album = artist, track, album
    p.provider = {"deezer": "deezer", "youtube": "ytmusic"}.get(intent.source or "")
    lib = intent.source == "library"

    if intent.favorite_mix:
        p.queries += [
            Query(
                types=["playlist", "album", "track"], library_only=True, favorite=True
            )
        ]
        if p.provider:
            p.queries.append(Query(text="mix", types=["playlist"]))
        p.notes.append("omiljeno iz biblioteke")
    elif intent.long_unplayed:
        p.queries += [Query(types=["album", "track"], library_only=True, random=True)]
        p.unplayed_days = 30
        if not p.provider:
            p.blend = BLEND_SONGS
        p.notes.append(
            "nasumično iz biblioteke, bez onoga što je pušteno u poslednjih 30 dana"
        )
    elif intent.similar_to:
        p.radio_of = intent.similar_to
        p.queries.append(Query(text=intent.similar_to, types=["artist"]))
        if intent.energy == "livelier":
            p.notes.append(
                "sličan izvođaču; življe: radio-mod i live/best of (heuristika)"
            )
            p.queries.append(
                Query(text=f"{intent.similar_to} live", types=["album", "playlist"])
            )
        elif intent.energy == "calmer":
            p.notes.append("sličan izvođaču; mirnije: acoustic/unplugged (heuristika)")
            p.queries.append(
                Query(text=f"{intent.similar_to} acoustic", types=["album", "playlist"])
            )
    elif (
        intent.refers_previous
        and intent.energy
        and (artist or (session and session.current))
    ):
        base = artist or (session.current.artist if session and session.current else "")
        words = _LIVELIER if intent.energy == "livelier" else _CALMER
        p.avoid_artist = None
        p.boost_words = list(words)
        if session and session.current:
            p.exclude_uris = [session.current.uri]
        for w in words:
            p.queries.append(
                Query(
                    text=f"{base} {w}",
                    types=["album", "playlist", "track"],
                    artist=base or None,
                )
            )
        p.want_artist = base
        p.notes.append(
            f"isti izvođač, {'življe' if intent.energy == 'livelier' else 'mirnije'} "
            f"(tražim: {', '.join(words)}; heuristika)"
        )
    elif intent.occasion and intent.occasion in _OCCASION_TERMS:
        words = _OCCASION_TERMS[intent.occasion]
        tail = " instrumental" if intent.vocals == "none" else ""
        p.queries.append(Query(text=words[0] + tail, types=["playlist", "radio"]))
        for w in words[1:]:
            p.queries.append(Query(text=w + tail, types=["playlist"]))
        p.prefer_types = ["playlist"]
        p.notes.append(
            f"prilika '{intent.occasion}': tražim plejliste "
            f"({', '.join(words)}; heuristika)"
        )
    elif intent.mood or intent.genre or intent.era or intent.origin:
        terms: list[str] = []
        if intent.mood:
            terms = _MOOD_TERMS.get(intent.mood, [intent.mood])[:1]
        if intent.genre:
            terms.append(_GENRE_TERMS.get(intent.genre, intent.genre))
        if intent.era:
            terms.append(intent.era)
        if intent.origin == "domestic":
            terms.append("ex yu")
        tail = " instrumental" if intent.vocals == "none" else ""
        p.queries.append(
            Query(text=" ".join(terms) + tail, types=["playlist", "radio"])
        )
        if intent.mood and len(_MOOD_TERMS.get(intent.mood, [])) > 1:
            p.queries.append(
                Query(text=_MOOD_TERMS[intent.mood][1] + tail, types=["playlist"])
            )
        if tail:
            p.boost_words = ["instrumental"]
            p.notes.append("bez vokala: dodajem 'instrumental' u svaku pretragu")
        p.prefer_types = ["playlist"]
        p.notes.append("raspoloženje/žanr/period kao pretraga plejlista")
    elif intent.vocals == "none":
        base = artist or (session.artist if session else None) or ""
        if base:
            p.queries.append(
                Query(text=f"{base} instrumental", types=["album", "playlist", "track"])
            )
        else:
            # No artist: the word alone finds tracks that merely carry it in the
            # title (an "Instrumental" version of a band's song). Playlists made
            # for listening to music without vocals are the better source.
            p.queries += [
                Query(text=text, types=["playlist"])
                for text in (
                    "instrumental music",
                    "instrumental rock",
                    "instrumental jazz",
                    "instrumental guitar",
                    "film soundtrack instrumental",
                    "instrumental electronic",
                )
            ]
            p.prefer_types = ["playlist"]
        p.boost_words = ["instrumental"]
        p.notes.append("bez vokala: tražim instrumental (heuristika)")
    elif intent.best_of and artist:
        p.queries += [
            Query(
                text=f"{artist} greatest hits",
                types=["album", "playlist"],
                artist=artist,
            ),
            Query(text=artist, types=["artist", "album"], artist=None),
        ]
        p.prefer_types = ["album"]
    elif intent.media_type == "radio" and intent.query:
        p.queries.append(Query(text=intent.query, types=["radio"], library_only=lib))
        p.prefer_types = ["radio"]
    elif track:
        p.queries.append(
            Query(text=track, types=["track"], artist=artist, library_only=lib)
        )
        p.prefer_types = ["track"]
    elif album:
        p.queries.append(
            Query(text=album, types=["album"], artist=artist, library_only=lib)
        )
        p.prefer_types = ["album"]
    elif artist or intent.query:
        text = artist or intent.query
        p.queries.append(Query(text=text, types=list(_ALL_TYPES), library_only=lib))
        p.prefer_types = ["artist", "track", "album"]
    elif intent.surprise or (lib and not intent.query):
        p.queries += [Query(types=["album", "track"], library_only=True, random=True)]
        if not p.provider:
            p.blend = BLEND_SONGS
        p.notes.append("nasumično iz biblioteke, uz YouTube Music i Deezer")
    if intent.vocals in {"female", "male"}:
        p.notes.append("vokal se ne može proveriti u metapodacima; nije filtrirano")
    for q in p.queries:
        if p.provider and q.library_only and not q.favorite:
            q.library_only = False
    return p


def describe(intent: MusicIntent) -> str:
    """Return a one-line explanation of how the request was understood."""
    bits = [
        f"{k}={v}" for k, v in intent.as_dict().items() if k not in {"text", "language"}
    ]
    return fold(", ".join(bits))
