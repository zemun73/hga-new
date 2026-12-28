"""
Music intent understanding (Serbian and English), deterministic.

Turns a sentence into a ``MusicIntent``: the action, what to play, and the
modifiers (mood, energy, era, vocals, source, player). Words are compared
without diacritics, so "pusti nešto mirnije" and "pusti nesto mirnije" read
the same. Nothing here calls a model: the same sentence always gives the same
intent. What the words do not say stays empty and is filled from the session
(``refers_previous``), never guessed.
"""

# ruff: noqa: PLR0912, PLR2004, E501

from __future__ import annotations

import re

from .models import MusicIntent, fold

_FILLER = {
    "pusti",
    "pustiti",
    "pustaj",
    "pustite",
    "pokreni",
    "zasviraj",
    "zasvirati",
    "ukljuci",
    "hocu",
    "zelim",
    "daj",
    "mi",
    "me",
    "nam",
    "bih",
    "bi",
    "da",
    "li",
    "molim",
    "te",
    "hej",
    "hga",
    "ok",
    "play",
    "put",
    "on",
    "start",
    "i",
    "ja",
    "nesto",
    "neku",
    "neki",
    "neko",
    "neke",
    "one",
    "ono",
    "ovo",
    "ova",
    "ovaj",
    "ovu",
    "muziku",
    "muzika",
    "muzike",
    "pesmu",
    "pesma",
    "pesme",
    "izvodjaca",
    "izvodjac",
    "album",
    "albuma",
    "radio",
    "stanicu",
    "stanica",
    "malo",
    "bas",
    "jos",
    "vise",
    "the",
    "some",
    "a",
    "an",
    "please",
    "want",
    "to",
    "would",
    "like",
    "listen",
    "song",
    "songs",
    "music",
    "track",
    "artist",
    "moje",
    "moj",
    "moju",
    "moji",
    "omiljeni",
    "omiljenu",
    "dodaj",
    "add",
    "something",
    "anything",
    "izaberi",
    "odaberi",
    "choose",
    "pick",
    "stavi",
    "za",
    "sto",
    "koji",
    "koju",
    "koje",
    "sam",
    "smo",
    "je",
    "su",
    "dugo",
    "nisam",
    "slusao",
    "slusali",
    "juce",
    "malopre",
    "onu",
    "ona",
    "taj",
    "ta",
    "ovog",
    "ovoj",
    "ovom",
    "ovakav",
    "zvuk",
    "iz",
    "od",
    "from",
    "by",
}
_BOUNDARY = {
    "ali",
    "but",
    "na",
    "u",
    "on",
    "in",
    "kao",
    "slicno",
    "poput",
    "like",
    "za",
    "iz",
    "from",
    "sa",
    "preko",
    "via",
    "sto",
    "koji",
    "koju",
    "koje",
}
_MOODS = {
    "opusten": "relaxed",
    "opustan": "relaxed",
    "opustaj": "relaxed",  # "opuštajuća muzika"
    "umirujuc": "calm",
    "relax": "relaxed",
    "chill": "relaxed",
    "mirn": "calm",
    "calm": "calm",
    "tih": "calm",
    "romantic": "romantic",
    "romantik": "romantic",
    "voznj": "driving",
    "vozim": "driving",
    "driving": "driving",
    "putovan": "driving",
    "tuzn": "sad",
    "sad": "sad",
    "melanholi": "sad",
    "vesel": "happy",
    "happy": "happy",
    "radosn": "happy",
    "spavanj": "sleep",
    "sleep": "sleep",
    "uspavank": "sleep",
    "zurk": "party",
    "party": "party",
    "igranj": "party",
    "fokus": "focus",
    "ucenj": "focus",
    "radu": "focus",
    "focus": "focus",
}
_GENRES = {
    "rock": "rock",
    "pop": "pop",
    "jazz": "jazz",
    "dzez": "jazz",
    "blues": "blues",
    "klasi": "classical",
    "classical": "classical",
    "folk": "folk",
    "narodn": "folk",
    "hip hop": "hip hop",
    "rep": "hip hop",
    "elektron": "electronic",
    "electronic": "electronic",
    "metal": "metal",
    "reggae": "reggae",
    "soul": "soul",
    "funk": "funk",
    "disko": "disco",
    "disco": "disco",
    "country": "country",
}
_ERAS = {
    "pedesetih": "1950s",
    "sezdesetih": "1960s",
    "sedamdesetih": "1970s",
    "osamdesetih": "1980s",
    "devedesetih": "1990s",
    "dvehiljaditih": "2000s",
    "50s": "1950s",
    "60s": "1960s",
    "70s": "1970s",
    "80s": "1980s",
    "90s": "1990s",
    "eighties": "1980s",
    "seventies": "1970s",
    "nineties": "1990s",
    "sixties": "1960s",
}
_SOURCES = {
    "deezer": "deezer",
    "dizer": "deezer",
    "youtube": "youtube",
    "jutjub": "youtube",
    "nas": "library",
    "biblioteke": "library",
    "biblioteci": "library",
    "lokaln": "library",
    "local": "library",
    "radio": "radio",
}
_VOLUME_SET = re.compile(
    r"(?:glasnoc\w*|volume|jacin\w*|na)\s*(?:na|to|=)?\s*(\d{1,3})\b"
)
_ALL = re.compile(
    r"\b(svim|svuda|sve prostorije|svakoj|all rooms|everywhere|all players|svi plejeri)\b"
)


# "za slavu", "za ples": what the music is for. The stem is matched after "za".
_OCCASIONS = {
    "slav": "slava",
    "krsn": "slava",
    "svadb": "svadba",
    "rodjendan": "rodjendan",
    "veceru": "vecera",
    "vecera": "vecera",
    "rucak": "rucak",
    "rucku": "rucak",
    "dorucak": "jutro",
    "dorucku": "jutro",
    "jutarnju kafu": "jutro",
    "kafu": "jutro",
    "ples": "zurka",
    "igranku": "zurka",
    "zurku": "zurka",
    "zurka": "zurka",
    "spavanje": "spavanje",
    "spavanj": "spavanje",
    "trcanje": "trening",
    "trening": "trening",
    "vezbanje": "trening",
    "ucenje": "ucenje",
    "put": "put",
    "putovanje": "put",
    "decu": "deca",
    "bebe": "deca",
    "bozic": "bozic",
    "novu godinu": "nova godina",
    "novogodisn": "nova godina",
}


def _has(text: str, *words: str) -> bool:
    return any(re.search(rf"\b{re.escape(w)}", text) for w in words)


def _detect_language(raw: str) -> str:
    folded = fold(raw)
    en = len(
        re.findall(
            r"\b(play|the|some|like|please|turn|next|previous|pause|volume)\b", folded
        )
    )
    sr = len(
        re.findall(
            r"\b(pusti|nesto|molim|sledec\w*|prethodn\w*|pauziraj|glasnoc\w*|hocu|zelim|mirnije)\b",
            folded,
        )
    )
    return "en" if en > sr else "sr"


def _classify(f: str, i: MusicIntent) -> None:  # noqa: PLR0915, C901
    """Set ``i.action`` (and flags that decide it) from the folded text."""
    if _has(
        f,
        "sta svira",
        "sta to svira",
        "sta ovo svira",
        "sta se svira",
        "koja pesma",
        "koja je ovo pesma",
        "koja je ovo muzika",
        "ko peva",
        "ko pjeva",
        "what is playing",
        "what s playing",
        "whats playing",
        "what song",
        "what is this song",
    ):
        i.action = "now_playing"
    elif _has(
        f,
        "ne svidja",
        "ne svidj",
        "dislike",
        "hate",
        "mrzim",
        "ne volim",
        "ne podnosim",
    ):
        i.action = "dislike"
    elif _has(f, "nemoj vise", "never suggest", "stop suggesting", "ne predlazi"):
        i.action = "block"
    elif _has(
        f,
        "zapamti",
        "remember",
        "volim ovo",
        "svidja mi se",
        "svidja mi",
        "like this",
        "love this",
        "dodaj u omiljene",
        "favorite",
        "favourite",
    ):
        i.action = "like"
    elif _has(f, "vrati prethodni red", "restore the queue", "previous queue"):
        i.action = "restore_queue"
    elif _has(f, "vrati", "go back to", "bring back") and _has(
        f, "pesm", "song", "malopre", "earlier"
    ):
        i.action = "back"
    elif _has(
        f,
        "obrisi red",
        "ocisti red",
        "isprazni red",
        "clear the queue",
        "clear queue",
        "empty the queue",
    ):
        i.action = "clear_queue"
    elif _has(
        f,
        "prebaci",
        "premesti",
        "move",
        "transfer",
        "switch to",
        "nastavi na",
        "continue on",
    ):
        i.action = "transfer"
    elif _has(f, "dodaj", "add") and _has(f, "red", "queue", "listu"):
        i.action = "queue_add"
        i.enqueue = "add"
    elif _has(f, "sledecu", "sledece", "play next", "next up") and _has(
        f, "pusti", "play", "stavi"
    ):
        i.action = "play"
        i.enqueue = "next"
    elif re.search(
        r"\b(nesto|something|muziku|pesmu|music)\b.*\b(kao|slicno|poput|like|similar)\b",
        f,
    ) or re.search(r"^\s*(kao|slicno|like)\b", f):
        i.action = "play"
    elif _has(f, "ugasi", "iskljuci", "zaustavi", "stopiraj") and _has(
        f, "strimer", "kembridz", "cambridge", "cambrige"
    ):
        i.action = "stop"  # "ugasi strimer": the streamer is one device
    elif _has(
        f,
        "ugasi muziku",
        "iskljuci muziku",
        "zaustavi muziku",
        "stop the music",
        "stop music",
        "turn off the music",
        "stop playing",
        "stop",
    ):
        i.action = "stop"
    elif _has(f, "pauziraj", "pauza", "pause", "zaustavi na tren"):
        i.action = "pause"
    elif _has(f, "pojacaj", "glasnije", "louder", "turn up", "volume up"):
        i.action = "volume"
        i.volume_delta = 10
    elif _has(
        f,
        "utisaj",
        "stisaj",
        "tise",
        "quieter",
        "turn down",
        "volume down",
        "lower the volume",
    ):
        i.action = "volume"
        i.volume_delta = -10
    elif m := _VOLUME_SET.search(f):
        i.action = "volume"
        i.volume = max(0, min(100, int(m.group(1))))
    elif _has(
        f,
        "sledeca",
        "sledecu pesmu",
        "preskoci",
        "skip",
        "next song",
        "next track",
        "next",
    ):
        i.action = "next"
    elif _has(f, "prethodna", "prethodnu", "previous", "nazad", "go back", "last song"):
        i.action = "previous"
    elif _has(f, "izmesaj", "shuffle", "nasumicno", "random order"):
        i.action = "shuffle"
        i.flag = not _has(f, "iskljuci", "ne ", "off", "stop")
    elif _has(f, "ponavljaj", "repeat", "ponovi"):
        i.action = "repeat"
        i.flag = not _has(f, "iskljuci", "ne ", "off", "stop")
    elif _has(
        f,
        "predlozi",
        "preporuci",
        "recommend",
        "suggest",
        "sta da slusam",
        "what should i listen",
    ):
        i.action = "recommend"
    elif _has(
        f,
        "nastavi ono",
        "nastavi sa onim",
        "continue what",
        "pick up where",
        "ono sto sam slusao",
    ):
        i.action = "play"
        i.resume_last = True
    elif _has(f, "nastavi", "resume", "continue", "nastavi muziku", "unpause"):
        i.action = "resume"
    elif _has(
        f,
        "pusti",
        "pokreni",
        "zasviraj",
        "play",
        "ukljuci",
        "hocu",
        "zelim",
        "want",
        "put on",
        "daj mi",
        "stavi",
        "izaberi",
        "odaberi",
        "choose",
        "pick",
    ):
        i.action = "play"


def _modifiers(f: str, i: MusicIntent) -> None:
    m = re.search(r"\bza\s+(?:nasu\s+|krsnu\s+|moju\s+)?([a-z]+(?:\s+[a-z]+)?)", f)
    if m:
        tail = m.group(1)
        for stem, occ in _OCCASIONS.items():
            if tail.startswith(stem) or tail.split()[0].startswith(stem):
                i.occasion = occ
                break
    for stem, mood in _MOODS.items():
        if re.search(rf"\b{stem}", f):
            i.mood = mood
            break
    for stem, genre in _GENRES.items():
        if re.search(rf"\b{stem}", f):
            i.genre = genre
            break
    for word, era in _ERAS.items():
        if re.search(rf"\b{word}\b", f):
            i.era = era
    if _has(f, "domac", "srpsk", "balkansk", "domestic", "local music", "yu "):
        i.origin = "domestic"
    elif _has(f, "strani", "foreign", "international", "svetsk"):
        i.origin = "foreign"
    if _has(
        f,
        "energicn",
        "zivlj",
        "zivahn",
        "brze",
        "brzi",
        "jace",
        "livelier",
        "upbeat",
        "energetic",
        "faster",
    ):
        i.energy = "livelier"
    elif _has(
        f,
        "mirnij",
        "tisi",
        "sporij",
        "calmer",
        "quieter music",
        "softer",
        "slower",
        "mellow",
    ):
        i.energy = "calmer"
    if _has(
        f, "bez vokala", "instrumental", "no vocals", "without vocals", "bez teksta"
    ):
        i.vocals = "none"
    elif _has(
        f, "zenski vokal", "zenski glas", "female vocal", "female voice", "pevacica"
    ):
        i.vocals = "female"
    elif _has(f, "muski vokal", "muski glas", "male vocal", "male voice"):
        i.vocals = "male"
    for word, src in _SOURCES.items():
        exact = word in {"nas", "radio", "local"}
        if re.search(rf"\b{word}\b" if exact else rf"\b{word}", f):
            i.source = src
            break
    if i.energy and i.mood == "calm" and _has(f, "mirnij"):
        i.mood = None  # "mirnije" is a comparison, not a mood to search for
    i.surprise = _has(
        f,
        "iznenadi",
        "znenadi",
        "surprise",
        "bilo sta",
        "anything",
        "nesto dobro",
        "neku dobru",
    )
    i.long_unplayed = _has(
        f,
        "dugo nisam",
        "nisam dugo",
        "haven t heard",
        "havent heard",
        "not heard in a while",
        "forgot",
        "davno nisam",
    )
    i.favorite_mix = _has(
        f,
        "omiljeni",
        "omiljenu",
        "omiljene",
        "favorite",
        "favourite",
        "my mix",
        "moj miks",
        "moj mix",
    ) and _has(f, "miks", "mix", "playlist", "plejlist", "lista")
    i.best_of = _has(f, "najbolji", "najbolje", "best album", "best of", "greatest")
    i.refers_previous = _has(
        f,
        "ovog izvodjaca",
        "ovaj izvodjac",
        "ove pesme",
        "ovoj pesmi",
        "ovu pesmu",
        "ovaj album",
        "ovog albuma",
        "this artist",
        "this song",
        "this album",
        "slicno ovoj",
        "like this",
        "similar to this",
        "isti izvodjac",
        "same artist",
        "prethodn",
        "malopre",
        "ono sto",
        "izaberi",
        "mirnije",
        "zivlje",
        "energicnije",
        "jace",
        "tisi",
        "ovo mi",
        "ovo se",
        "to mi",
    ) and not _has(f, "ovakav zvuk")


_MODIFIER_WORDS = set(_ERAS) | {
    "domaci",
    "domaca",
    "domace",
    "strani",
    "dobru",
    "dobro",
    "dobar",
    "dobra",
    "najbolji",
    "najbolje",
    "miks",
    "mix",
    "bez",
    "vokala",
    "instrumental",
    "iznenadi",
    "me",
    "mirnije",
    "zivlje",
    "energicnije",
    "izvodjaca",
    "ovog",
    "ovaj",
    "ovo",
    "ovu",
    "next",
    "sledece",
    "sledecu",
    "red",
    "queue",
}


def _is_modifier(fw: str) -> bool:
    if fw in _MODIFIER_WORDS or fw in _SOURCES:
        return True
    if fw.startswith(("instrumental", "vokal")):  # "instrumentalnu", "vokala"
        return True
    return any(
        fw.startswith(stem)
        for stem in (*_MOODS, *(g for g in _GENRES if len(g) > 3))
        if len(stem) > 3
    ) or fw in {"rock", "pop", "jazz", "blues", "folk", "metal", "soul", "funk", "rep"}


def _player_words(f: str, players: list[str]) -> str | None:
    """Return the words naming one of ``players`` after "na/u/on/in/to"."""
    want = re.sub(r"\btelevizor\w*", "tv", f)
    for alias in ("cambridge", "kembridz", "cambrige"):
        want = want.replace(alias, "cambr")
    hay = (
        fold(" ".join(players))
        .replace("cambridge", "cambr")
        .replace("cambrige", "cambr")
    )
    m = re.search(r"^.*\b(?:na|u|on|in|to|nastavi na)\s+(?:the\s+)?(.+)$", want)
    if not m:
        return None
    tail = m.group(1)
    tokens = [t[:4] for t in tail.split() if len(t) > 3]
    if any(t in hay for t in tokens) or any(
        t in hay for t in tail.split() if len(t) > 2
    ):
        return tail.strip()
    if re.search(r"\btv\b", tail) and re.search(r"\btv\b", hay):
        return tail.strip()
    return None


_ENGLISH_PREP = {"in", "on", "to"}
_PLACE_START = (
    "the",
    "tv",
    "cambr",
    "kembr",
    "living",
    "kitchen",
    "bedroom",
    "dnevn",
    "kuhinj",
    "spava",
)


def _names_a_place(word: str) -> bool:
    """Return whether the word after "in/on/to" starts a player or room name."""
    return word.startswith(_PLACE_START)


def _query(words: list[str]) -> str:
    """Return the name words: what is left after fillers, up to a boundary."""
    folded = [fold(w) for w in words]
    idx = 0
    while idx < len(words) and (folded[idx] in _FILLER or not folded[idx]):
        idx += 1
    seg: list[str] = []
    seg_f: list[str] = []
    for pos, (w, fw) in enumerate(zip(words[idx:], folded[idx:], strict=False)):
        nxt = folded[idx + pos + 1] if idx + pos + 1 < len(folded) else ""
        if fw in _ENGLISH_PREP and not _names_a_place(nxt):
            seg.append(w)  # "Brothers In Arms": part of the name, not "in <player>"
            seg_f.append(fw)
            continue
        if fw in _BOUNDARY or w.endswith(","):
            if w.endswith(",") and fw not in _BOUNDARY:
                seg.append(w.rstrip(","))
                seg_f.append(fw)
            break
        seg.append(w)
        seg_f.append(fw)
    if not seg or all(fw in _FILLER or _is_modifier(fw) for fw in seg_f):
        return ""
    return " ".join(seg).strip(",.!?")


def _similar(words: list[str], i: MusicIntent) -> None:
    folded = [fold(w) for w in words]
    for idx, fw in enumerate(folded):
        two = fw == "similar" and idx + 1 < len(words) and folded[idx + 1] == "to"
        if fw in {"slicno", "slican", "slicne", "kao", "poput", "like"} or two:
            rest: list[str] = []
            for w, fwj in zip(
                words[idx + (2 if two else 1) :],
                folded[idx + (2 if two else 1) :],
                strict=False,
            ):
                if fwj in {"ali", "but", "samo", "only"}:
                    break
                rest.append(w.rstrip(","))
                if w.endswith(","):
                    break
            sim = " ".join(rest).strip()
            if not sim:
                return
            if fold(sim).split()[0] in {
                "prethodn",
                "prethodna",
                "prethodnu",
                "ovoj",
                "ovo",
                "ova",
                "ovu",
                "this",
                "previous",
                "last",
                "ovome",
                "tome",
            }:
                i.refers_previous = True
            else:
                i.similar_to = sim
            return


# "iznenadi me" with nothing else in the sentence (it has no verb to play).
# "vi znenadime" is how the speech-to-text sometimes writes it.
_SURPRISE_ONLY = re.compile(
    r"(?:(?:molim|te|ti|opet|ponovo|jos|nesto|muzikom|pesmom|me|iznenadi|"
    r"i?znenadime|znenadi|vi|i)\s*)+"
)

# "pusti ono što volim", "moju omiljenu muziku", "nešto po mom ukusu": the
# user's own favourites, and no name in the sentence.
_MINE = re.compile(r"\b(?:volim|omiljen\w*|po mom ukusu|moj ukus)\b")
_NO_NAME = re.compile(
    r"^(?:(?:molim|te|pusti|pustaj|zasviraj|mi|hajde|daj|ja|najvise|bas|ono|onu|one|ona|"
    r"nesto|neku|neke|neki|od|sto|sta|koju|koje|koja|koji|volim|moju|moje|moja|moj|"
    r"omiljen\w*|muzik\w*|pesm\w*|numer\w*|stvari|po|mom|ukusu|svoju|svoje|sad|sada)"
    r"\s*)+$"
)


def _own_favorites(f: str, i: MusicIntent) -> None:
    """Read "what I love" as the favourites, not as an artist called "volim"."""
    if i.action not in {"play", "resume", "recommend"}:
        return
    if not (_MINE.search(f) and _NO_NAME.fullmatch(f.strip(" .!?,"))):
        return
    i.action = "play"
    i.favorite_mix = i.own_favorites = True
    i.refers_previous = i.surprise = False
    i.query, i.artist, i.track, i.album = "", None, None, None


def parse(text: str, players: list[str] | None = None) -> MusicIntent:  # noqa: PLR0915
    """
    Parse one sentence into a ``MusicIntent``.

    ``players`` are the names and rooms of the real players: a phrase after
    "na"/"u"/"on" counts as a player only if it names one of them.
    """
    raw = text.strip()
    f = fold(raw)
    i = MusicIntent(text=raw, language=_detect_language(raw))
    _classify(f, i)
    _modifiers(f, i)
    if _ALL.search(f):
        i.all_players = True
    i.player = _player_words(f, players or [])
    words = raw.split()
    _similar(words, i)
    if re.search(r"\b(album|albuma|albumu)\b", f):
        i.media_type = "album"
    elif re.search(r"\b(plejlist\w*|playlist\w*)\b", f):
        i.media_type = "playlist"
    elif re.search(r"\bradio\b", f) and i.action == "play":
        i.media_type = "radio"
    if i.action in {"play", "queue_add", "recommend"}:
        words_for_query = words
        if i.player:
            # the last "na/in/on" that leads to a player: "Brothers In Arms na ..."
            cuts = [
                n
                for n, w in enumerate(words)
                if fold(w) in {"na", "u", "on", "in", "to"}
                and n > 0
                and _player_words(fold(" ".join(words[n:])), players or [])
            ]
            cut = cuts[-1] if cuts else None
            if cut is not None:
                words_for_query = words[:cut]
        i.query = _query(words_for_query)
    if i.query:
        parts = re.split(r"\s+(?:by|od)\s+", i.query, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2 and parts[0] and parts[1]:
            i.track, i.artist = parts[0].strip(), parts[1].strip()
            i.media_type = i.media_type or "track"
        elif i.media_type == "album":
            i.album = i.query
        elif i.media_type is None:
            i.artist = i.query  # a bare name after "pusti" is usually an artist
    if i.occasion and i.action in {"play", "resume", "unknown"}:
        i.action = "play"
        i.query = ""
        i.artist = None
        i.track = None
        i.media_type = None
    if i.resume_last or i.action in {"transfer", "like", "dislike", "block"}:
        i.query = ""
        i.artist = None
    if i.similar_to and i.artist and fold(i.artist) == fold(i.similar_to):
        i.artist = None
        i.query = ""
    if i.action == "unknown" and i.surprise and _SURPRISE_ONLY.fullmatch(f):
        i.action = "play"  # "iznenadi me" alone means: play something
    if i.action == "play" and i.energy and not i.query and not i.similar_to:
        i.refers_previous = True
    if i.action == "play" and not any(
        (
            i.query,
            i.similar_to,
            i.mood,
            i.occasion,
            i.genre,
            i.era,
            i.surprise,
            i.favorite_mix,
            i.long_unplayed,
            i.resume_last,
            i.energy,
            i.vocals,
            i.best_of,
            i.origin,
            i.source,
            i.refers_previous,
            i.enqueue,
            i.player,
        )
    ):
        if re.search(r"\b(nesto|something|anything)\b", f):
            i.surprise = True
        else:
            i.action = "resume"  # "pusti muziku": just start again
    _own_favorites(f, i)
    return i
