"""
Speech that is not meant for the house: a television or a radio in the room.

The speech-to-text model writes down whatever it hears. English sentences from
a film, or a programme in another language, then reached the language model as
if they had been said, were answered, and used up the quota (one of them even
got "I deleted that information" as an answer). A transcript that is clearly
English is dropped before anything reads it.

Serbian written in Latin letters shares a few short words with English ("to",
"on", "no"), so only words that are not Serbian count.
"""

from __future__ import annotations

import re

_FOLD = str.maketrans("čćžšđň", "cczsdn")
_WORDS = re.compile(r"[a-z']+")
_CYRILLIC = re.compile(r"[\u0400-\u04ff]")
_ENGLISH = frozenset(
    {
        "the", "of", "and", "we", "you", "is", "are", "that", "this", "with",
        "for", "have", "has", "was", "were", "our", "your", "they", "them",
        "those", "these", "more", "over", "not", "but", "what", "which", "from",
        "there", "their", "its", "it's", "nobody", "thinks", "think", "because",
        "would", "could", "should", "will", "can't", "don't", "about", "into",
        "than", "then", "when", "where", "who", "how", "just", "like", "know",
        "going", "want", "really", "people", "time", "long", "periods",
    }
)  # fmt: skip
_COMMAND = re.compile(
    r"^\W*((?:alexa|aleksa)\W+)?(pusti|pustaj|upali|ugasi|uklju[cč]i|isklju[cč]i|pojača?j|"
    r"pojacaj|smanji|napravi|stavi|vrati|zaustavi|nastavi|dodaj|postavi|"
    r"prebaci|otvori|zatvori|pokreni|zaustavi|prekini)\b",
    re.IGNORECASE,
)
# What the model writes for silence or for the end of a programme.
_PHRASES = frozenset(
    {
        "hvala sto pratite", "hvala sto ste pratili", "hvala na paznji",
        "hvala na gledanju", "hvala za pozornost", "hvala na pozornosti",
        "hvala sto ste gledali", "hvala na svijetu", "titlovi", "titl",
        "prijatno gledanje", "prevod i obrada",
    }
)  # fmt: skip
# Any of these beginnings means a long sentence may still be for the house.
_FOR_HOUSE = re.compile(
    r"\b(nano|hej|klim|svetl|svjetl|lamp|muzik|pesm|radi[jo]|televiz|tv\b|eon|kanal|"
    r"kuhinj|sob|hodnik|grej|hlad|topl|zim|vazduh|precisc|ovlaziv|vlaz|temperatur|"
    r"vrem|kis|sneg|prognoz|podset|tajmer|alarm|budi|glasn|tis|pojac|smanj|upali|"
    r"ugasi|ukljuc|iskljuc|pusti|zaustav|nastav|otvori|zatvori|kaze|reci|"
    r"objasni|da li|koliko|kako|zasto|sta|gde|kad|ko|koj)",
)
LONG_WORDS = 8
MIN_WORDS = 3
MIN_HITS = 2
MIN_SHARE = 0.25


def _plain(text: str) -> str:
    folded = text.lower().translate(_FOLD)
    return " ".join(re.findall(r"\w+", folded))


def is_programme(text: str | None, *, tv_on: bool) -> bool:
    """
    Return whether the transcript is a programme, not somebody speaking.

    A known closing phrase always is. While the TV is on, so is a long sentence
    without one word a request to the house or a question would have.
    """
    if not text or _CYRILLIC.search(text):
        return False
    plain = _plain(text)
    if plain in _PHRASES:
        return True
    if not tv_on or _COMMAND.match(text):
        return False
    return len(plain.split()) >= LONG_WORDS and not _FOR_HOUSE.search(plain)


def is_foreign_noise(text: str | None) -> bool:
    """Return whether the transcript is English speech, not a command."""
    if not text or _CYRILLIC.search(text):
        return False
    if _COMMAND.match(text):  # "pusti what is love" is a song, said in Serbian
        return False
    words = _WORDS.findall(text.lower())
    if len(words) < MIN_WORDS:
        return False
    hits = sum(1 for w in words if w in _ENGLISH)
    return hits >= MIN_HITS and hits / len(words) >= MIN_SHARE
