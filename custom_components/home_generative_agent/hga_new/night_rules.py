"""
Lights the person asked to keep on when they say "Laku noć".

A rule is an ordinary memory (``hga_memory`` action ``remember``, or a spoken
sentence, see below) tagged ``night:keep`` plus one ``entity:<entity_id>`` tag
per light it covers, for example::

    kind: preference
    text: Ne gasi lampu u spavaćoj sobi kad kažem laku noć
    tags: [night:keep, entity:light.lampa1]

The rule is read from the tags, never guessed from the sentence at the moment
of "Laku noć", so the command cannot switch off something it was told to
leave alone, and a rule it cannot map to an entity is simply not applied.

Spoken rules ("Ne gasi lampu 1 kad kažem laku noć") are turned into that
memory here, but only when every part is understood: what to keep is matched
to the lights "Laku noć" really switches off by the words of their names; a
sentence that matches nothing, or too much, stores nothing and says so.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

KEEP_TAG = "night:keep"
ENTITY_PREFIX = "entity:"


def keep_on_entities(items: list[Any]) -> set[str]:
    """Return the entity ids that ``items`` (memories) say to leave on."""
    kept: set[str] = set()
    for item in items:
        tags = {str(tag).lower() for tag in getattr(item, "tags", None) or []}
        if KEEP_TAG not in tags:
            continue
        kept.update(
            tag[len(ENTITY_PREFIX) :]
            for tag in tags
            if tag.startswith(ENTITY_PREFIX) and len(tag) > len(ENTITY_PREFIX)
        )
    return kept


# -- rules said in a sentence ---------------------------------------------------

_SPECIAL = str.maketrans({"đ": "dj", "Đ": "dj"})
_WHEN = (
    r"(?:kad|kada|kod|pri|ako)\s+(?:ja\s+)?"
    r"(?:kazem|reknem|izgovorim)\s+(?:hga\s+)?laku\s+noc"
)
_KEEP_VERB = (
    r"(?:ne\s+gasi|ne\s+ugasi|ne\s+iskljucuj|ne\s+iskljuci|"
    r"nemoj\s+da\s+(?:gasis|ugasis|iskljucujes|iskljucis))"
)
_KEEP = (
    re.compile(rf"^{_KEEP_VERB}\s+(?P<what>.+?)\s+{_WHEN}$"),
    re.compile(rf"^{_WHEN},?\s+{_KEEP_VERB}\s+(?P<what>.+)$"),
    re.compile(
        r"^(?:ostavi|ostavljaj|neka\s+ostane)\s+(?P<what>.+?)\s+"
        rf"(?:upaljen\w*|ukljucen\w*|da\s+svetli|da\s+gori)\s+{_WHEN}$"
    ),
)
_RELEASE = re.compile(
    rf"^(?:(?:opet|ponovo)\s+gasi|gasi\s+(?:opet|ponovo))\s+(?P<what>.+?)\s+{_WHEN}$"
)
_ALL = re.compile(r"\b(?:sva|sve|svako|svaku|bilo\s+koje|nijedn\w+|ni\s+jedn\w+)\b")
_WORD = re.compile(r"[a-z]+|[0-9]+")  # "lampa1" is "lampa" and "1"
_STEM = 4
_NUMBERS = {
    "jedan": "1",
    "jedna": "1",
    "jedno": "1",
    "dva": "2",
    "dve": "2",
    "tri": "3",
}
# words that say little about which light (generic)
_GENERIC = {"svet", "lamp", "ligh"}


@dataclass(frozen=True, slots=True)
class SpokenRule:
    """A "keep it on" (or "switch it off again") rule found in a sentence."""

    action: str  # "keep" | "release"
    what: str  # the folded words naming the light(s)


# Speech-to-text for Serbian often answers in Cyrillic ("Лаку ноћ").
_CYR_FROM = "абвгдезијклмнопрстуфхцчш"
_CYR_TO = "abvgdezijklmnoprstufhccs"
CYRILLIC = str.maketrans(
    {
        **dict(zip(_CYR_FROM, _CYR_TO, strict=True)),
        "ђ": "dj",
        "ж": "z",
        "љ": "lj",
        "њ": "nj",
        "ћ": "c",
        "џ": "dz",
    }
)


def fold_text(text: str) -> str:
    """Lowercase, strip diacritics (š, č, ć, ž, đ), punctuation to spaces."""
    low = unicodedata.normalize(
        "NFKD", text.lower().translate(CYRILLIC).translate(_SPECIAL)
    )
    plain = "".join(c for c in low if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", plain).split())


def parse_spoken_rule(text: str) -> SpokenRule | None:
    """Return the rule a sentence states, or ``None`` when it is not one."""
    flat = fold_text(text)
    for pattern in _KEEP:
        match = pattern.match(flat)
        if match:
            return SpokenRule("keep", match.group("what").strip())
    match = _RELEASE.match(flat)
    if match:
        return SpokenRule("release", match.group("what").strip())
    return None


def _tokens(text: str) -> tuple[set[str], set[str]]:
    """Return (word stems, digits) of ``text``."""
    stems: set[str] = set()
    digits: set[str] = set()
    for word in _WORD.findall(fold_text(text)):
        if word.isdigit():
            digits.add(word)
        elif word in _NUMBERS:
            digits.add(_NUMBERS[word])
        elif len(word) >= 3:  # noqa: PLR2004
            stems.add(word[:_STEM])
    return stems, digits


def resolve_lights(
    what: str,
    lights: dict[str, str],
    rooms: dict[str, tuple[str, ...]],
) -> list[str]:
    """
    Return the entity ids ``what`` names, or an empty list when unclear.

    ``lights`` maps entity id to its friendly name (only lights "Laku noć"
    switches off), ``rooms`` maps a room word stem to its entity ids. A room
    word or "sva svetla" selects whole groups; otherwise the words of the
    names decide. Only generic words ("svetlo", "lampa") match several lights
    and that is refused as unclear unless exactly one light has the word.
    """
    flat = fold_text(what)
    stems, digits = _tokens(flat)
    chosen: list[str] = []
    for stem, eids in rooms.items():
        if stem in stems:
            chosen += [e for e in eids if e in lights and e not in chosen]
    if chosen:
        return chosen
    if _ALL.search(flat):
        return list(lights)
    specific: dict[str, int] = {}
    generic: list[str] = []
    for eid, name in lights.items():
        n_stems, n_digits = _tokens(name)
        shared = n_stems & stems
        if not shared:
            continue  # a number alone never names a light
        score = len(shared - _GENERIC) + len(n_digits & digits)
        if score:
            specific[eid] = score
        else:
            generic.append(eid)
    if specific:
        best = max(specific.values())
        return [e for e, v in specific.items() if v == best]
    return generic if len(generic) == 1 else []
