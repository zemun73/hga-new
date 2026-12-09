"""
Semantic similarity without a model: folded text, character trigrams, synonyms.

This is lexical-semantic, not neural embeddings: "ovlaživač" finds "ovlazivac"
and "humidifier", "grejanje" finds "heating", and a typo still lands close.
It is deterministic, offline and fast enough for a store of a thousand items.
Real embeddings can replace ``similarity`` later without changing callers.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

_SPECIAL = str.maketrans({"đ": "dj", "Đ": "dj"})
_WORD = re.compile(r"\w+", re.UNICODE)
# Groups of words that mean the same thing (folded, Serbian and English).
_SYNONYMS = (
    {"ovlazivac", "ovlazivaca", "humidifier", "humidity", "vlaznost", "vlaznosti"},
    {"precisc", "preciscivac", "preciscivaca", "purifier", "purification", "vazduh"},
    {"klima", "klimu", "klime", "grejanje", "grejanja", "heating", "heat", "climate"},
    {"svetlo", "svetla", "lampa", "lampu", "light", "lights", "lamp"},
    {"muzika", "muziku", "pesma", "pesmu", "music", "song", "track"},
    {"temperatura", "temperaturu", "temperature"},
    {"alarm", "alarma", "sirena", "siren"},
    {"nije", "nikad", "ne", "never", "not"},
)
_SYN: dict[str, int] = {w: i for i, grp in enumerate(_SYNONYMS) for w in grp}


def fold(text: str) -> str:
    """Lower-case, without diacritics (š→s, đ→dj)."""
    text = unicodedata.normalize("NFKD", text.translate(_SPECIAL).lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def tokens(text: str) -> list[str]:
    """Folded words, each replaced by its synonym-group token when it has one."""
    out = []
    for w in _WORD.findall(fold(text)):
        if len(w) < 2:  # noqa: PLR2004
            continue
        group = _SYN.get(w) if w in _SYN else _SYN.get(w[:7])
        out.append(f"~{group}" if group is not None else w)
    return out


def _grams(text: str) -> Counter[str]:
    f = " ".join(_WORD.findall(fold(text)))
    padded = f"  {f}  "
    return Counter(padded[i : i + 3] for i in range(len(padded) - 2))


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b.get(k, 0) for k in a)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def similarity(a: str, b: str) -> float:
    """Return 0..1: the better of word-level (with synonyms) and trigram match."""
    ta, tb = set(tokens(a)), set(tokens(b))
    word = len(ta & tb) / len(ta) if ta else 0.0  # how much of ``a`` is in ``b``
    return max(word, _cosine(_grams(a), _grams(b)))
