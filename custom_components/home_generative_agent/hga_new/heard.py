"""
Mis-heard commands: turn a slip of the speech-to-text into the command meant.

The Echo Show writes "Ustiti televizor" for "Pusti televizor". Every hard rule
reads exact words, so such a sentence used to fall through to a language model
and took a minute. This module repairs the verb, deterministically and without
a model:

* a word that is a known slip (a seed table plus what has been learned) becomes
  the verb it stands for;
* otherwise a word one or two letters away from exactly one known verb becomes
  that verb.

It only touches a sentence that names a device we know ("televizor", "lampa",
"klima"...) and never one that names a lock, the alarm, a camera or a cover:
those get no guessing. The caller also uses the repair only when a rule owns
the repaired sentence and no rule owned the original.

A repair that ended in a verified action is counted; after two such successes
the pair is kept (``learned``) and used like the seed table.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .memory.semantic import fold

if TYPE_CHECKING:
    from collections.abc import Callable

VERBS = (
    "pusti",
    "ugasi",
    "upali",
    "ukljuci",
    "iskljuci",
    "pojacaj",
    "smanji",
    "utisaj",
    "stisaj",
    "povecaj",
    "nastavi",
    "pauziraj",
    "zaustavi",
    "prebaci",
    "zatamni",
    "osvetli",
)

# Slips the Echo Show makes again and again; the first words of the list
# are the verb it should have been.
SEED: dict[str, str] = {
    "ustit": "pusti",
    "pustu": "pusti",
    "pusi": "pusti",
    "busti": "pusti",
    "pusty": "pusti",
    "ugazi": "ugasi",
    "ugas": "ugasi",
    "upalli": "upali",
    "pojaci": "pojacaj",
    "poacaj": "pojacaj",
    "pojasaj": "pojacaj",
    "smanjii": "smanji",
    "pauzira": "pauziraj",
    # heard on the Echo Show on 2026-12-19
    "usteknaj": "utisaj",
    "ustedi": "utisaj",
    "ustani": "pusti",
    "ustiti": "pusti",
}

_DEVICE = re.compile(
    r"^(televizor\w*|tv|tvu|lamp\w*|svetl\w*|klim\w*|muzik\w*|strimer\w*|"
    r"ventilator\w*|precistac\w*|ovlazivac\w*|pojacal\w*|zvuk\w*|ton|tona|"
    r"netflix|youtube|jutjub\w*)$"
)
# Never guessed at: locks, alarm, cameras, covers, doors.
_PROTECTED = re.compile(
    r"\b(brav\w*|zakljuc\w*|otkljuc\w*|alarm\w*|kamer\w*|rolet\w*|zavese\w*|"
    r"zavesa\w*|vrata|garaz\w*|sirena\w*)\b"
)
_WORD = re.compile(r"[a-z0-9]+")
LEARN_AFTER = 2  # confirmed successes before a guessed pair is kept


def _distance(a: str, b: str) -> int:
    """Return the Damerau-Levenshtein distance (a swap of two letters is 1)."""
    rows = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        rows[i][0] = i
    for j in range(len(b) + 1):
        rows[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            rows[i][j] = min(
                rows[i - 1][j] + 1, rows[i][j - 1] + 1, rows[i - 1][j - 1] + cost
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                rows[i][j] = min(rows[i][j], rows[i - 2][j - 2] + 1)
    return rows[-1][-1]


def nearest_verb(word: str) -> str | None:
    """
    Return the one known verb a badly spoiled word is closest to, if any.

    Wider than the everyday repair (up to three letters), so only for a sentence
    in which the rest already says what is meant.
    """
    word = fold(word)
    if len(word) < 5:  # noqa: PLR2004
        return None
    scored = sorted((_distance(word, v), v) for v in VERBS)
    if scored[0][0] <= 3 and scored[0][0] < scored[1][0]:  # noqa: PLR2004
        return scored[0][1]
    return None


class HeardFixer:
    """Repairs the verb of a mis-heard command and learns which repairs held."""

    def __init__(self, on_change: Callable[[], None] | None = None) -> None:
        """Start with the seed table; ``on_change`` is called when learning changes."""
        self.learned: dict[str, str] = {}
        self.counts: dict[str, int] = {}
        self.repairs = 0
        self._on_change = on_change
        self._pending: tuple[str, str] | None = None  # the last (wrong, right)

    def load(self, data: dict[str, dict[str, object]] | None) -> None:
        """Restore what was learned."""
        data = data or {}
        self.learned = {
            str(k): str(v) for k, v in (data.get("learned") or {}).items() if k and v
        }
        self.counts = {
            str(k): int(v)  # type: ignore[call-overload]
            for k, v in (data.get("counts") or {}).items()
        }

    def dump(self) -> dict[str, dict[str, object]]:
        """Return what to store."""
        return {"learned": dict(self.learned), "counts": dict(self.counts)}

    def _verb_for(self, word: str) -> str | None:
        if word in VERBS:
            return None
        known = SEED.get(word) or self.learned.get(word)
        if known:
            return known
        if len(word) < 5 or _DEVICE.match(word):  # noqa: PLR2004
            return None
        limit = 1 if len(word) <= 6 else 2  # noqa: PLR2004
        scored = sorted((_distance(word, v), v) for v in VERBS)
        best, second = scored[0], scored[1]
        if best[0] <= limit and best[0] < second[0]:
            return best[1]
        return None

    def correct(self, text: str) -> tuple[str, list[tuple[str, str]]]:
        """Return the sentence with its verbs repaired, and the repairs made."""
        folded = fold(text)
        words = _WORD.findall(folded)
        if not words or _PROTECTED.search(folded):
            return text, []
        if not any(_DEVICE.match(w) for w in words):
            return text, []
        repairs: list[tuple[str, str]] = []
        out = []
        for word in words:
            right = self._verb_for(word)
            if right is not None:
                repairs.append((word, right))
                out.append(right)
            else:
                out.append(word)
        if not repairs:
            return text, []
        return " ".join(out), repairs

    def note_attempt(self, repairs: list[tuple[str, str]]) -> None:
        """Remember the repairs of the command that is about to run."""
        self._pending = repairs[0] if repairs else None
        if repairs:
            self.repairs += 1

    def note_result(self, *, ok: bool) -> None:
        """Count a repair that ended well; keep the pair after enough of them."""
        pending, self._pending = self._pending, None
        if pending is None or not ok:
            return
        wrong, right = pending
        if wrong in SEED or wrong in self.learned:
            return
        key = f"{wrong}>{right}"
        self.counts[key] = self.counts.get(key, 0) + 1
        if self.counts[key] >= LEARN_AFTER:
            self.learned[wrong] = right
        if self._on_change is not None:
            self._on_change()

    def status(self) -> dict[str, object]:
        """Return what the status service shows."""
        return {
            "repairs": self.repairs,
            "seed": len(SEED),
            "learned": dict(self.learned),
        }
