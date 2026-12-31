"""
Notes from the memory archive for a language model (off by default).

Only history questions get any. Only records that left the active set because
of the size limit or age are used: a replaced or forgotten record is out of
date or withdrawn, so it never reaches a model. The notes are information, not
instructions, and grant no permission: the Gateway and the confirmation of a
proposal stay as they are.

No Home Assistant imports. ``past_notes`` does blocking file I/O.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from functools import lru_cache
from typing import TYPE_CHECKING

from ..gateway.audit import redact_text  # noqa: TID252
from .rag import route
from .semantic import fold

if TYPE_CHECKING:
    from .store import MemoryStore

MAX_NOTES = 3
MAX_NOTE_CHARS = 140
_INTENTS = {"history", "experience"}
_USABLE = {"limit", "decay"}
_STEM = 4  # joins Serbian endings: klima, klimom; zvono, zvona
# 'kada je bio ...' asks about the past even when it names a sensor or device.
_WHEN_WAS = re.compile(r"\bkad(a)?\b.*\b(bio|bila|bilo|bili)\b")
# 'kada se pojačalo nije uključilo': a question that opens with 'kada' and has
# both a helper word and a past participle. 'kada dođem upali ...' has neither.
_WHEN_OPENS = re.compile(r"^\W*(?:a |i )?kad(?:a)?\b")
# 'zašto' alone says nothing about when: 'zašto je nebo plavo' is no history.
_WHY = re.compile(r"\b(?:zasto|why)\b")
_HELPER = re.compile(r"\b(?:je|nije|se|sam|nisam|smo|nismo|su|nisu|si|nisi)\b")
_PARTICIPLE = re.compile(r"\b(?!pojacal)\w{2,}(?:ao|io|eo|uo|[aei]l[aoi])\b")
_MIN_WORD = 4
_DAYS_AGO = {"juce": 1, "yesterday": 1, "prekjuce": 2}
# Question words that say nothing about the subject of a record.
_QUESTION_WORDS = """
kada zasto sta koji koja koje kako gde koliko juce prekjuce prosli prosle
ranije nekad secas seti sjecas pamtis zapamtio radio uradio radila desilo
bilo bila opet ponovo put puta istoriji istorija problem jesam jesmo jesi
when what why yesterday before last remember history again
"""
_STOP = frozenset(_QUESTION_WORDS.split())


@lru_cache(maxsize=100_000)  # archived texts do not change
def _stems(text: str) -> frozenset[str]:
    return frozenset(
        w[:_STEM]
        for w in re.findall(r"\w+", fold(text))
        if len(w) >= _MIN_WORD and w not in _STOP
    )


def _local_day(created: str) -> str:
    try:
        return datetime.fromisoformat(created).astimezone().date().isoformat()
    except ValueError:
        return created[:10]


def is_history(question: str) -> bool:
    """Return whether the question is about the past."""
    plain = fold(question)
    if _WHEN_WAS.search(plain) or (
        (_WHEN_OPENS.search(plain) or _WHY.search(plain))
        and _HELPER.search(plain)
        and _PARTICIPLE.search(plain)
    ):
        return True
    return route(_WHY.sub(" ", plain).strip()).intent in _INTENTS


# 'kada si upalio lampu' tells what was done; 'upali lampu' asks for it.
_DID = re.compile(
    r"\b(?:po)?(?:ugasi|gasi|iskljuci|upali|pali|ukljuci|osvetli|pojaca|poveca|"
    r"smanji|zatamni|prigusi|utisa|stisa|pauzira|zaustavi|stopira)(?:o|l[aoie])\b"
)
_DO = re.compile(
    r"\b(?:ugasi|iskljuci|upali|ukljuci|osvetli|pojacaj|povecaj|smanji|zatamni|"
    r"prigusi|utisaj|stisaj|pauziraj|zaustavi|stopiraj)(?:te)?\b"
)


def tells_past(text: str) -> bool:
    """Return whether the sentence is about what was done, and asks for nothing."""
    plain = fold(text)
    return bool(_DID.search(plain)) and not _DO.search(plain) and is_history(text)


def past_notes(
    memory: MemoryStore | None, question: str, *, now: datetime | None = None
) -> list[str]:
    """Return at most ``MAX_NOTES`` dated lines that match a history question."""
    if memory is None or memory.archive is None:
        return []
    if not is_history(question):
        return []
    want = _stems(question)
    words = set(re.findall(r"\w+", fold(question)))
    ago = next((n for w, n in _DAYS_AGO.items() if w in words), None)
    day = None
    if ago is not None:
        day = ((now or datetime.now().astimezone()) - timedelta(days=ago)).date()
    if not want and day is None:
        return []
    found = []
    for item in memory.search_archive("", limit=10**9):
        if item["archive_reason"] not in _USABLE:
            continue
        created = str(item.get("created", ""))
        if day is not None and _local_day(created) != day.isoformat():
            continue
        tags = " ".join(map(str, item.get("tags") or []))
        hits = len(want & _stems(f"{item.get('text', '')} {tags}"))
        if want and not hits:
            continue
        found.append((hits, created, str(item.get("text", ""))))
    found.sort(reverse=True)
    notes: list[str] = []
    seen: set[str] = set()
    for _hits, created, text in found:
        line = " ".join(redact_text(text).split())
        if fold(line) in seen:
            continue
        seen.add(fold(line))
        notes.append(f"{_local_day(created)}: {line[:MAX_NOTE_CHARS]}")
        if len(notes) == MAX_NOTES:
            break
    return notes
