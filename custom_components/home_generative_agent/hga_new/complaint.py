"""
A bare complaint ("nisi", "nije to") is not a command.

It says the last answer was wrong, not what to do instead. A model that got
only "nisi" switched off every lamp in two rooms (2026-12-28), so such a
sentence is answered with a question and nothing is touched.
"""

from __future__ import annotations

import re

from .memory.semantic import fold

REPLY = "Izvini. Ništa nisam menjao. Šta tačno da uradim?"

_COMPLAINT = re.compile(
    r"(ma |pa |ne |ali )*"
    r"(nisi( to)?( uradio| uradila)?( to| nista)?"
    r"|nije( to)?( to| tako| dobro| tacno| uradjeno)?"
    r"|nista (se )?nije (desilo|promenilo|uradjeno)"
    r"|nisi me (razumeo|razumela|cuo|cula)"
    r"|pogresno|pogresio si|pogresila si|ne valja)"
)


def is_bare_complaint(text: str) -> bool:
    """Return whether the whole sentence only says that something went wrong."""
    words = " ".join(re.sub(r"[^\w\s]", " ", fold(text)).split())
    return bool(_COMPLAINT.fullmatch(words))
