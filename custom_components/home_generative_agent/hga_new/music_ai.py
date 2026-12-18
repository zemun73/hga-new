"""
Music search words from an AI model.

For a request by mood, genre, era or occasion ("nešto za večeru", "mirno
uveče") the fixed tables give a few search phrases. The model adds up to two
better ones for the moment (hour, what was played, the request). They are only
extra searches in Music Assistant: what plays is still picked from real search
results, never from the model's words.
"""

from __future__ import annotations

from typing import Any

from .climate_brain import ask_json, parse_json_object

SYSTEM = (
    "Pomažeš da se nađe muzika. Dobijaš zahtev (raspoloženje, žanr, prilika), "
    "sat i šta se do sada slušalo. Predloži najviše 2 kratke fraze za pretragu "
    "plejlista (2-4 reči, na engleskom ili srpskom, npr. 'sunday jazz brunch'). "
    'Vrati SAMO JSON: {"search": ["...", "..."]}'
)


async def suggest_terms(router: Any, intent: Any, session: Any) -> list[str]:
    """Return up to two search phrases from the model (empty on any problem)."""
    from homeassistant.util import dt as dt_util  # noqa: PLC0415

    ask = ", ".join(
        f"{k}={v}"
        for k, v in intent.as_dict().items()
        if k not in {"text", "language"} and v
    )
    played = getattr(session, "artist", None) or "ništa"
    messages = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": (
                f"Zahtev: {ask}. Sat: {dt_util.now():%H:%M}. Poslednji izvođač: "
                f"{played}.\nOdgovori ODMAH samo JSON."
            ),
        },
    ]
    routed, _err = await ask_json(router, messages, 12.0)
    raw = parse_json_object(routed.result.text or "") if routed else None
    words = raw.get("search") if raw else None
    if not isinstance(words, list):
        return []
    return [w.strip()[:40] for w in words if isinstance(w, str) and w.strip()][:2]
