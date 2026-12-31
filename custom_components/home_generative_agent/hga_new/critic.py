"""
A second model checks the first one's decision before it is carried out.

The proposer's answer was valid JSON within the device limits, but that does
not make it sensible (a heater set to the room's own temperature does nothing).
A different model gets the same facts and the decision and says whether it makes
sense. A "no" drops the decision (the fixed rules decide instead) and counts
against the proposer in the router's grades; a "yes" counts for it. When no
other model answers, the decision stands (the hard limits in code still apply).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from .climate_brain import parse_json_object
from .model_router import NoModelAvailableError, ProviderError
from .model_router.router import TaskProfile

_LOGGER = logging.getLogger(__name__)

SYSTEM = (
    "Ti si proveravač odluka kućnog asistenta. Dobijaš činjenice i odluku koju "
    "je predložio drugi model. Reci da li odluka ima logičnog smisla za te "
    "činjenice. Primeri loših odluka: grejanje zadato na temperaturu koja je "
    "jednaka ili niža od sobne kad je soba hladna; gašenje prečišćivača kad je "
    "vazduh loš; pojačavanje kad je sve u redu. Ne ocenjuješ stil, samo logiku. "
    'Vrati SAMO JSON: {"ok": true|false, "why": "jedna kratka rečenica"}'
)


async def critique(
    router: Any,
    *,
    facts: str,
    decision: str,
    proposer: str,
    timeout: float = 25.0,  # noqa: ASYNC109
) -> tuple[bool | None, str]:
    """Return (verdict, why); ``None`` when no other model could check."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": (
                f"ČINJENICE:\n{facts}\n\nODLUKA:\n{decision}\n\n"
                "Odgovori ODMAH samo JSON objektom."
            ),
        },
    ]
    for profile in (TaskProfile.FAST, TaskProfile.PLAN):
        try:
            routed = await asyncio.wait_for(
                router.complete(
                    profile,
                    messages,
                    max_tokens=1500,
                    avoid=frozenset({proposer}),
                    accept=lambda text: parse_json_object(text) is not None,
                ),
                timeout,
            )
        except (TimeoutError, NoModelAvailableError, ProviderError):
            continue
        raw = parse_json_object(routed.result.text or "")
        ok = raw.get("ok") if raw else None
        if isinstance(ok, bool):
            return ok, str((raw or {}).get("why", ""))[:200]
    return None, ""
