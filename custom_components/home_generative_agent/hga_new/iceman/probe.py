# ruff: noqa: ASYNC109  # the timeout is forwarded to the client
"""
Model probe: try OpenCode models in throw-away sessions, away from production.

Each model gets one tool-less session with a tiny question whose answer is
checked (arithmetic and a JSON reply). Nothing in Home Assistant is read or
changed, the router's primary/fallback models are not touched, and a model
that is rate limited or broken only costs one failed probe.
"""

from __future__ import annotations

import json
import re
import time
from typing import TYPE_CHECKING, Any

from ..model_router.errors import ProviderError  # noqa: TID252

if TYPE_CHECKING:
    from .opencode_client import OpenCodeClient

PROBE_MAX_MODELS = 60
PROBE_TIMEOUT_S = 60.0
PROBE_PROMPT = (
    "Odgovori SAMO jednim JSON objektom, bez teksta oko njega i bez markdown "
    'oznaka, u obliku {"zbir": <broj>, "jezik": "sr"}. '
    "Zbir je rezultat sabiranja 17 + 25."
)
_JSON = re.compile(r"\{.*\}", re.DOTALL)


def judge(text: str) -> dict[str, Any]:
    """Return whether ``text`` is the expected JSON answer."""
    match = _JSON.search(text or "")
    if match is None:
        return {"json": False, "correct": False}
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return {"json": False, "correct": False}
    ok = isinstance(data, dict) and data.get("zbir") == 42  # noqa: PLR2004
    return {"json": True, "correct": bool(ok)}


async def probe_models(
    client: OpenCodeClient, models: list[str], *, timeout: float = PROBE_TIMEOUT_S
) -> list[dict[str, Any]]:
    """Probe each model once, one after the other, and report how it did."""
    out: list[dict[str, Any]] = []
    for model in models:
        started = time.monotonic()
        row: dict[str, Any] = {"model": model}
        try:
            res = await client.chat(
                model,
                [{"role": "user", "content": PROBE_PROMPT}],
                timeout=timeout,
            )
        except ProviderError as err:
            row.update(
                status="rate_limited"
                if type(err).__name__ == "RateLimitedError"
                else "error",
                error=str(err)[:160],
            )
        except Exception as err:  # noqa: BLE001 - one bad model must not stop the rest
            row.update(status="error", error=f"{type(err).__name__}: {err}"[:160])
        else:
            verdict = judge(res.text)
            row.update(
                status="ok" if verdict["correct"] else "bad_answer",
                answer=(res.text or "")[:120],
                **verdict,
            )
        row["seconds"] = round(time.monotonic() - started, 1)
        out.append(row)
    return out
