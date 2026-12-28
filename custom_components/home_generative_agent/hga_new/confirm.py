"""
Yes or no in Telegram: a proposal waits for your answer, then goes through the Gateway.

An agent that only *proposes* (the situation agent) hands over the one step it
would take. This keeps that step for ten minutes. Your "da" runs it through the
Tool Gateway with the proposing agent's own identity, so every rule still
applies (protected lights, permission level, budget, verification); your "ne",
or ten minutes of silence, drops it. One proposal waits at a time, and a
proposal is used once. Nothing here is a permission to do anything else.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import TYPE_CHECKING, Any, cast

from .grounding import Grounding
from .music.models import fold
from .types import AgentIdentity, PermissionLevel, ToolCall, new_task_id

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .runtime import HgaNewRuntime

TTL_S = 600.0
ASK = "Da li da to uradim? Odgovori da ili ne."
YES = frozenset(
    {"da", "moze", "ok", "vazi", "u redu", "aha", "yes", "uradi", "uradi to"}
)
NO = frozenset({"ne", "nemoj", "ne treba", "odustani", "no", "stani"})
IDENTITY = AgentIdentity("situation", PermissionLevel.CONTROLLED_EXECUTION)


def digest_of(proposal: dict[str, Any]) -> str:
    """Return a short hash of exactly what a "da" would run."""
    body = json.dumps(
        [
            proposal.get("domain"),
            proposal.get("service"),
            sorted(proposal.get("entity_ids") or []),
            proposal.get("data") or {},
        ],
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(body.encode()).hexdigest()[:12]


class Confirmations:
    """The one proposal that waits for a "da" or a "ne"."""

    def __init__(
        self,
        runtime: HgaNewRuntime,
        clock: Any = time.monotonic,
        hass: HomeAssistant | None = None,
    ) -> None:
        """Bind to the runtime; ``clock`` is replaceable for tests."""
        self._rt = runtime
        self._hass = hass
        self._clock = clock
        self.grounding = Grounding(getattr(runtime, "memory", None))
        self._pending: dict[str, Any] | None = None
        self._at = 0.0
        self.decided: dict[str, int] = {"yes": 0, "no": 0, "expired": 0}
        self._fresh = False

    def add(self, proposal: dict[str, Any]) -> None:
        """Keep a proposal; it replaces an older one that nobody answered."""
        if "reask" not in proposal:
            proposal = {**proposal, "digest": digest_of(proposal)}
        self._pending = proposal
        self._at = self._clock()
        self._fresh = True
        self._rt.audit.record(
            "confirm_proposed",
            agent=proposal.get("agent"),
            summary=str(proposal.get("summary"))[:120],
        )

    def take_fresh(self) -> bool:
        """Return True once for a proposal just added (it gets buttons)."""
        fresh, self._fresh = self._fresh and self._pending is not None, False
        return fresh

    def waiting(self) -> bool:
        """Return whether a proposal is still waiting (and drop a stale one)."""
        if self._pending is None:
            return False
        if self._clock() - self._at > TTL_S:
            self._pending = None
            self.decided["expired"] += 1
            self._rt.audit.record("confirm_expired")
            return False
        return True

    def answer_of(self, text: str) -> str | None:
        """Return ``yes``/``no`` when the sentence answers a waiting proposal."""
        if not self.waiting():
            return None
        word = fold(text)
        if word in YES:
            return "yes"
        if word in NO:
            return "no"
        return None

    def _refusal(self, proposal: dict[str, Any], answer: str) -> str | None:
        """Return why a yes must not run this step, or None."""
        if proposal.get("digest") != digest_of(proposal):
            self._rt.audit.record("confirm_tampered")
            return "Predlog se promenio dok je čekao, pa ga ne izvršavam."
        if answer == "yes" and not self._allowed(proposal):
            self._rt.audit.record(
                "confirm_refused", summary=str(proposal["summary"])[:120]
            )
            return "Taj korak ne smem da izvršim."
        return None

    def _allowed(self, proposal: dict[str, Any]) -> bool:
        """Return whether a yes may run this step (defence in depth)."""
        if proposal["domain"] != "media_player":
            return True  # lights, fans, humidifiers: the Gateway checks them
        if proposal["service"] != "turn_off":
            return False
        if self._hass is None:
            return False
        for eid in proposal["entity_ids"]:
            st = self._hass.states.get(eid)
            if st is None or st.attributes.get("device_class") != "tv":
                return False
        return True

    async def _reask(self, proposal: dict[str, Any], answer: str) -> str:
        if answer != "yes":
            return "U redu, ne diram ništa."
        orch = cast("Any", self._rt.orchestrator)
        reply = await orch.handle_request(proposal["reask"], source="telegram")
        out = reply.text or "Nemam odgovor."
        nested = (reply.data or {}).get("proposal")
        if nested:
            self.add(nested)
            out = f"{out.replace(' Nisam ništa pokrenuo.', '')} {ASK}"
        return out

    async def decide(self, answer: str) -> str:
        """Run (yes) or drop (no) the waiting proposal; return what to say."""
        proposal, self._pending = self._pending, None
        if proposal is None:
            return "Nema ničega što čeka odgovor."
        if "reask" in proposal:  # a guessed sentence: answer it on yes
            return await self._reask(proposal, answer)
        if (stop := self._refusal(proposal, answer)) is not None:
            return stop
        self.grounding.tally(str(proposal["summary"]), yes=answer == "yes")
        if answer != "yes":
            self.decided["no"] += 1
            self._rt.audit.record("confirm_no", summary=str(proposal["summary"])[:120])
            return "U redu, ne diram ništa."
        self.decided["yes"] += 1
        call = ToolCall(
            proposal["domain"],
            proposal["service"],
            list(proposal["entity_ids"]),
            dict(proposal.get("data") or {}),
            task_id=new_task_id(),
            reason="telegram: potvrđeno sa da",
            origin="telegram-confirm",
        )
        res = await self._rt.gateway.async_execute(IDENTITY, call)
        self._rt.audit.record(
            "confirm_yes", summary=str(proposal["summary"])[:120], ok=res.ok
        )
        if res.ok:
            return f"Gotovo: {proposal['summary']}."
        return f"Nije uspelo ({res.outcome.value}). {str(res.detail)[:120]}"
