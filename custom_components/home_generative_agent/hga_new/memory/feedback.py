"""
Feedback from the user: a change made right after the brain acted is a correction.

When the brain changes a device and, soon after, somebody else changes it back
(or elsewhere), that is the clearest signal there is that the decision was not
wanted. This module only *observes*: it notes the correction as an episodic
memory and as an audit record, so ``hga_quality`` can show how often the user
agrees. Nothing here changes any behaviour or sends any command.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    from .store import MemoryStore

WINDOW_S = 900.0  # a change this soon after the brain's own is a reaction to it
OWN_EFFECT_S = 8.0  # state changes this soon after the brain's call are its own
FORGET_S = 3600.0
_BY_ITSELF = {"idle", "buffering"}  # a player gets here between songs
DOMAINS = ("light", "switch", "climate", "fan", "humidifier", "media_player", "cover")


class FeedbackWatcher:
    """Turn "the user undid what the brain did" into a recorded correction."""

    def __init__(
        self,
        memory: MemoryStore,
        record: Callable[..., Any],
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Bind to the memory, an audit ``record`` function and a clock."""
        self._memory = memory
        self._record = record
        self._clock = clock
        self._acted: dict[
            str, tuple[float, str, str]
        ] = {}  # entity -> when, agent, tool
        self._counted: set[tuple[str, float]] = set()
        self.stats = {"corrections": 0, "watched": 0}  # since restart

    def on_audit(self, rec: dict[str, Any]) -> None:
        """Remember which entities the brain just changed (audit listener)."""
        if rec.get("event") not in ("verified", "executed"):
            return
        now = self._clock()
        for eid in rec.get("entities") or []:
            if str(eid).split(".", 1)[0] in DOMAINS:
                self._acted[str(eid)] = (
                    now,
                    str(rec.get("agent") or "?"),
                    str(rec.get("tool") or "?"),
                )
                self.stats["watched"] += 1
        for eid, (ts, _a, _t) in list(self._acted.items()):
            if now - ts > FORGET_S:
                del self._acted[eid]

    def on_own_call(self, entities: list[str]) -> None:
        """
        Forget the last action on what the brain is about to change again.

        The change arrives before the call is recorded, so without this the
        brain's next step (off now, on later) counted as the user's correction.
        """
        for eid in entities:
            self._acted.pop(eid, None)

    def on_state(
        self,
        entity_id: str,
        old: str | None,
        new: str | None,
        *,
        automated: bool = False,
    ) -> bool:
        """
        Note a correction if this change follows the brain's own; return it.

        ``automated``: an automation made the change, so it is no correction.
        """
        if automated or (entity_id.startswith("media_player.") and new in _BY_ITSELF):
            return False
        acted = self._acted.get(entity_id)
        if acted is None or old is None or new is None or old == new:
            return False
        if "unavailable" in (old, new) or "unknown" in (old, new):
            return False  # a device coming back is not the user
        ts, agent, tool = acted
        age = self._clock() - ts
        if age < OWN_EFFECT_S or age > WINDOW_S:
            return False
        key = (entity_id, ts)
        if key in self._counted:
            return False  # one correction per brain action
        self._counted.add(key)
        if len(self._counted) > 500:  # noqa: PLR2004
            self._counted.clear()
        self.stats["corrections"] += 1
        minutes = round(age / 60, 1)
        self._record(
            "user_correction",
            agent=agent,
            tool=tool,
            entity=entity_id,
            changed_to=new,
            minutes_after=minutes,
        )
        self._memory.remember(
            "episodic",
            f"{entity_id}: korisnik je promenio na '{new}' {minutes:g} min posle "
            f"akcije agenta {agent} ({tool})",
            source="posmatrano: ispravka korisnika",
            tags=[
                "feedback",
                "feedback:correction",
                f"agent:{agent}",
                f"entity:{entity_id}",
            ],
            data={"entity": entity_id, "agent": agent, "tool": tool, "to": new},
            confidence=0.8,
        )
        return True
