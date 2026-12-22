"""
Let Nano say what it would do with the lamps, beside the rules. It switches nothing.

Every minute the light engines leave the situation they just judged. When that
changes, Nano is asked and its answer is written next to the rule's, so the two
can be compared before Nano is ever given control.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from homeassistant.helpers.storage import Store

from .act import LEVELS, allowed, decode, encode

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable
    from datetime import datetime

    from homeassistant.core import HomeAssistant

LOGGER = logging.getLogger(__name__)
STORAGE_KEY = "home_generative_agent.hga_new_nano_lights"
JOURNAL_MAX = 300


def time_word(hour: int, *, sun_up: bool) -> str:
    """Name the time of day the way the model learned it."""
    if hour >= 23 or hour < 6:  # noqa: PLR2004
        return "night"
    if hour < 10:  # noqa: PLR2004
        return "morning"
    return "day" if sun_up else "evening"


def lux_word(lux: float, dark: float, bright: float) -> str:
    """Judge the light by the thresholds HGA uses (and has learned) for the room."""
    if lux < dark:
        return "dark"
    return "bright" if lux > bright else "dim"


def level(percent: float) -> int:
    """Return the nearest brightness step the model knows."""
    return min(LEVELS["dim"], key=lambda step: abs(step - percent))


def rule_command(action: str, state: str) -> str:
    """Say what the rule would do to one lamp."""
    if action == "on" and state != "on":
        return "on"
    return "off" if action == "off" and state == "on" else "keep"


class NanoShadow:
    """Compare Nano with the light rules and keep a journal."""

    def __init__(
        self,
        hass: HomeAssistant,
        ask: Callable[[str], Awaitable[str]],
        engines: Callable[[], Iterable[Any]],
    ) -> None:
        """``engines`` returns the light engines that are running."""
        self._ask = ask
        self._engines = engines
        self._store: Store = Store(hass, 1, STORAGE_KEY)
        self._seen: dict[str, str] = {}
        self._busy = False
        self.journal: list[dict[str, Any]] = []
        self.counts = {"agree": 0, "differ": 0, "no_answer": 0}

    async def async_load(self) -> None:
        """Load the journal."""
        data = await self._store.async_load()
        if isinstance(data, dict):
            self.journal = list(data.get("journal") or [])
            self.counts.update(data.get("counts") or {})

    async def check(self, now: datetime) -> int:
        """Ask about what changed since last time. Returns how many."""
        if self._busy:
            return 0
        self._busy = True
        asked = 0
        try:
            for engine in self._engines():
                for entity, device, rule in list(engine.situation):
                    line = encode(device)
                    if self._seen.get(entity) == f"{line}|{rule}":
                        continue
                    try:
                        text = await self._ask(line)
                    except (OSError, ValueError) as err:
                        LOGGER.debug("Nano did not answer: %s", err)
                        self.counts["no_answer"] += 1
                        return asked
                    self._seen[entity] = f"{line}|{rule}"
                    asked += 1
                    self._write(now, entity, device, rule, text)
        finally:
            self._busy = False
            if asked:
                self._store.async_delay_save(
                    lambda: {"journal": self.journal, "counts": self.counts}, 5
                )
        return asked

    def _write(
        self,
        now: datetime,
        entity: str,
        device: dict[str, Any],
        rule: str,
        text: str,
    ) -> None:
        answer = decode(text, device["kind"], device["caps"])
        if answer is None:
            self.counts["no_answer"] += 1
            return
        command, value = answer
        if not allowed(device, command):
            command, value = "keep", None
        same = ("on" if command == "set" else command) == rule
        self.counts["agree" if same else "differ"] += 1
        self.journal.append(
            {
                "at": int(now.timestamp()),
                "entity": entity,
                "line": encode(device),
                "rules": rule,
                "nano": command if value is None else f"{command} {value}",
            }
        )
        del self.journal[:-JOURNAL_MAX]


async def judge(
    ask: Callable[[str], Awaitable[str]], device: dict[str, Any], rule: str
) -> tuple[bool, int | None] | None:
    """
    Let Nano decide on what a rule proposes: (carry it out, brightness).

    Nano cannot add an action of its own here. None means it did not answer or
    said something unusable, and the rule then goes through as before.
    """
    try:
        text = await ask(encode(device))
    except (OSError, ValueError) as err:
        LOGGER.debug("Nano did not answer: %s", err)
        return None
    answer = decode(text, device["kind"], device["caps"])
    if answer is None:
        return None
    command, value = answer
    if command != rule or not allowed(device, command):
        return False, None
    return True, value
