"""
Nano leads: for a limited time its answer outranks the house rules.

It leads only while the area's switch is on and the time in ``UNTIL`` has not
passed, so it ends by itself. What the rules can never give away stays with the
caller (manual holds, away, night quiet, the 24 °C cut-off).
"""

from __future__ import annotations

import logging
from collections import deque
from typing import TYPE_CHECKING, Any

from homeassistant.util import dt as dt_util

from ..devices import dev  # noqa: TID252
from .act import allowed, decode, encode

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from homeassistant.core import HomeAssistant

LOGGER = logging.getLogger(__name__)

UNTIL = dev("input_datetime.hga_nano_jaci_do")
AIR_SWITCH = dev("input_boolean.hga_nano_vodi_klimu_i_vazduh")
LIGHT_SWITCH = dev("input_boolean.hga_nano_vodi_lampe")
KEEP = 30  # entries shown by the sensor; the recorder keeps the history


def leads(hass: HomeAssistant, switch: str, now: float) -> bool:
    """Return whether Nano outranks the rules of this area at ``now``."""
    on = hass.states.get(switch)
    until = hass.states.get(UNTIL)
    if on is None or on.state != "on" or until is None:
        return False
    end = until.attributes.get("timestamp")
    return isinstance(end, int | float) and now < end


async def answer(
    ask: Callable[[str], Awaitable[str]], device: dict[str, Any]
) -> tuple[str, int | None] | None:
    """Return Nano's (command, level); None means the rules decide."""
    try:
        text = await ask(encode(device))
    except (OSError, ValueError) as err:
        LOGGER.debug("Nano did not answer: %s", err)
        return None
    parsed = decode(text, device["kind"], device["caps"])
    if parsed is None or not allowed(device, parsed[0]):
        return None
    return parsed


class LeadLog:
    """What Nano did against (or instead of) the rules, newest last."""

    def __init__(self) -> None:
        """Start empty."""
        self.entries: deque[dict[str, Any]] = deque(maxlen=KEEP)
        self._last: dict[str, tuple[str, str]] = {}
        # hears each decision (entity, line, command): the corrections journal
        self.watch: Callable[[str, str, str], None] | None = None

    def add(
        self, entity: str, nano: str, result: str, device: dict[str, Any] | None = None
    ) -> None:
        """Add one entry, once per change for each device, with what Nano saw."""
        if self.watch is not None and device:
            self.watch(entity, encode(device), nano)
        if self._last.get(entity) == (nano, result):
            return
        self._last[entity] = (nano, result)
        self.entries.append(
            {
                "at": dt_util.now().strftime("%d.%m. %H:%M"),
                "entity": entity,
                "nano": nano,
                "result": result,
                "saw": encode(device) if device else None,
            }
        )
