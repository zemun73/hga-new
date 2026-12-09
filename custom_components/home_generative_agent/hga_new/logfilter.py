"""
Keep PINs and alarm codes out of Home Assistant's logs.

A ``logging.Filter`` on the root logger's handlers, so it sees every record
before it is written, queued or shown in Settings > System > Logs: the
integration's own lines, the legacy agent's lines and HA's own debug output
of a service call. It rewrites the message (``redact_text``) and the
formatted traceback text; a record with nothing to hide is not touched.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .gateway.audit import redact_text

if TYPE_CHECKING:
    from collections.abc import Callable


class SecretLogFilter(logging.Filter):
    """Hide PIN / code digits and bearer tokens in a record."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Rewrite the record in place; never drop it."""
        try:
            text = record.getMessage()
        except Exception:  # noqa: BLE001 - a broken format string is not ours to fix
            return True
        clean = redact_text(text)
        if clean != text:
            record.msg, record.args = clean, None
        if record.exc_text:
            record.exc_text = redact_text(record.exc_text)
        return True


def install_log_redaction() -> Callable[[], None]:
    """Add the filter to the root handlers once; return the function that removes it."""
    flt = SecretLogFilter()
    handlers = [
        h
        for h in logging.getLogger().handlers
        if not any(isinstance(f, SecretLogFilter) for f in h.filters)
    ]
    for handler in handlers:
        handler.addFilter(flt)

    def remove() -> None:
        for handler in handlers:
            handler.removeFilter(flt)

    return remove
