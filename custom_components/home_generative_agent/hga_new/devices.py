"""
The home's entity ids, replaceable without editing code.

Every device and helper this package names is written as
``dev("light.lampa1")``. The id in the code is the default. To point the code at
another entity (a replaced lamp, a renamed sensor), add it to
``<config>/hga_devices.json`` and restart Home Assistant::

    {"light.lampa1": "light.new_lamp"}

The file lives outside ``custom_components``, so an update does not overwrite it.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

LOGGER = logging.getLogger(__name__)

# <config>/custom_components/home_generative_agent/hga_new/devices.py
OVERRIDES_FILE = Path(__file__).resolve().parents[3] / "hga_devices.json"
_ENTITY_ID = re.compile(r"^([a-z_]+)\.[a-z0-9_]+$")


def load_overrides(path: Path = OVERRIDES_FILE) -> dict[str, str]:
    """Read the replacements; a missing file means none, a bad line is skipped."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as err:
        LOGGER.warning("Ignoring %s: %s", path.name, err)
        return {}
    if not isinstance(raw, dict):
        LOGGER.warning("Ignoring %s: it must hold one JSON object", path.name)
        return {}
    out: dict[str, str] = {}
    for old, new in raw.items():
        was = _ENTITY_ID.match(str(old))
        now = _ENTITY_ID.match(str(new))
        # A lamp may only be replaced by a lamp: the code calls that domain.
        if not was or not now or was[1] != now[1]:
            LOGGER.warning("Ignoring %s entry %r: %r", path.name, old, new)
            continue
        out[str(old)] = str(new)
    return out


# Read once, at import (Home Assistant imports integrations off the event loop).
_OVERRIDES = load_overrides()


def dev(entity_id: str) -> str:
    """Return the entity to use where the code names ``entity_id``."""
    return _OVERRIDES.get(entity_id, entity_id)


def replace_in(text: str) -> str:
    """Apply the replacements to whole entity ids inside a longer text."""
    if not _OVERRIDES:
        return text
    ids = "|".join(map(re.escape, _OVERRIDES))
    # One pass, so that two lines which swap a pair of ids do what they say.
    return re.sub(
        rf"(?<![a-z0-9_])(?:{ids})(?![a-z0-9_])", lambda m: _OVERRIDES[m[0]], text
    )
