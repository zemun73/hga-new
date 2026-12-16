"""
Lights the person asked to keep on when they say "Laku noć".

A rule is an ordinary memory (``hga_memory`` action ``remember``) tagged
``night:keep`` plus one ``entity:<entity_id>`` tag per light it covers, for
example::

    kind: preference
    text: Ne gasi lampu u spavaćoj sobi kad kažem laku noć
    tags: [night:keep, entity:light.spavaca_lampa]

The rule is read from the tags, never guessed from the sentence, so the
command cannot switch off something it was told to leave alone, and a rule it
cannot map to an entity is simply not applied (the caller says so).
"""

from __future__ import annotations

from typing import Any

KEEP_TAG = "night:keep"
ENTITY_PREFIX = "entity:"


def keep_on_entities(items: list[Any]) -> set[str]:
    """Return the entity ids that ``items`` (memories) say to leave on."""
    kept: set[str] = set()
    for item in items:
        tags = {str(tag).lower() for tag in getattr(item, "tags", None) or []}
        if KEEP_TAG not in tags:
            continue
        kept.update(
            tag[len(ENTITY_PREFIX) :]
            for tag in tags
            if tag.startswith(ENTITY_PREFIX) and len(tag) > len(ENTITY_PREFIX)
        )
    return kept
