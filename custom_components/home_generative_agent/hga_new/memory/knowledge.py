"""
House knowledge: devices, rooms and how they relate, kept as semantic memory.

Facts come from two places and say which: the Home Assistant registries
(which entity is in which room) and what the user configured (which sensor
drives which device). They are stored as keyed semantic memories tagged
``house``, so they persist, can be recalled by meaning, and are replaced, not
duplicated, when the house changes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..ha_adapter import HomeAssistantAdapter  # noqa: TID252
    from .store import MemoryStore

SOURCE_REGISTRY = "Home Assistant registar prostorija"
SOURCE_CONFIG = "podešavanje korisnika (HGA NEW)"
_RELATIONS = {  # field of EnvEntities -> (target field, text)
    "pm25": ("purifier", "meri vazduh za"),
    "temperature": ("climate", "meri temperaturu za"),
    "humidity": ("humidifier", "meri vlažnost za"),
    "outdoor_temperature": ("climate", "daje spoljnu temperaturu za"),
    "purifier_owner": ("purifier", "daje HGA pravo da upravlja"),
    "purifier_lease": ("purifier", "pokazuje da korisnik ručno drži"),
    "humidifier_owner": ("humidifier", "daje HGA pravo da upravlja"),
    "humidifier_lease": ("humidifier", "pokazuje da korisnik ručno drži"),
    "climate_owner": ("climate", "daje HGA pravo da upravlja"),
    "climate_lease": ("climate", "pokazuje da korisnik ručno drži"),
    "humidifier_level": ("humidifier", "bira nivo ventilatora za"),
}


class HouseKnowledge:
    """Learns and answers questions about the house."""

    def __init__(self, memory: MemoryStore) -> None:
        """Bind to the shared memory store."""
        self._m = memory

    def learn_rooms(self, ha: HomeAssistantAdapter) -> int:
        """Remember which entities are in which room; return the room count."""
        rooms = [a for a in ha.areas() if a["entities"]]
        for area in rooms:
            shown = ", ".join(area["entities"][:30])
            self._m.remember(
                "semantic",
                f"Prostorija {area['name']} sadrži: {shown}",
                source=SOURCE_REGISTRY,
                tags=["house", "room", f"room:{area['name'].lower()}"],
                data={"area": area["name"], "entities": area["entities"]},
                confidence=0.9,
                key=f"house-room-{area['area_id']}",
                skip_same=True,
            )
        return len(rooms)

    def learn_relations(self, env: dict[str, str | None]) -> int:
        """Remember which configured entity relates to which; return the count."""
        n = 0
        for src_field, (dst_field, verb) in _RELATIONS.items():
            src, dst = env.get(src_field), env.get(dst_field)
            if not src or not dst:
                continue
            self._m.remember(
                "semantic",
                f"{src} {verb} {dst}",
                source=SOURCE_CONFIG,
                tags=["house", "relation", f"entity:{src}", f"entity:{dst}"],
                data={"from": src, "to": dst, "role": src_field},
                confidence=1.0,
                key=f"house-rel-{src_field}",
                skip_same=True,
            )
            n += 1
        return n

    def room_of(self, entity_id: str) -> str | None:
        """Return the room an entity is in, if known."""
        for m in self._m.recall_quiet("", tags=["house", "room"], limit=200):
            if entity_id in m.data.get("entities", []):
                return str(m.data["area"])
        return None

    def entities_in(self, room: str) -> list[str]:
        """Return the entities of a room (case-insensitive name)."""
        for m in self._m.recall_quiet(
            "", tags=["house", f"room:{room.lower()}"], limit=5
        ):
            return list(m.data.get("entities", []))
        return []

    def related(self, entity_id: str) -> list[dict[str, Any]]:
        """Return the relations an entity takes part in."""
        return [
            {"from": m.data["from"], "to": m.data["to"], "role": m.data["role"]}
            for m in self._m.recall_quiet(
                "", tags=["house", "relation", f"entity:{entity_id}"], limit=50
            )
        ]
