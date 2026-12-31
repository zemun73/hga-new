"""
The house catalog: every light, switch, fan, climate, humidifier and player.

The brain used to know only a few lamps by name. This reads the whole house
from Home Assistant (room, name, kind of device) and lets a plain spoken
command reach any of it: "ugasi svetlo u hodniku", "upali ventilator u
spavaćoj", "pauziraj plejer u dnevnoj sobi". Nothing here switches anything on
its own: every call goes through the Tool Gateway, so its permission levels,
protected entities (the WiZ bulbs), verification and budget still apply.

Reading is cheap and a sentence is checked for a verb first, so ordinary
speech never builds the catalog. A name that fits several rooms is asked
about once, never guessed.
"""

from __future__ import annotations

import fnmatch
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .devices import dev
from .gateway.policy import DEFAULT_PROTECTED
from .lightcmd import AGENT, BUDGET_POOL, STEP, parse_percent
from .memory.past import tells_past
from .memory.semantic import fold
from .orchestrator import BrainReply
from .types import ToolCall, new_task_id

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

    from .gateway.gateway import ToolGateway

DOMAINS = ("light", "switch", "fan", "climate", "humidifier", "media_player")
CACHE_S = 60.0
AMP_PLAYER = (
    dev("media_player.cambrige_strimer")  # the amplifier is a plug: this is its volume
)
_BAD = {"unknown", "unavailable", "none", ""}
_WORD = re.compile(r"[a-z0-9]+")

# what a sentence says about the kind of device; the first word that matches
KINDS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(svetl\w*|lamp\w*|sijalic\w*|osvetlj\w*|rasvet\w*)\b"), ("light",)),
    (re.compile(r"\b(ventilator\w*|preciscivac\w*|vazduh)\b"), ("fan",)),
    (re.compile(r"\b(klim\w*|grejanj\w*|termostat\w*|radijator\w*)\b"), ("climate",)),
    (re.compile(r"\b(ovlazivac\w*)\b"), ("humidifier",)),
    (re.compile(r"\b(utikac\w*|prekidac\w*|uticnic\w*)\b"), ("switch",)),
    (
        re.compile(r"\b(plejer\w*|zvucnik\w*|strimer\w*|echo\w*|razglas\w*)\b"),
        ("media_player",),
    ),
)
# words that say what a device is, not where or which one
GENERIC = frozenset(
    (  # noqa: SIM905
        "svetlo svetla svetlu lampa lampe lampu sijalica sijalice ventilator "
        "preciscivac klima klimu ovlazivac utikac prekidac plejer zvucnik sve sva "
        "svi u na i da li je mi molim te ono to taj ta ovo"
    ).split()
)
_QUESTION = re.compile(
    r"\b(da li|dal|jel|je li|koliko|kakv\w*|zasto|sta|zar|ima li|stanje)\b"
)
_OTHER = re.compile(
    r"\b(muzik\w*|pesm\w*|radio|televizor\w*|tv|film\w*|serij\w*|scen\w*|"
    r"vrata|brav\w*|alarm\w*|laku noc|netflix|youtube)\b"
)
_OFF = re.compile(r"\b(ugasi\w*|gasi\w*|iskljuci\w*|skini)\b")
_ON = re.compile(r"\b(upali\w*|pali\w*|ukljuci\w*)\b")
# "pojačalo" is a device and "pojačao" the past: neither asks for more
_UP = re.compile(r"\b(pojaca(?!l|n|o\b)\w*|povecaj\w*|jace|svetlije|toplije)\b")
_DOWN = re.compile(
    r"\b(smanji\w*|zatamni\w*|prigusi\w*|stisaj\w*|utisaj\w*|slabije|tamnije|"
    r"hladnije)\b"
)
_PAUSE = re.compile(r"\b(pauziraj\w*|zaustavi\w*|stopiraj\w*)\b")
_PLAY = re.compile(r"\b(nastavi\w*|vrati\s+zvuk)\b")
_TEMP = re.compile(r"\b(?:na\s+)?(\d{2}(?:[.,]\d)?)\s*(?:stepen\w*|c\b|°)")
_LISTING = re.compile(
    r"\b(sta|koja|koje)\b.*\b(upaljen\w*|ukljucen\w*|radi|gori|svetli)\b"
)
# colour words -> (hue, saturation) for hs_color; white tones -> kelvin
COLORS: dict[str, tuple[float, float]] = {
    "crven": (0, 100),
    "narandzast": (30, 100),
    "zut": (55, 100),
    "zelen": (120, 100),
    "tirkiz": (180, 100),
    "plav": (240, 100),
    "ljubicast": (280, 100),
    "roze": (320, 70),
    "pink": (320, 70),
}
WHITES: dict[str, int] = {"toplo": 2700, "neutralno": 4000, "hladno": 5500}
_COLOR = re.compile(
    r"\b("
    + "|".join(COLORS)
    + r")\w*|\b(roze|pink|toplo\w*|neutraln\w*|hladn\w*\s+bel\w*)\b"
)
_AREA_ALL = re.compile(r"\b(sva|svi|sve|svako)\b")


@dataclass(frozen=True)
class Item:
    """One device the brain may be asked to switch."""

    entity_id: str
    domain: str
    name: str
    area: str
    name_words: tuple[str, ...]
    area_words: tuple[str, ...]


_NUMBER_WORDS = {
    "jedan": "1",
    "jedna": "1",
    "dva": "2",
    "dve": "2",
    "tri": "3",
    "cetiri": "4",
    "pet": "5",
    "sest": "6",
    "sedam": "7",
    "osam": "8",
    "devet": "9",
    "deset": "10",
}
_PART = re.compile(r"[a-z]+|\d+")


def words(text: str) -> list[str]:
    """
    Return the folded words of a text, a number as digits.

    "Lampa tri" and a lamp called "Lampa 3" (or "lampa3") are then the same
    words; before, "lampa tri" matched the lamps "Lampa1" and "Lampa2" by their
    first letters and never the third one.
    """
    out: list[str] = []
    for word in _WORD.findall(fold(text)):
        out.extend(_NUMBER_WORDS.get(part) or part for part in _PART.findall(word))
    return out


def same_word(a: str, b: str) -> bool:
    """Return whether two folded words are one word in different Serbian cases."""
    if a == b:
        return True
    if len(a) <= 4 or len(b) <= 4:  # noqa: PLR2004
        return False
    common = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        common += 1
    return common >= 4 and common >= min(len(a), len(b)) - 2  # noqa: PLR2004


# lamps that are only a device's indicator or display, not a light of the house
_NOISE = re.compile(r"indicator|screen|status ring|\bled\b|backlight|display")


def _protected(entity_id: str) -> bool:
    return any(fnmatch.fnmatchcase(entity_id, p) for p in DEFAULT_PROTECTED)


class EntityCatalog:
    """The devices of the house with their rooms, read from Home Assistant."""

    def __init__(
        self,
        hass: HomeAssistant,
        areas: Callable[[], list[dict[str, Any]]],
    ) -> None:
        """Keep the handles; ``areas`` returns [{"name", "entities"}]."""
        self._hass = hass
        self._areas = areas
        self._items: list[Item] = []
        self._at = 0.0

    def items(self, *, fresh: bool = False) -> list[Item]:
        """Return the devices, read again when older than a minute."""
        now = time.monotonic()
        if fresh or not self._items or now - self._at > CACHE_S:
            self._items = self._build()
            self._at = now
        return self._items

    def _build(self) -> list[Item]:
        room: dict[str, str] = {}
        for area in self._areas():
            for eid in area["entities"]:
                room.setdefault(eid, str(area["name"]))
        out: list[Item] = []
        # a relay shown as a light and as a switch is one device: keep the light
        lights = {
            s.entity_id.split(".", 1)[1] for s in self._hass.states.async_all("light")
        }
        for domain in DOMAINS:
            for st in self._hass.states.async_all(domain):
                eid = st.entity_id
                if _protected(eid) or st.attributes.get("device_class") == "tv":
                    continue  # the television has its own agent
                if domain == "switch" and eid.split(".", 1)[1] in lights:
                    continue
                name = str(st.attributes.get("friendly_name") or eid)
                if domain == "light" and _NOISE.search(name.lower()):
                    continue
                area = room.get(eid, "")
                out.append(
                    Item(
                        eid,
                        domain,
                        name,
                        area,
                        tuple(words(name)),
                        tuple(words(area)),
                    )
                )
        return out

    def status(self) -> dict[str, Any]:
        """Return what the status service shows."""
        items = self.items()
        by_domain: dict[str, int] = {}
        for i in items:
            by_domain[i.domain] = by_domain.get(i.domain, 0) + 1
        return {
            "devices": len(items),
            "in_a_room": sum(1 for i in items if i.area),
            "by_domain": by_domain,
        }

    def resolve(self, text: str) -> tuple[list[Item], list[Item]]:
        """
        Return (devices named, devices tied for it) for a sentence.

        The second list is not empty only when the sentence fits devices in
        several rooms equally and says nothing that picks one.
        """
        t = fold(text)
        heard = [w for w in words(t) if len(w) > 1 or w.isdigit()]
        kinds: set[str] = set()
        for pattern, domains in KINDS:
            if pattern.search(t):
                kinds.update(domains)
        scored: list[tuple[int, int, bool, Item]] = []
        for item in self.items():
            if kinds and item.domain not in kinds:
                continue
            area_hits = sum(
                1 for w in item.area_words if any(same_word(w, h) for h in heard)
            )
            named = [w for w in item.name_words if w not in GENERIC]
            # a room's own words in the device name (e.g. "Kuhinja 1") are the room
            own = [w for w in named if w not in item.area_words]
            hits = sum(1 for w in own if any(same_word(w, h) for h in heard))
            whole = bool(own) and (hits == len(own) or (hits >= 1 and bool(kinds)))
            if area_hits or hits:
                scored.append((area_hits, hits, whole, item))
        if not scored:
            return self._all_of_a_kind(t), []
        # a device called by its own name ("ormar", "akvarijum")
        called = [s for s in scored if s[2] and s[1]]
        if called:
            best = max(s[1] for s in called)
            picked = [s[3] for s in called if s[1] == best]
            rooms = {i.area for i in picked}
            if len(rooms) > 1 and not any(s[0] for s in called):
                return [], picked  # same name in several rooms: ask
            return (
                [i for s in called if s[1] == best for i in [s[3]] if s[0]] or picked
            ), []
        # a room, and a kind of device (or all of them)
        in_room = [s for s in scored if s[0]]
        if in_room and (kinds or _AREA_ALL.search(t)):
            top = max(s[0] for s in in_room)
            return [s[3] for s in in_room if s[0] == top], []
        return self._all_of_a_kind(t), []

    def _all_of_a_kind(self, t: str) -> list[Item]:
        """Return every lamp for "sve lampe" / "sva svetla" with no room named."""
        if not _AREA_ALL.search(t):
            return []
        stem = next((m for m in ("lamp", "svetl", "sijalic") if m in t), None)
        if stem is None:
            return []
        return [
            i
            for i in self.items()
            if i.domain == "light" and any(w.startswith(stem) for w in i.name_words)
        ]

    def on_in(self, text: str) -> tuple[str, list[Item]] | None:
        """Return (room, devices that are on) for "šta je upaljeno u X"."""
        heard = [w for w in words(fold(text)) if len(w) > 1 or w.isdigit()]
        rooms: dict[str, list[Item]] = {}
        for item in self.items():
            if item.area and any(
                same_word(w, h) for w in item.area_words for h in heard
            ):
                rooms.setdefault(item.area, []).append(item)
        if len(rooms) != 1:
            return None
        room, items = next(iter(rooms.items()))
        lit = []
        for i in items:
            st = self._hass.states.get(i.entity_id)
            if st is not None and st.state in {"on", "playing", "heat", "cool", "auto"}:
                lit.append(i)
        return room, lit


def verb_of(text: str) -> str | None:
    """Return the kind of request in a sentence, or None when it is not one."""
    t = fold(text)
    if _QUESTION.search(t) or _OTHER.search(t) or tells_past(t):
        return None
    for name, pattern in (
        ("off", _OFF),
        ("on", _ON),
        ("pause", _PAUSE),
        ("play", _PLAY),
        ("up", _UP),
        ("down", _DOWN),
    ):
        if pattern.search(t):
            return name
    if _TEMP.search(t) or parse_percent(t) is not None:
        return "set"
    if _COLOR.search(t):
        return "color"
    return None


def color_of(text: str) -> dict[str, Any] | None:
    """Return the light data a colour word in a sentence asks for, or None."""
    t = fold(text)
    for stem, (hue, sat) in COLORS.items():
        if re.search(rf"\b{stem}\w*", t):
            return {"hs_color": [hue, sat]}
    if re.search(r"\bhladn\w*\s+bel\w*", t):
        return {"color_temp_kelvin": WHITES["hladno"]}
    for word, kelvin in WHITES.items():
        if re.search(rf"\b{word[:6]}\w*", t) and word != "hladno":
            return {"color_temp_kelvin": kelvin}
    return None


class CatalogCommandAgent:
    """Does a spoken command for any device of the house through the gateway."""

    def __init__(
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        catalog: EntityCatalog,
    ) -> None:
        """Keep the handles."""
        self._hass = hass
        self._gateway = gateway
        self._catalog = catalog

    def wants(self, text: str) -> bool:
        """Return whether this is a command, or a "what is on" question, for it."""
        t = fold(text)
        if _LISTING.search(t) and not _OTHER.search(t):
            return self._catalog.on_in(text) is not None
        if verb_of(text) is None:
            return False
        named, tied = self._catalog.resolve(text)
        return bool(named or tied)

    def _amp_volume(self, item: Item, verb: str, pct: int | None) -> Item:
        """Make "pojačaj pojačalo na 60" the streamer's volume: the amp is a plug."""
        if (
            item.domain == "switch"
            and "pojacal" in fold(item.name)
            and (pct is not None or verb in {"up", "down"})
            and self._hass.states.get(AMP_PLAYER) is not None
        ):
            return Item(
                AMP_PLAYER,
                "media_player",
                item.name,
                item.area,
                item.name_words,
                item.area_words,
            )
        return item

    def _live(self, item: Item) -> bool:
        st = self._hass.states.get(item.entity_id)
        return st is not None and st.state not in _BAD

    def _plan(  # noqa: PLR0911, PLR0912
        self, verb: str, text: str, item: Item
    ) -> tuple[str, str, dict[str, Any], str] | None:
        """Return (domain, service, data, said) for one device, or None."""
        t = fold(text)
        st = self._hass.states.get(item.entity_id)
        now_on = st is not None and st.state not in {"off", *_BAD}
        d = item.domain
        pct = parse_percent(t)
        if d == "light" and (data := color_of(t)) is not None and verb != "off":
            modes = set(
                (st.attributes.get("supported_color_modes") if st else None) or []
            )
            key = next(iter(data))
            ok = (
                bool(modes & {"hs", "rgb", "rgbw", "rgbww", "xy"})
                if key == "hs_color"
                else bool(modes & {"color_temp", "hs", "rgb", "rgbw", "rgbww", "xy"})
            )
            if not ok:
                return None
            if pct is not None:
                data = {**data, "brightness_pct": max(1, pct)}
            return d, "turn_on", data, "boja postavljena"
        if verb == "off":
            if not now_on:
                return d, "", {}, "već je ugašeno"
            return d, "turn_off", {}, "ugašeno"
        if verb == "on" and pct is None:
            if now_on and d != "climate":
                return d, "", {}, "već je upaljeno"
            return d, "turn_on", {}, "upaljeno"
        if d == "media_player":
            if pct is not None and verb in {"set", "up", "down"}:
                return d, "volume_set", {"volume_level": pct / 100}, f"{pct} posto"
            if verb == "pause":
                return d, "media_pause", {}, "pauzirano"
            if verb == "play":
                return d, "media_play", {}, "nastavljeno"
            if verb == "up":
                return d, "volume_up", {}, "glasnije"
            if verb == "down":
                return d, "volume_down", {}, "tiše"
            return None
        if d == "light":
            if pct is not None:
                if pct == 0:
                    return d, "turn_off", {}, "ugašeno"
                return d, "turn_on", {"brightness_pct": max(1, pct)}, f"{pct} posto"
            if verb in {"up", "down"}:
                b = st.attributes.get("brightness") if st else None
                now = round(b * 100 / 255) if isinstance(b, int | float) else 0
                new = now + STEP if verb == "up" else now - STEP
                new = max(1, min(100, new))
                return d, "turn_on", {"brightness_pct": new}, f"{new} posto"
            return None
        if d == "fan":
            if pct is not None:
                return d, "set_percentage", {"percentage": pct}, f"{pct} posto"
            return None
        if d == "climate":
            m = _TEMP.search(t)
            if m:
                temp = float(m.group(1).replace(",", "."))
                return (
                    d,
                    "set_temperature",
                    {"temperature": temp},
                    f"{temp:g} stepeni",
                )
            return None
        return None

    async def run(self, text: str) -> BrainReply:  # noqa: PLR0912
        """Do the command (or answer the question) and say what happened."""
        if _LISTING.search(fold(text)):
            return self._listing(text)
        verb = verb_of(text) or ""
        named, tied = self._catalog.resolve(text)
        if tied and not named:
            rooms = sorted({i.area or "bez prostorije" for i in tied})
            return BrainReply(
                handled=True,
                text=(
                    f"Više uređaja se tako zove ({', '.join(rooms)}). "
                    "Reci u kojoj prostoriji."
                ),
                ok=True,
                data={"asked": rooms},
            )
        task_id = new_task_id()
        said: list[str] = []
        failed: list[str] = []
        cannot: list[str] = []
        skipped = 0
        pct_asked = parse_percent(fold(text))
        for item in (self._amp_volume(i, verb, pct_asked) for i in named):
            label = item.name
            if not self._live(item):
                failed.append(f"{label}: ne javlja se")
                continue
            plan = self._plan(verb, text, item)
            if plan is None:
                if len(named) == 1:
                    failed.append(f"{label}: to ne znam da uradim")
                else:
                    cannot.append(label)
                skipped += 1
                continue
            domain, service, data, done = plan
            if not service:
                said.append(f"{label}: {done}")
                continue
            res = await self._gateway.async_execute(
                AGENT,
                ToolCall(
                    domain,
                    service,
                    [item.entity_id],
                    data=data,
                    task_id=task_id,
                    reason=f"Glasovna naredba: {text[:60]}",
                    origin="voice-light",
                    budget_pool=BUDGET_POOL,
                ),
            )
            if res.ok:
                said.append(f"{label}: {done}")
            else:
                failed.append(
                    f"{label}: nije prošlo ({res.detail or res.outcome.value})"
                )
        if not said and not failed and skipped:
            return BrainReply(
                handled=True,
                text="Nije prošlo. Te uređaje ne znam tako da podesim.",
                ok=False,
                data={"skipped": skipped},
            )
        if failed and not said:
            return BrainReply(
                handled=True,
                text="Nije prošlo. " + "; ".join(failed) + ".",
                ok=False,
                data={"failed": failed},
            )
        if said and cannot:
            failed_note = "Ne mogu to: " + ", ".join(cannot)
            said.append(failed_note)
        return BrainReply(
            handled=True,
            text=". ".join(said + failed) + ".",
            ok=not failed,
            data={"said": said, "failed": failed},
        )

    def _listing(self, text: str) -> BrainReply:
        found = self._catalog.on_in(text)
        if found is None:
            return BrainReply(handled=False, text="")
        room, lit = found
        if not lit:
            return BrainReply(
                handled=True, text=f"{room}: ništa nije upaljeno.", ok=True
            )
        names = ", ".join(i.name for i in lit[:8])
        return BrainReply(
            handled=True,
            text=f"{room}: upaljeno je {names}.",
            ok=True,
            data={"on": len(lit)},
        )
