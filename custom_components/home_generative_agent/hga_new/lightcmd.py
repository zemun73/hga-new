"""
Spoken light commands, answered at once and without a language model.

"Pojačaj svetlo u kuhinji na 60 posto", "ugasi radno svetlo", "upali lampe" are
plain commands. Sending them through a cloud model made a slow or failing
model cost a minute or more, so the brain does them itself: it finds the
lamps by name, asks the Tool Gateway for one ``light.turn_on`` or
``light.turn_off`` and says what the lamps are at afterwards.

Only a few named groups are known, and only light services are ever called, so
everything else (locks, alarms, climate, any other sentence) still goes to the
model. A question ("da li je upaljeno svetlo u kuhinji") is never a command.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from .devices import dev
from .memory.past import tells_past
from .memory.semantic import fold
from .orchestrator import BrainReply
from .types import AgentIdentity, PermissionLevel, ToolCall, new_task_id

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .gateway.gateway import ToolGateway

AGENT = AgentIdentity("iceman", PermissionLevel.CONTROLLED_EXECUTION)
BUDGET_POOL = "voice-light"
BUDGET_POOL_LIMIT = 100
STEP = 20  # "pojačaj" / "smanji" without a number, in percent
MIN_ON = 1
_BAD = {"unknown", "unavailable", "none", ""}

# (key, label, entities, can dim). The kitchen WiZ bulbs are exempted from the
# gateway's protection for this agent in runtime.py.
GROUPS: tuple[tuple[str, str, tuple[str, ...], bool], ...] = (
    (
        "kitchen_work",
        "Radno svetlo u kuhinji",
        (dev("light.radno_svetlo_kuhinja"),),
        True,
    ),
    (
        "kitchen",
        "Svetlo u kuhinji",
        (
            dev("light.wiz_rgbw_tunable_fa41fc"),
            dev("light.wiz_rgbw_tunable_fd57a4"),
            dev("light.wiz_rgbw_tunable_fa593e"),
            dev("light.wiz_rgbw_tunable_fd54fe"),
        ),
        True,
    ),
    (
        "living",
        "Lampe u dnevnoj sobi",
        (dev("light.lampa1"), dev("light.lampa2"), dev("light.lampa_3")),
        True,
    ),
    ("picture", "Svetlo slika", (dev("light.svetlo_slika"),), False),
)

_KITCHEN = re.compile(r"\bkuhinj\w*")
_WORK = re.compile(r"\bradn\w*")
_LIVING = re.compile(r"\b(lamp\w*|dnevn\w*)\b")
_LIVING_NAMED = re.compile(r"\bdnevn\w*")
# another room or fixture: "lampu pored kreveta" is not the living-room lamps
_ELSEWHERE = re.compile(
    r"\b(spavac\w*|krevet\w*|kupatil\w*|hodnik\w*|terasa|terasi|balkon\w*|"
    r"detinj\w*|kancelarij\w*|podrum\w*|garaz\w*|dvoris\w*|wc|toalet\w*)\b"
)
_PICTURE = re.compile(r"\bsvetl\w*\s+slik\w*|\bslik[aeiu]\b")
_LIGHT = re.compile(r"\b(svetl\w*|lamp\w*|osvetlj\w*|rasvet\w*)\b")
_QUESTION = re.compile(
    r"\b(da li|dal|jel|je li|koliko|kakv\w*|zasto|zasto|sta|zar|ima li|stanje)\b"
)
_OTHER = re.compile(
    r"\b(muzik\w*|pesm\w*|radio|televizor\w*|tv|film\w*|serij\w*|scen\w*|"
    r"klim\w*|vrata|brav\w*|alarm\w*)\b"
)
_OFF = re.compile(r"\b(ugasi\w*|gasi\w*|iskljuci\w*|skini)\b")
_ON = re.compile(r"\b(upali\w*|pali\w*|ukljuci\w*|osvetli\w*)\b")
# "pojačalo" is a device and "pojačao" the past: neither asks for more
_UP = re.compile(r"\b(pojaca(?!l|n|o\b)\w*|povecaj\w*|jace|pojacati|svetlije)\b")
_DOWN = re.compile(r"\b(smanji\w*|zatamni\w*|prigusi\w*|slabije|tamnije|stisaj\w*)\b")
_MAX = re.compile(r"\b(maksimum\w*|maksimalno|do kraja|punom? sjaju|puno)\b")
_MIN = re.compile(r"\b(minimum\w*|minimalno|najslabije|jedva)\b")
_PCT = re.compile(r"(\d{1,3})\s*(?:%|posto|procen\w*)?")

_UNITS = {
    "nula": 0,
    "jedan": 1,
    "jedna": 1,
    "dva": 2,
    "dve": 2,
    "tri": 3,
    "cetiri": 4,
    "pet": 5,
    "sest": 6,
    "sedam": 7,
    "osam": 8,
    "devet": 9,
    "deset": 10,
    "jedanaest": 11,
    "dvanaest": 12,
    "trinaest": 13,
    "cetrnaest": 14,
    "petnaest": 15,
    "sesnaest": 16,
    "sedamnaest": 17,
    "osamnaest": 18,
    "devetnaest": 19,
}
_TENS = {
    "dvadeset": 20,
    "trideset": 30,
    "cetrdeset": 40,
    "pedeset": 50,
    "sezdeset": 60,
    "sedamdeset": 70,
    "osamdeset": 80,
    "devedeset": 90,
}


def parse_percent(text: str) -> int | None:
    """Return the brightness percent a sentence names (digits or words), or None."""
    t = fold(text)
    m = re.search(r"\bna\s+(\d{1,3})\b|(\d{1,3})\s*(?:%|posto|procen)", t)
    if m:
        return min(100, int(m.group(1) or m.group(2)))
    words = re.findall(r"[a-z]+", t)
    total, seen = 0, False
    for word in words:
        if word == "sto":
            total, seen = max(total, 1) * 100 if total else 100, True
        elif word in _TENS:
            total, seen = total + _TENS[word], True
        elif word in _UNITS and (seen or _next_is_percent(words, word)):
            total, seen = total + _UNITS[word], True
        elif word == "pola" and not seen:
            total, seen = 50, True
    return min(100, total) if seen else None


def _next_is_percent(words: list[str], word: str) -> bool:
    """Return whether "posto" or "procenata" follows a bare unit word."""
    i = words.index(word)
    return any(w.startswith(("posto", "procen")) for w in words[i + 1 : i + 3])


def targets(text: str) -> list[tuple[str, str, tuple[str, ...], bool]]:
    """Return the groups a sentence names."""
    t = fold(text)
    found = []
    work = bool(_WORK.search(t)) and bool(_KITCHEN.search(t) or "svetl" in t)
    kitchen = bool(_KITCHEN.search(t))
    # another room is named and the living room is not: the house catalog does it
    away = bool(_ELSEWHERE.search(t)) and not _LIVING_NAMED.search(t)
    for key, label, eids, dim in GROUPS:
        if (
            (key == "kitchen_work" and (work and (kitchen or _WORK.search(t))))
            or (key == "kitchen" and kitchen and not work)
            or (key == "living" and _LIVING.search(t) and not kitchen and not away)
            or (key == "picture" and _PICTURE.search(t))
        ):
            found.append((key, label, eids, dim))
    # "svetlo slika" must not also pull in the living-room lamps
    if any(f[0] == "picture" for f in found):
        found = [f for f in found if f[0] != "living"]
    return found


_BULB = re.compile(
    r"\bkuhinj\w*\s*[1-4]\b|\b[1-4]\s*kuhinj\w*|"
    r"\b(crven|zelen|plav|zut|narandzast|ljubicast|tirkiz|roze|pink|toplo|"
    r"neutraln|hladn\w*\s+bel)\w*"
)


def is_command(text: str) -> bool:
    """Return whether the sentence is a light command we do ourselves."""
    t = fold(text)
    if _BULB.search(t):
        return False  # one named bulb or a colour: the house catalog does it
    if _QUESTION.search(t) or _OTHER.search(t) or tells_past(t):
        return False  # a question, or a sentence that also asks for something else
    verb = (
        _OFF.search(t)
        or _ON.search(t)
        or _UP.search(t)
        or _DOWN.search(t)
        or _MAX.search(t)
        or _MIN.search(t)
        or parse_percent(t) is not None
    )
    if not verb:
        return False
    has_light = bool(_LIGHT.search(t)) or bool(_PICTURE.search(t))
    return has_light and bool(targets(t))


class LightCommandAgent:
    """Does a spoken light command through the Tool Gateway."""

    def __init__(self, hass: HomeAssistant, gateway: ToolGateway) -> None:
        """Keep the handles."""
        self._hass = hass
        self._gateway = gateway

    def wants(self, text: str) -> bool:
        """Return whether this is a light command for the named lamps."""
        return is_command(text)

    def _brightness(self, eids: tuple[str, ...]) -> int | None:
        """Return the mean brightness percent of the lamps that are on."""
        vals = []
        for eid in eids:
            st = self._hass.states.get(eid)
            if st is None or st.state != "on":
                continue
            b = st.attributes.get("brightness")
            if isinstance(b, int | float):
                vals.append(round(b * 100 / 255))
        return round(sum(vals) / len(vals)) if vals else None

    def _plan(  # noqa: PLR0911
        self, text: str, eids: tuple[str, ...], *, dim: bool
    ) -> tuple[str, int | None]:
        """Return ("on"|"off", percent) for one group."""
        t = fold(text)
        pct = parse_percent(t)
        if _OFF.search(t) and pct is None:
            return "off", None
        if not dim:
            return "on", None
        if pct is not None:
            return ("off", None) if pct == 0 else ("on", max(MIN_ON, pct))
        if _MAX.search(t):
            return "on", 100
        if _MIN.search(t):
            return "on", 10
        if _UP.search(t) or _DOWN.search(t):
            now = self._brightness(eids) or 0
            new = now + STEP if _UP.search(t) else now - STEP
            return "on", max(MIN_ON, min(100, new))
        return "on", None

    async def run(self, text: str) -> BrainReply:
        """Send the commands and say what the lamps are at."""
        task_id = new_task_id()
        said: list[str] = []
        failed: list[str] = []
        for _key, label, eids, dim in targets(text):
            live = tuple(
                e
                for e in eids
                if (st := self._hass.states.get(e)) is not None and st.state not in _BAD
            )
            if not live:
                failed.append(f"{label}: ne javlja se")
                continue
            action, pct = self._plan(text, live, dim=dim)
            data: dict[str, Any] = {}
            if action == "on" and pct is not None:
                data["brightness_pct"] = pct
            call = ToolCall(
                "light",
                "turn_on" if action == "on" else "turn_off",
                list(live),
                data=data,
                task_id=task_id,
                reason=f"Glasovna naredba: {text[:60]}",
                origin="voice-light",
                budget_pool=BUDGET_POOL,
            )
            res = await self._gateway.async_execute(AGENT, call)
            if not res.ok:
                failed.append(
                    f"{label}: nije prošlo ({res.detail or res.outcome.value})"
                )
                continue
            if action == "off":
                said.append(f"{label}: ugašeno")
            elif pct is not None:
                said.append(f"{label}: {pct} posto")
            else:
                said.append(f"{label}: upaljeno")
        if failed and not said:
            return BrainReply(
                handled=True,
                text="Nije prošlo. " + "; ".join(failed) + ".",
                ok=False,
                data={"failed": failed},
            )
        text_out = ". ".join(said + failed) + "."
        return BrainReply(
            handled=True,
            text=text_out,
            ok=not failed,
            data={"said": said, "failed": failed},
        )
