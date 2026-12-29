"""
The "Laku noć" command and the kitchen night mode that follows it.

It switches the living room and kitchen lights off, lights the bedside lamp
and keeps the kitchen in a soft night mode until 07:00.

* living room and kitchen lights go off (only the lights that are on);
* the bedside lamp (``light.spavaca_soba_lampa_krevet_socket``) goes on and stays
  on: nothing here ever switches it off again;
* the kitchen night mode (see ``environment/kitchen.py``) takes the kitchen
  over until 07:00: ten percent when somebody walks in, off after two minutes
  without presence. At 07:00 the mode ends by itself and the normal kitchen
  behaviour returns.

Every command goes through the Tool Gateway. Entities are listed here, checked
against what exists in this home, and anything missing or unavailable is
reported instead of guessed. The mode survives a restart (it is stored) and a
repeated "Laku noć" only runs it again, it never extends the end time.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .devices import dev
from .environment.kitchen import DEFAULT_BULBS
from .environment.lights import AGENT as LIGHTS_AGENT
from .memory.semantic import fold
from .night_rules import (
    CYRILLIC,
    ENTITY_PREFIX,
    KEEP_TAG,
    fold_text,
    keep_on_entities,
    parse_spoken_rule,
    resolve_lights,
)
from .types import (
    AgentIdentity,
    ExecutionOutcome,
    PermissionLevel,
    ToolCall,
    new_task_id,
)

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

    from .runtime import HgaNewRuntime

LOGGER = logging.getLogger(__name__)

STORAGE_KEY = "home_generative_agent.hga_new_night"
STORAGE_VERSION = 1
NIGHT_AGENT = AgentIdentity("night", PermissionLevel.CONTROLLED_EXECUTION)
END_AT = time(7, 0)
EARLIEST = time(22, 0)  # spoken "Laku noć" is ignored from 07:00 until here

BEDSIDE_LAMP = (
    dev("light.spavaca_soba_lampa_krevet_socket")  # "Lampa pored kreveta", Spavaća soba
)
LIVING_ROOM_LIGHTS = (
    dev("light.lampa1"),
    dev("light.lampa2"),
    dev("light.lampa_3"),
    dev("light.dnevna_soba_glavno_svetlo_switch_1"),
    dev("light.dnevna_soba_glavno_svetlo_switch_2"),
    dev("light.svetlo_slika"),
)
KITCHEN_LIGHTS = (*DEFAULT_BULBS, dev("light.radno_svetlo_kuhinja"))
# The streamer the amplifier automation watches: only when it goes to "off" does
# that automation switch the amplifier off (pause and stop leave it on). The
# amplifier itself is never switched here, only watched.
STREAMER_MAIN = dev("media_player.dnevna_soba_kembridz_strimer")
STREAMER_OTHERS = (
    dev("media_player.cambrige_strimer"),
    dev("media_player.dnevna_soba_cambrige_strimer"),
)
AMPLIFIER = dev("switch.pojacalo")
AMP_WAIT_S = 6.0
_PLAYING = {"playing", "buffering"}

_GOODNIGHT = re.compile(
    r"(?:^| )(?:laku|lako|lagu|lahku|laka)(?:\s+(?:n+o+c+[hi]?|noj)|\s*not)(?: |$)"
)
# "Laku noć" as the speech-to-text may mis-detect the language and translate it.
_ENGLISH = re.compile(
    r"^(?:hga\s+)?(?:good\s*night|bona\s+nit|buenas\s+noches|buna\s+noapte|"
    r"noapte\s+buna|gute\s+nacht|dobranoc|bonne\s+nuit|buona\s+notte|"
    r"boa\s+noite|dobrou\s+noc|dobru\s+noc)(?:\s+hga)?$"
)
# A longer sentence with "laku noć" in it is a request about something else
# ("pusti laku noć", "laku noć deco, ugasi svetlo"), not the goodnight itself.
_NOT_GOODNIGHT = frozenset(
    [
        "pusti",
        "pesma",
        "pesmu",
        "pesme",
        "muzika",
        "muziku",
        "song",
        "play",
        "ugasi",
        "upali",
        "upalis",
        "ukljuci",
        "iskljuci",
        "pokreni",
        "stavi",
        "zasto",
        "sta",
        "kako",
        "koja",
        "koji",
    ]
)
_MAX_WORDS = 7
_HEARD_MAX = 6
_BAD = {"unknown", "unavailable", "none", ""}


def is_goodnight(text: str) -> bool:
    """
    Return whether the sentence is "Laku noć" (not a song title or another request).

    The Echo's speech-to-text may add a wake word or a greeting ("Alexa, laku noć"),
    so a short sentence that holds the phrase and no request word counts.
    """
    flat = " ".join(
        re.sub(r"[^\w\s]", " ", fold(text.lower().translate(CYRILLIC))).split()
    )
    if _ENGLISH.match(flat):
        return True
    words = flat.split()
    return bool(
        _GOODNIGHT.search(flat)
        and len(words) <= _MAX_WORDS
        and not _NOT_GOODNIGHT.intersection(words)
    )


def next_end(now: datetime) -> datetime:
    """Return the next 07:00 after ``now`` (local time)."""
    end = datetime.combine(now.date(), END_AT, tzinfo=now.tzinfo)
    return end if end > now else end + timedelta(days=1)


def too_early(now: datetime) -> bool:
    """
    Return whether it is too early for a spoken "Laku noć" (07:00 until 22:00).

    The Echo hears a television or a song and takes it for "laku noć"; in the
    middle of the day that switched the house off (2026-12-20, 13:10).
    """
    return END_AT <= now.timetz().replace(tzinfo=None) < EARLIEST


@dataclass
class NightResult:
    """What one "Laku noć" really did."""

    done: dict[str, str] = field(default_factory=dict)  # entity -> outcome
    already: list[str] = field(default_factory=list)  # nothing to do
    missing: list[str] = field(default_factory=list)  # not in this home
    kept: list[str] = field(default_factory=list)  # left on by the person's rule
    reason: str = "Laku noć"
    amplifier: str | None = None  # its state after the streamer went off
    unavailable: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)  # entity -> why
    until: str | None = None

    @property
    def attempted(self) -> int:
        """Return how many entities a command was sent for."""
        return len(self.done) + len(self.failed)

    def as_dict(self) -> dict[str, Any]:
        """Return the result as plain data."""
        return {
            "done": dict(self.done),
            "already": list(self.already),
            "missing": list(self.missing),
            "kept": list(self.kept),
            "amplifier": self.amplifier,
            "unavailable": list(self.unavailable),
            "failed": dict(self.failed),
            "until": self.until,
        }


class NightMode:
    """The "Laku noć" command and the kitchen night mode that follows it."""

    def __init__(self, hass: HomeAssistant, runtime: HgaNewRuntime) -> None:
        """Bind to the runtime."""
        self._hass = hass
        self._rt = runtime
        self._store: Store = Store(hass, STORAGE_VERSION, STORAGE_KEY)
        self.state: dict[str, Any] = {}
        self.last: dict[str, Any] | None = None
        self._heard: list[tuple[str, str]] = []
        self._said = ""  # the sentence that is being handled right now

    # -- state ---------------------------------------------------------------

    async def async_load(self) -> None:
        """Load the stored mode; one that ended while Home Assistant was off is gone."""
        data = await self._store.async_load()
        self.state = data if isinstance(data, dict) else {}
        if self.state and not self.active:
            self.state = {}
            self._save()

    def _save(self) -> None:
        self._store.async_delay_save(lambda: dict(self.state), 1)

    @property
    def active(self) -> bool:
        """Return whether the night mode is on (it ends at 07:00)."""
        until = self.state.get("until")
        if not until:
            return False
        try:
            return dt_util.now() < datetime.fromisoformat(str(until))
        except ValueError:
            return False

    @property
    def said(self) -> str:
        """Return the sentence that is being handled right now."""
        return self._said

    def since(self) -> float | None:
        """Return when the mode began (epoch seconds), or ``None`` when it is off."""
        if not self.active:
            return None
        try:
            return datetime.fromisoformat(str(self.state["since"])).timestamp()
        except (KeyError, ValueError):
            return None

    def end(self, reason: str) -> bool:
        """End the mode (nothing is switched); return whether it was on."""
        was = bool(self.state)
        if was:
            self._rt.audit.record(
                "night_ended", reason=reason, since=self.state.get("since")
            )
        self.state = {}
        self._save()
        if was:
            self._rt.notify()
        return was

    def hear(self, text: str) -> None:
        """
        Remember the last sentences that reached the brain (RAM only).

        Lets ``hga_night status`` show what the speech-to-text really heard when
        "Laku noć" was not recognised.
        """
        text = text.strip()[:120]
        self._said = text
        if text and (not self._heard or self._heard[-1][1] != text):
            stamp = dt_util.now().strftime("%H:%M:%S")
            self._heard.append((stamp, text))
            del self._heard[:-_HEARD_MAX]

    def status(self) -> dict[str, Any]:
        """Return the state for the status service and the dashboard."""
        return {
            "heard": [{"at": at, "text": text} for at, text in self._heard],
            "active": self.active,
            "since": self.state.get("since") if self.active else None,
            "until": self.state.get("until") if self.active else None,
            "ends_at": "07:00 Europe/Belgrade",
            "last": self.last,
        }

    # -- the command -----------------------------------------------------------

    def _check(self, eids: tuple[str, ...], res: NightResult) -> list[str]:
        """Return the entities that exist and answer; report the others."""
        ok = []
        for eid in eids:
            st = self._hass.states.get(eid)
            if st is None:
                res.missing.append(eid)
            elif st.state in _BAD:
                res.unavailable.append(eid)
            else:
                ok.append(eid)
        return ok

    async def _send(
        self,
        agent: AgentIdentity,
        domain: str,
        service: str,
        eids: list[str],
        res: NightResult,
    ) -> None:
        if not eids:
            return
        out = await self._rt.gateway.async_execute(
            agent,
            ToolCall(
                domain,
                service,
                list(eids),
                task_id=new_task_id(),
                reason=res.reason,
            ),
        )
        good = out.outcome in (
            ExecutionOutcome.VERIFIED,
            ExecutionOutcome.EXECUTED,
            ExecutionOutcome.DUPLICATE,  # the same command a moment ago
        )
        for eid in eids:
            if good:
                res.done[eid] = out.outcome.value
            else:
                res.failed[eid] = f"{out.outcome.value}: {out.detail}"[:120]

    def _tv(self) -> str | None:
        """Return the television (device class tv), preferring one that answers."""
        sets = [
            s
            for s in self._hass.states.async_all("media_player")
            if s.attributes.get("device_class") == "tv"
        ]
        sets.sort(key=lambda s: s.state in _BAD)
        return sets[0].entity_id if sets else None

    async def media_off(self, reason: str) -> NightResult:
        """Switch the television and the music off for another mode."""
        res = NightResult(reason=reason)
        await self._media_off(res)
        return res

    async def _media_off(self, res: NightResult) -> None:
        """Switch the television and the streamer off, then report the amplifier."""
        tv = self._tv()
        if tv is not None:
            state = self._hass.states.get(tv).state  # type: ignore[union-attr]
            if state == "off":
                res.already.append(tv)
            elif state in _BAD:
                res.unavailable.append(tv)
            else:
                await self._send(NIGHT_AGENT, "media_player", "turn_off", [tv], res)
        # Members of the same streamer that play through Music Assistant are
        # paused first so the queue does not start it again; unknown or missing
        # members are skipped without a word.
        playing = [
            e
            for e in STREAMER_OTHERS
            if (st := self._hass.states.get(e)) is not None and st.state in _PLAYING
        ]
        await self._send(NIGHT_AGENT, "media_player", "media_pause", playing, res)
        main = self._hass.states.get(STREAMER_MAIN)
        if main is None or main.state in _BAD:
            return
        if main.state == "off":
            res.already.append(STREAMER_MAIN)
            return
        await self._send(NIGHT_AGENT, "media_player", "turn_off", [STREAMER_MAIN], res)
        if STREAMER_MAIN not in res.done:
            return
        # The user's automation switches the amplifier off a moment later.
        waited = 0.0
        while waited < AMP_WAIT_S:
            amp = self._hass.states.get(AMPLIFIER)
            if amp is None or amp.state != "on":
                break
            await asyncio.sleep(0.5)
            waited += 0.5
        amp = self._hass.states.get(AMPLIFIER)
        res.amplifier = amp.state if amp is not None else None

    def _light_names(self) -> dict[str, str]:
        """Return the lights "Laku noć" switches off, with their friendly names."""
        names: dict[str, str] = {}
        for eid in (*LIVING_ROOM_LIGHTS, *KITCHEN_LIGHTS):
            st = self._hass.states.get(eid)
            if st is not None:
                names[eid] = str(st.attributes.get("friendly_name") or eid)
        return names

    def wants_rule(self, text: str) -> bool:
        """Return whether the sentence states a "keep it on at Laku noć" rule."""
        return parse_spoken_rule(text) is not None

    def handle_rule(self, text: str) -> tuple[bool, str]:  # noqa: PLR0911
        """
        Store or lift a spoken rule; return (ok, the sentence to say).

        Nothing is stored unless the lights are named clearly: a vague or
        unknown name is answered with what "Laku noć" switches off.
        """
        rule = parse_spoken_rule(text)
        if rule is None:
            return False, "Nisam razumeo pravilo."
        names = self._light_names()
        lights = dict(names)
        rooms = {
            "dnev": tuple(e for e in LIVING_ROOM_LIGHTS if e in lights),
            "kuhi": tuple(e for e in KITCHEN_LIGHTS if e in lights),
        }
        eids = resolve_lights(rule.what, lights, rooms)
        if not eids:
            if "spav" in fold_text(rule.what):
                return True, (
                    "Laku noć ionako ne gasi svetla u spavaćoj sobi, "
                    "samo pali lampu pored kreveta."
                )
            listed = ", ".join(sorted(names.values())) or "nijedno svetlo"
            return False, (
                "Nisam siguran koje svetlo misliš, pa ništa nisam zapamtio. "
                f"Laku noć gasi: {listed}. Reci na primer: "
                "„Ne gasi lampu 1 kad kažem laku noć“."
            )
        label = ", ".join(names[e] for e in eids)
        existing = self._rt.memory.peek([KEEP_TAG])
        if rule.action == "release":
            lifted = self._lift(existing, set(eids))
            if lifted:
                self._rt.audit.record("night_keep_lifted", entities=sorted(eids))
                return True, f"U redu, Laku noć opet gasi: {label}."
            return False, (
                f"Nema pravila koje u celini obuhvata samo: {label}, "
                "pa ništa nisam menjao."
            )
        covered = keep_on_entities(list(existing))
        if set(eids) <= covered:
            return True, f"To pravilo već postoji: pri Laku noć ostavljam {label}."
        self._rt.memory.remember(
            "preference",
            f"Ne gasi {label} kad kažem laku noć",
            source="korisnik (izgovoreno)",
            tags=[KEEP_TAG, "light", *(f"{ENTITY_PREFIX}{e}" for e in eids)],
            confidence=1.0,
        )
        self._rt.audit.record("night_keep_saved", entities=sorted(eids))
        return True, f"Zapamćeno: pri Laku noć ostavljam upaljeno: {label}."

    def _lift(self, rules: list[Any], eids: set[str]) -> bool:
        """Forget the keep rules that cover only ``eids``; return whether any went."""
        lifted = False
        for item in rules:
            covers = keep_on_entities([item])
            if covers and covers <= eids:
                lifted = self._rt.memory.forget(item.id) or lifted
        return lifted

    def _kept_on(self) -> set[str]:
        """Return the lights a stored rule says to leave on at "Laku noć"."""
        try:
            items = self._rt.memory.peek([KEEP_TAG])
        except Exception:
            LOGGER.exception("Could not read the keep-on rules; none applied")
            return set()
        return keep_on_entities(list(items))

    async def start(self, now: datetime | None = None) -> tuple[bool, str, NightResult]:
        """Run "Laku noć"; return (ok, the sentence to say, what was done)."""
        now = now or dt_util.now()
        res = NightResult()
        until = next_end(now)
        res.until = until.isoformat()
        was_on = self.active
        # The mode starts first: somebody still standing in the kitchen must walk
        # out and in again before the soft light comes on after the lights go off.
        if not was_on:
            self.state = {"since": now.isoformat(), "until": res.until}
            self._save()
        kitchen = self._rt.kitchen
        if kitchen is not None:
            kitchen.mark_command()
        kitchen_ids = self._check(KITCHEN_LIGHTS, res)
        living_ids = self._check(LIVING_ROOM_LIGHTS, res)
        keep = self._kept_on()
        for eids in (kitchen_ids, living_ids):
            on = [e for e in eids if self._hass.states.get(e).state == "on"]  # type: ignore[union-attr]
            res.kept += [e for e in on if e in keep]
            on = [e for e in on if e not in keep]
            res.already += [e for e in eids if e not in on]
            await self._send(LIGHTS_AGENT, "light", "turn_off", on, res)
        lamp = self._check((BEDSIDE_LAMP,), res)
        if lamp:
            if self._hass.states.get(BEDSIDE_LAMP).state == "on":  # type: ignore[union-attr]
                res.already.append(BEDSIDE_LAMP)
            else:
                await self._send(NIGHT_AGENT, "light", "turn_on", lamp, res)
        await self._media_off(res)
        blocked = res.attempted > 0 and not res.done
        if blocked and not was_on:
            self.state = {}  # nothing could be done: do not claim a night mode
            self._save()
        elif not was_on:
            playing = sorted(
                s.entity_id
                for s in self._hass.states.async_all("media_player")
                if s.state in _PLAYING
            )
            LOGGER.info("Laku noć started by %r (playing: %s)", self._said, playing)
            self._rt.audit.record(
                "night_started",
                heard=self._said,
                playing=playing,
                until=res.until,
                done=sorted(res.done),
                failed=res.failed,
            )
        self.last = {
            "at": now.isoformat(),
            "heard": self._said,
            **res.as_dict(),
        }
        self._rt.notify()
        return not blocked, self._say(res, blocked), res

    @staticmethod
    def _media_parts(res: NightResult) -> list[str]:
        """Return what to say about the television, the streamer and the amplifier."""
        streamers = (STREAMER_MAIN, *STREAMER_OTHERS)
        parts = []
        if any(e.startswith("media_player.") and e not in streamers for e in res.done):
            parts.append("Televizor je ugašen.")
        if STREAMER_MAIN in res.done:
            parts.append("Strimer je ugašen.")
            if res.amplifier == "off":
                parts.append("Pojačalo se ugasilo.")
            elif res.amplifier == "on":
                parts.append("Pojačalo još svetli, automatika ga nije ugasila.")
        elif any(e in res.done for e in STREAMER_OTHERS):
            parts.append("Muzika je pauzirana.")
        return parts

    @staticmethod
    def _say(res: NightResult, blocked: bool) -> str:  # noqa: FBT001
        if blocked:
            why = "; ".join(f"{k}: {v}" for k, v in list(res.failed.items())[:2])
            return f"Laku noć, ali ništa nisam uspeo da izvršim ({why})."
        parts = ["Laku noć."]
        off = [e for e in res.done if e.startswith("light.")]
        if off:
            parts.append(f"Ugasio sam svetla u dnevnoj sobi i kuhinji ({len(off)}).")
        else:
            parts.append("Svetla u dnevnoj sobi i kuhinji su već bila ugašena.")
        if res.kept:
            parts.append(
                "Ostavio sam upaljeno po tvom pravilu: " + ", ".join(res.kept) + "."
            )
        parts += NightMode._media_parts(res)
        if BEDSIDE_LAMP in res.done:
            parts.append("Lampa pored kreveta svetli.")
        elif BEDSIDE_LAMP in res.already:
            parts.append("Lampa pored kreveta već svetli.")
        parts.append(
            f"Kuhinja je u noćnom režimu do {END_AT:%H:%M}: "
            "10% kad neko uđe, gasi se posle 2 minuta."
        )
        problems = []
        if res.failed:
            problems.append("nije uspelo: " + ", ".join(sorted(res.failed)))
        if res.missing:
            problems.append("nedostaje: " + ", ".join(sorted(res.missing)))
        if res.unavailable:
            problems.append("nedostupno: " + ", ".join(sorted(res.unavailable)))
        if problems:
            parts.append("Pažnja, " + "; ".join(problems) + ".")
        return " ".join(parts)
