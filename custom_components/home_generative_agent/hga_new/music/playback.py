"""
Playback orchestrator.

Every change of playback is a ``ToolCall`` through the Tool Gateway (kill
switch, permissions, protected entities, budget, observe/execute mode, locks
and audit all apply). Before acting it reads the player's real state; after
acting it checks the state again and reports what it saw. "Sent" is never
reported as "playing": if the player did not start, the answer says so.

Cambridge AXN10 (``media_player.cambrige_strimer``) is a normal player here.
Its amplifier automation is protected by the gateway policy and is never
touched; this module only calls media services on players.
"""

# ruff: noqa: FBT003, PLR0911

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from homeassistant.core import Event, EventStateChangedData, callback
from homeassistant.helpers.event import async_track_state_change_event

from ..devices import dev  # noqa: TID252
from ..types import (  # noqa: TID252
    AgentIdentity,
    ExecutionOutcome,
    PermissionLevel,
    ToolCall,
    new_task_id,
)
from .adapter import MusicAssistantError, match_player

if TYPE_CHECKING:
    from collections.abc import Callable

    from homeassistant.core import HomeAssistant

    from ..gateway.gateway import ToolGateway  # noqa: TID252
    from .adapter import MusicAssistantAdapter
    from .models import MusicItem, PlayerInfo

LOGGER = logging.getLogger(__name__)
AGENT = AgentIdentity("music", PermissionLevel.CONTROLLED_EXECUTION)
VERIFY_WAIT = 12.0
# A sleeping streamer needs about ten seconds to start: answer after this long.
QUICK_WAIT = 1.2
DEFAULT_PLAYER = dev("media_player.cambrige_strimer")  # the Cambridge streamer
# One physical streamer that Home Assistant shows as three players. "Ugasi
# strimer" has to reach all of them, so pause, resume and stop go to every
# member (next / previous / volume only to the player that was chosen: they are
# not safe to repeat and the members keep their own volume scales).
STREAMER_PLAYERS = (
    dev("media_player.cambrige_strimer"),
    dev("media_player.dnevna_soba_cambrige_strimer"),
    dev("media_player.dnevna_soba_kembridz_strimer"),
)
_FAN_OUT = {"pause", "resume", "stop"}
_STOP = 4096  # MediaPlayerEntityFeature.STOP
_PAUSE = 1  # MediaPlayerEntityFeature.PAUSE
_LIVE = {"playing", "buffering", "paused"}
VERIFY_STEP = 0.5
_PLAYING = {"playing", "buffering"}
_ENQUEUE = {"next": "next", "add": "add", "replace": "replace", "play": "play"}


@dataclass(slots=True)
class PlayResult:
    """What a playback action did, as far as the player showed."""

    ok: bool
    outcome: str  # playing | sent | denied | dry_run | failed | no_player | ...
    message: str = ""
    player: PlayerInfo | None = None
    players: list[PlayerInfo] = field(default_factory=list)
    candidates: list[PlayerInfo] = field(default_factory=list)
    state: str | None = None


class PlaybackOrchestrator:
    """Chooses a player and carries out playback actions."""

    def __init__(
        self,
        hass: HomeAssistant,
        gateway: ToolGateway,
        adapter: MusicAssistantAdapter,
        *,
        verify_wait: float = VERIFY_WAIT,
    ) -> None:
        """Bind to the gateway and Music Assistant."""
        self._hass = hass
        self._gw = gateway
        self._a = adapter
        self._wait = verify_wait
        # The main music device: wins when no player is named and when a room
        # or name fits several players.
        self.default_player: str | None = DEFAULT_PLAYER
        self.streamer: tuple[str, ...] = STREAMER_PLAYERS
        # Called with the players about to be changed by us, so the monitor
        # does not read our own pause / next / new song as the user's skip.
        self.on_command: Callable[[list[str]], object] | None = None
        self.quick_wait = QUICK_WAIT
        # The start still under way, and who hears that it failed after all.
        self.starting: asyncio.Task[PlayResult] | None = None
        self.on_late_failure: Callable[[MusicItem, PlayResult], object] | None = None

    # -- players -----------------------------------------------------------

    def players(self) -> list[PlayerInfo]:
        """Return the Music Assistant players with their real states."""
        return self._a.players()

    def choose(
        self,
        words: str | None,
        last: str | None = None,
        *,
        for_play: bool = False,
    ) -> PlayResult:
        """
        Pick the target player.

        Order: the player the words name (the default one if the words fit
        several), for something to play the default player, then the one
        already playing, the last one used, the only available one. Anything
        else is a real ambiguity and returns the candidates to ask about.
        """
        players = self.players()
        usable = [p for p in players if self._a.can_play(p)]
        if words:
            hit, cands = match_player(words, players)
            if hit is None and len(cands) > 1:
                hit = next(
                    (c for c in cands if c.entity_id == self.default_player), None
                )
            if hit is None:
                msg = "ne postoji" if not cands else "nije jednoznačno"
                return PlayResult(
                    False,
                    "no_player",
                    f"Plejer '{words}' {msg}.",
                    candidates=cands or usable,
                )
            if not self._a.can_play(hit):
                return PlayResult(
                    False,
                    "player_unavailable",
                    f"{hit.name} trenutno nije dostupan ({hit.state}).",
                    player=hit,
                )
            return PlayResult(True, "chosen", player=hit)
        playing = [p for p in usable if p.playing]
        main = [p for p in usable if p.entity_id == self.default_player]
        for pool in (
            main if for_play else [],
            playing,
            [p for p in usable if p.entity_id == last],
            main,
        ):
            if len(pool) == 1:
                return PlayResult(True, "chosen", player=pool[0])
        if len(playing) > 1:
            return PlayResult(
                False, "ambiguous", "Više plejera svira.", candidates=playing
            )
        if len(usable) == 1:
            return PlayResult(True, "chosen", player=usable[0])
        if not usable:
            return PlayResult(
                False, "player_unavailable", "Nijedan muzički plejer nije dostupan."
            )
        return PlayResult(False, "ambiguous", "Na kom plejeru?", candidates=usable)

    # -- gateway -----------------------------------------------------------

    async def _call(
        self,
        domain: str,
        service: str,
        eids: list[str],
        data: dict[str, Any],
        reason: str,
    ) -> tuple[bool, str, str]:
        call = ToolCall(
            domain, service, eids, data, task_id=new_task_id(), reason=reason
        )
        if self.on_command is not None:
            self.on_command(list(eids))
        res = await self._gw.async_execute(AGENT, call)
        out = res.outcome
        if out in (ExecutionOutcome.VERIFIED, ExecutionOutcome.EXECUTED):
            return True, out.value, res.detail
        return False, out.value, res.detail

    def _can_stop(self, entity_id: str) -> bool:
        """Return whether the player supports ``media_stop`` (feature bit 4096)."""
        st = self._hass.states.get(entity_id)
        if st is None:
            return True
        try:
            return bool(int(st.attributes.get("supported_features") or 0) & _STOP)
        except (TypeError, ValueError):
            return True

    def _can_pause(self, entity_id: str) -> bool:
        """Return whether the player supports ``media_pause`` (feature bit 1)."""
        st = self._hass.states.get(entity_id)
        if st is None:
            return True
        try:
            return bool(int(st.attributes.get("supported_features") or 0) & _PAUSE)
        except (TypeError, ValueError):
            return True

    def _state(self, entity_id: str) -> str | None:
        st = self._hass.states.get(entity_id)
        return st.state if st else None

    async def _await_state(self, entity_id: str, want: set[str]) -> str | None:
        """Wait for the player to reach ``want``; wakes the moment its state changes."""
        state = self._state(entity_id)
        if state in want or self._wait <= 0:
            return state
        reached = asyncio.Event()

        @callback
        def _changed(event: Event[EventStateChangedData]) -> None:
            new = event.data.get("new_state")
            if new is not None and new.state in want:
                reached.set()

        unsub = async_track_state_change_event(self._hass, [entity_id], _changed)
        try:
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(self._wait):
                    await reached.wait()
        finally:
            unsub()
        return self._state(entity_id)

    @staticmethod
    def _refused(outcome: str, detail: str) -> PlayResult:
        if outcome == ExecutionOutcome.DRY_RUN.value:
            return PlayResult(
                False, "dry_run", "Režim posmatranja: ništa nije poslato plejeru."
            )
        if outcome == ExecutionOutcome.AWAITING_APPROVAL.value:
            return PlayResult(False, "awaiting_approval", "Čeka odobrenje.")
        if outcome == ExecutionOutcome.DENIED.value:
            return PlayResult(False, "denied", f"Odbijeno: {detail}")
        return PlayResult(False, "failed", f"Nije uspelo: {detail}")

    # -- actions -----------------------------------------------------------

    async def play(  # noqa: PLR0913
        self,
        item: MusicItem,
        player: PlayerInfo,
        *,
        enqueue: str | None = None,
        radio: bool = False,
        shuffle: bool = False,
        more: list[MusicItem] | None = None,
    ) -> PlayResult:
        """
        Start (or enqueue) ``item`` on ``player`` and check that it plays.

        ``more`` are songs that follow it, sent in the same call.
        """
        data: dict[str, Any] = {"media_id": item.uri, "media_type": item.media_type}
        if more:
            data["media_id"] = [item.uri, *(m.uri for m in more)]
        if enqueue in _ENQUEUE:
            data["enqueue"] = _ENQUEUE[enqueue]
        if radio:
            data["radio_mode"] = True
        if shuffle:
            data["shuffle"] = True
        ok, outcome, detail = await self._call(
            "music_assistant",
            "play_media",
            [player.entity_id],
            data,
            f"muzika: {item.label()} na {player.name}",
        )
        if not ok:
            return self._refused(outcome, detail)
        if enqueue in {"next", "add"} and player.playing:
            return PlayResult(
                True,
                "queued",
                f"Dodato u red: {item.label()}.",
                player=player,
                state=self._state(player.entity_id),
            )
        state = await self._await_state(player.entity_id, _PLAYING)
        if state in _PLAYING:
            return PlayResult(True, "playing", player=player, state=state)
        return PlayResult(
            False,
            "sent",
            f"Poslato na {player.name}, ali plejer ne svira (stanje: {state}).",
            player=player,
            state=state,
        )

    async def play_quick(
        self,
        item: MusicItem,
        player: PlayerInfo,
        *,
        radio: bool = False,
        more: list[MusicItem] | None = None,
    ) -> PlayResult:
        """
        Start ``item`` and return soon, also while the player is still waking.

        The outcome is then ``starting``: the start goes on by itself, is
        checked as always, and a failure is told to ``on_late_failure``.
        """
        task = self._hass.async_create_task(
            self.play(item, player, radio=radio, more=more), eager_start=True
        )
        self.starting = task
        done, _ = await asyncio.wait({task}, timeout=self.quick_wait)
        if done:
            return task.result()

        def ended(ended_task: asyncio.Task[PlayResult]) -> None:
            if ended_task.cancelled():
                return
            if (err := ended_task.exception()) is not None:
                result = PlayResult(False, "failed", str(err))
            else:
                result = ended_task.result()
            if not result.ok and self.on_late_failure is not None:
                self.on_late_failure(item, result)

        task.add_done_callback(ended)
        return PlayResult(True, "starting", player=player)

    def when_playing(self, then: Callable[[], object]) -> None:
        """Run ``then`` once the last start has succeeded (now, if it has)."""
        task = self.starting
        if task is None or task.done():
            then()
            return

        def ended(ended_task: asyncio.Task[PlayResult]) -> None:
            if (
                not ended_task.cancelled()
                and ended_task.exception() is None
                and ended_task.result().ok
            ):
                then()

        task.add_done_callback(ended)

    def targets(self, action: str, player: PlayerInfo) -> list[str]:
        """Return every entity one action reaches (the streamer is three players)."""
        eid = player.entity_id
        if action not in _FAN_OUT or eid not in self.streamer:
            return [eid]
        wanted = {
            "pause": _PLAYING,
            "stop": _LIVE,
            "resume": {"paused", "idle"},
        }[action]
        return [eid] + [
            m for m in self.streamer if m != eid and self._state(m) in wanted
        ]

    async def simple(self, action: str, player: PlayerInfo) -> PlayResult:
        """Run pause/resume/stop/next/previous on one player (or the streamer)."""
        eid = player.entity_id
        eids = self.targets(action, player)
        before = self._state(eid)
        if action == "pause" and len(eids) > 1:
            before = "playing"  # a member still plays: not "already paused"
        service, want = {
            "pause": ("media_pause", {"paused"}),
            "resume": ("media_play", _PLAYING),
            "stop": ("media_stop", {"idle", "off", "paused", "standby"}),
            "next": ("media_next_track", _PLAYING),
            "previous": ("media_previous_track", _PLAYING),
        }[action]
        if action == "pause" and before in {"paused", "idle", "off"}:
            return PlayResult(
                True, "already", "Već ne svira.", player=player, state=before
            )
        if action == "resume" and before in _PLAYING:
            return PlayResult(
                True, "already", "Već svira.", player=player, state=before
            )
        # A player that cannot stop (the Cambridge streamer only pauses) is
        # paused instead: "stop" would be refused for the whole call.
        groups = [(service, eids)]
        if action == "stop":
            can = [e for e in eids if self._can_stop(e)]
            # a part that can neither stop nor pause is only a mirror: skipped
            cannot = [e for e in eids if e not in can and self._can_pause(e)]
            groups = [(service, can), ("media_pause", cannot)]
        for svc, group in groups:
            if not group:
                continue
            ok, outcome, detail = await self._call(
                "media_player", svc, group, {}, f"muzika: {action} na {player.name}"
            )
            # A receiver that cannot stop answers the pause with "on", not
            # "paused": the command ran, so that is not a failure.
            fallback = action == "stop" and svc == "media_pause"
            if not ok and not (fallback and outcome == "verification_failed"):
                return self._refused(outcome, detail)
        state = await self._await_state(eid, want)
        if state in want:
            return PlayResult(True, "done", player=player, state=state)
        return PlayResult(
            False,
            "sent",
            f"Poslato ({action}), ali stanje je {state}.",
            player=player,
            state=state,
        )

    async def volume(
        self, player: PlayerInfo, *, level: int | None = None, delta: int | None = None
    ) -> PlayResult:
        """Set the volume (0-100) or change it by ``delta``; verify the level."""
        st = self._hass.states.get(player.entity_id)
        current = float(st.attributes.get("volume_level") or 0.0) if st else 0.0
        target = level if level is not None else round(current * 100) + (delta or 0)
        target = max(0, min(100, target))
        ok, outcome, detail = await self._call(
            "media_player",
            "volume_set",
            [player.entity_id],
            {"volume_level": target / 100},
            f"muzika: glasnoća {target} na {player.name}",
        )
        if not ok:
            return self._refused(outcome, detail)
        await asyncio.sleep(0)
        st2 = self._hass.states.get(player.entity_id)
        got = st2.attributes.get("volume_level") if st2 else None
        if got is not None and abs(float(got) - target / 100) < 0.02:  # noqa: PLR2004
            return PlayResult(True, "done", f"Glasnoća {target}.", player=player)
        return PlayResult(
            True,
            "sent",
            f"Glasnoća poslata ({target}); plejer ne javlja potvrdu.",
            player=player,
        )

    async def flag(self, kind: str, on: bool, player: PlayerInfo) -> PlayResult:  # noqa: FBT001
        """Set shuffle or repeat."""
        if kind == "shuffle":
            ok, outcome, detail = await self._call(
                "media_player",
                "shuffle_set",
                [player.entity_id],
                {"shuffle": on},
                f"muzika: shuffle {on} na {player.name}",
            )
        else:
            ok, outcome, detail = await self._call(
                "media_player",
                "repeat_set",
                [player.entity_id],
                {"repeat": "all" if on else "off"},
                f"muzika: repeat {on} na {player.name}",
            )
        return (
            PlayResult(True, "done", player=player)
            if ok
            else self._refused(outcome, detail)
        )

    async def clear_queue(self, player: PlayerInfo) -> PlayResult:
        """Clear the player's queue."""
        ok, outcome, detail = await self._call(
            "media_player",
            "clear_playlist",
            [player.entity_id],
            {},
            f"muzika: brisanje reda na {player.name}",
        )
        return (
            PlayResult(True, "done", player=player)
            if ok
            else self._refused(outcome, detail)
        )

    async def transfer(self, source: PlayerInfo, target: PlayerInfo) -> PlayResult:
        """Move the queue (and playback) from ``source`` to ``target``."""
        if source.entity_id == target.entity_id:
            return PlayResult(True, "already", "To je isti plejer.", player=target)
        ok, outcome, detail = await self._call(
            "music_assistant",
            "transfer_queue",
            [target.entity_id],
            {"source_player": source.entity_id, "auto_play": True},
            f"muzika: prebacivanje sa {source.name} na {target.name}",
        )
        if not ok:
            return self._refused(outcome, detail)
        state = await self._await_state(target.entity_id, _PLAYING)
        if state in _PLAYING:
            return PlayResult(True, "playing", player=target, state=state)
        return PlayResult(
            False,
            "sent",
            f"Prebacivanje poslato, ali {target.name} ne svira (stanje: {state}).",
            player=target,
            state=state,
        )

    async def stop_all(self) -> PlayResult:
        """Stop every player that is playing or paused."""
        active = [
            p
            for p in self.players()
            if p.available and p.state in {"playing", "buffering", "paused"}
        ]
        if not active:
            return PlayResult(True, "already", "Nigde ne svira.")
        done: list[PlayerInfo] = []
        failed: list[str] = []
        reached: set[str] = set()
        for p in active:
            if p.entity_id in reached:
                continue  # stopped together with the rest of the streamer
            reached.update(self.targets("stop", p))
            r = await self.simple("stop", p)
            if r.ok:
                done.append(p)
            else:
                failed.append(f"{p.name}: {r.message or r.outcome}")
        return PlayResult(
            not failed,
            "done" if not failed else "partial",
            "; ".join(failed),
            players=done,
        )

    async def queue_of(
        self, player: PlayerInfo, limit: int = 10
    ) -> dict[str, Any] | None:
        """Return the player's queue, or None when it cannot be read."""
        try:
            return await self._a.queue(player.entity_id, limit)
        except MusicAssistantError:
            return None
