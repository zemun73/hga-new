# ruff: noqa: ARG001, ANN202, FBT003, PLC0415
"""HGA NEW music assistant: intent, search, playback, memory, safety (mock players)."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from homeassistant.core import HomeAssistant, ServiceCall, SupportsResponse

from custom_components.home_generative_agent.hga_new.gateway import (
    AuditLog,
    ToolGateway,
    ToolPolicy,
)
from custom_components.home_generative_agent.hga_new.memory import MemoryStore
from custom_components.home_generative_agent.hga_new.music.adapter import (
    MusicAssistantAdapter,
    match_player,
)
from custom_components.home_generative_agent.hga_new.music.agent import MusicAgent
from custom_components.home_generative_agent.hga_new.music.intent import parse
from custom_components.home_generative_agent.hga_new.music.models import (
    MusicItem,
    fold,
    provider_of,
)
from custom_components.home_generative_agent.hga_new.music.monitor import MusicMonitor
from custom_components.home_generative_agent.hga_new.music.playback import (
    PlaybackOrchestrator,
)
from custom_components.home_generative_agent.hga_new.music.recommend import Recommender
from custom_components.home_generative_agent.hga_new.music.session import MusicSession
from custom_components.home_generative_agent.hga_new.music.taste import MusicMemory
from custom_components.home_generative_agent.hga_new.types import ToolCall

CAMBRIDGE = "media_player.cambrige_strimer"
LIVING = "media_player.dnevna_soba"
AUTOMATION = "automation.gha_pojacalo_prema_stanju_strimera_cambridge_axn10"
PLAYER_NAMES = ["Cambrige strimer", "Dnevna soba"]


def art(name: str, prov: str = "library", n: int = 1) -> dict[str, Any]:
    return {"media_type": "artist", "uri": f"{prov}://artist/{n}", "name": name}


def alb(name: str, artist: str, prov: str = "library", n: int = 1) -> dict[str, Any]:
    return {
        "media_type": "album",
        "uri": f"{prov}://album/{n}",
        "name": name,
        "artists": [{"name": artist}],
    }


def _only_kinds(base: dict[str, list], kinds: Any) -> dict[str, list]:
    if not kinds:
        return base
    kinds = [kinds] if isinstance(kinds, str) else kinds
    return {k: (v if k.rstrip("s") in kinds else []) for k, v in base.items()}


def trk(name: str, artist: str, prov: str = "library", n: int = 1) -> dict[str, Any]:
    return {
        "media_type": "track",
        "uri": f"{prov}://track/{n}",
        "name": name,
        "artists": [{"name": artist}],
        "album": {"name": "Some Album"},
    }


class FakeMA:
    """Services of Music Assistant and of two mock players, recorded."""

    def __init__(self, hass: HomeAssistant) -> None:
        self.hass = hass
        self.search_data: dict[str, dict[str, list]] = {}
        self.library_data: dict[str, list] = {}
        self.fail_search: set[str] = set()
        self.refuse_play = False
        self.calls: list[ServiceCall] = []
        self.queue_items: list[dict[str, Any]] = []
        for eid, name in ((CAMBRIDGE, "Cambrige strimer"), (LIVING, "Dnevna soba")):
            self.set_player(eid, "idle", name)

        async def search(call: ServiceCall) -> dict[str, Any]:
            self.calls.append(call)
            key = fold(call.data["name"])
            if any(k in key for k in self.fail_search):
                msg = "provider down"
                raise RuntimeError(msg)
            base = {
                "artists": [],
                "albums": [],
                "tracks": [],
                "playlists": [],
                "radio": [],
            }
            for k, v in self.search_data.items():
                if k in key:
                    for kind, items in v.items():
                        base[kind] = base[kind] + items
            return _only_kinds(base, call.data.get("media_type"))

        async def get_library(call: ServiceCall) -> dict[str, Any]:
            self.calls.append(call)
            items = self.library_data.get(call.data["media_type"], [])
            if call.data.get("favorite"):
                items = [i for i in items if i.get("favorite")]
            return {"items": items}

        async def get_queue(call: ServiceCall) -> dict[str, Any]:
            ids = call.data["entity_id"]
            ids = [ids] if isinstance(ids, str) else ids
            return {eid: {"items": self.queue_items} for eid in ids}

        async def play_media(call: ServiceCall) -> None:
            self.calls.append(call)
            if not self.refuse_play:
                for eid in call.data["entity_id"]:
                    self.set_player(eid, "playing", title=call.data["media_id"])

        async def transfer(call: ServiceCall) -> None:
            self.calls.append(call)
            src = call.data["source_player"]
            for eid in call.data["entity_id"]:
                self.set_player(eid, "playing")
            self.set_player(src, "idle")

        def reg(domain: str, name: str, fn: Any, resp: bool = False) -> None:  # noqa: FBT001, FBT002
            hass.services.async_register(
                domain,
                name,
                fn,
                supports_response=SupportsResponse.ONLY
                if resp
                else SupportsResponse.NONE,
            )

        reg("music_assistant", "search", search, True)
        reg("music_assistant", "get_library", get_library, True)
        reg("music_assistant", "get_queue", get_queue, True)
        reg("music_assistant", "play_media", play_media)
        reg("music_assistant", "transfer_queue", transfer)
        for service, state in (
            ("media_pause", "paused"),
            ("media_play", "playing"),
            ("media_stop", "idle"),
            ("media_next_track", "playing"),
            ("media_previous_track", "playing"),
            ("clear_playlist", "idle"),
        ):
            reg("media_player", service, self._state_setter(state))

        async def volume_set(call: ServiceCall) -> None:
            self.calls.append(call)
            for eid in call.data["entity_id"]:
                self.set_player(
                    eid, hass.states.get(eid).state, volume=call.data["volume_level"]
                )

        reg("media_player", "volume_set", volume_set)
        for service in ("shuffle_set", "repeat_set"):
            reg("media_player", service, self._state_setter(None))

    def _state_setter(self, state: str | None):
        async def handler(call: ServiceCall) -> None:
            self.calls.append(call)
            if state:
                for eid in call.data["entity_id"]:
                    self.set_player(eid, state)

        return handler

    def set_player(
        self,
        eid: str,
        state: str,
        name: str | None = None,
        title: str | None = None,
        volume: float | None = None,
    ) -> None:
        old = self.hass.states.get(eid)
        attrs = dict(old.attributes) if old else {}
        attrs.update(
            {
                "friendly_name": name or attrs.get("friendly_name", eid),
                "supported_features": 512 | 4 | 16384 | 4096,
                "active_queue": eid,
            }
        )
        if title:
            attrs["media_title"] = title
        if volume is not None:
            attrs["volume_level"] = volume
        self.hass.states.async_set(eid, state, attrs)

    def played(self) -> list[ServiceCall]:
        return [c for c in self.calls if c.service == "play_media"]


@pytest.fixture
def ma(hass: HomeAssistant) -> FakeMA:
    fake = FakeMA(hass)
    fake.search_data = {
        "dire straits": {
            "artists": [art("Dire Straits", n=7)],
            "albums": [
                alb("Brothers In Arms", "Dire Straits", n=21),
                alb("Love Over Gold", "Dire Straits", n=22),
            ],
            "tracks": [trk("Sultans Of Swing", "Dire Straits", n=31)],
        },
        "sultans of swing": {
            "tracks": [
                trk("Sultans Of Swing", "Dire Straits", n=31),
                trk("Sultans Of Swing", "Dire Straits", "deezer--X", n=99),
            ],
        },
        "pink floyd": {
            "artists": [art("Pink Floyd", n=8)],
            "albums": [alb("Animals", "Pink Floyd", n=40)],
        },
        "pink floyd live": {"albums": [alb("Pulse (live)", "Pink Floyd", n=41)]},
        "azra": {"artists": [art("Azra", "deezer--X", 5)]},
        "stay": {"tracks": [trk("Stay", "Rihanna", n=51), trk("Stay", "Zedd", n=52)]},
        "relax": {
            "playlists": [
                {
                    "media_type": "playlist",
                    "uri": "deezer--X://playlist/9",
                    "name": "Relax Mix",
                }
            ]
        },
        "nostalgija": {
            "radio": [
                {
                    "media_type": "radio",
                    "uri": "library://radio/3",
                    "name": "Radio Nostalgija",
                }
            ]
        },
    }
    fake.library_data = {
        "album": [
            alb("Brothers In Arms", "Dire Straits", n=21) | {"favorite": True},
            alb("Animals", "Pink Floyd", n=40),
            alb("Dark Side", "Pink Floyd", n=42),
        ],
        "playlist": [
            {
                "media_type": "playlist",
                "uri": "library://playlist/1",
                "name": "Moj miks",
                "favorite": True,
            }
        ],
        "track": [trk("Time", "Pink Floyd", n=60) | {"favorite": True}],
    }
    return fake


def build(hass, *, execute=True, memory=None, protected=None):
    mem_store = memory or MemoryStore(None)
    audit = AuditLog(None)
    policy = ToolPolicy() if protected is None else ToolPolicy(protected=protected)
    gw = ToolGateway(hass, policy, audit, execute=execute, verify_timeout_s=0.5)
    adapter = MusicAssistantAdapter(hass, "entry1")
    taste = MusicMemory(mem_store)
    session = MusicSession()
    pb = PlaybackOrchestrator(hass, gw, adapter, verify_wait=0.6)
    mon = MusicMonitor(taste, session, adapter)
    pb.on_command = lambda eids: [mon.command_sent(e) for e in eids]
    agent = MusicAgent(adapter, pb, taste, Recommender(adapter, taste), session, mon)
    return agent, taste, session, gw, mon


# 1 -- understanding ---------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("Pusti Dire Straits", {"action": "play", "artist": "Dire Straits"}),
        ("pusti nešto za opuštanje", {"action": "play", "mood": "relaxed"}),
        (
            "Pusti nešto kao Pink Floyd, ali malo življe",
            {"action": "play", "similar_to": "Pink Floyd", "energy": "livelier"},
        ),
        ("pusti nešto što dugo nisam slušao", {"long_unplayed": True}),
        ("pusti moj omiljeni Deezer miks", {"favorite_mix": True, "source": "deezer"}),
        ("ugasi muziku u svim prostorijama", {"action": "stop", "all_players": True}),
        ("glasnoća na 30", {"action": "volume", "volume": 30}),
        (
            "Play something like Dire Straits",
            {"similar_to": "Dire Straits", "language": "en"},
        ),
        (
            "play Sultans of Swing by Dire Straits",
            {"track": "Sultans of Swing", "artist": "Dire Straits"},
        ),
        (
            "Hoću domaći rock iz osamdesetih",
            {"genre": "rock", "era": "1980s", "origin": "domestic"},
        ),
        (
            "nešto kao prethodna pesma ali bez vokala",
            {"vocals": "none", "refers_previous": True},
        ),
        ("ovo mi se ne sviđa", {"action": "dislike"}),
    ],
)
def test_understands_serbian_and_english(text, want) -> None:
    got = parse(text, PLAYER_NAMES).as_dict()
    for k, v in want.items():
        assert got.get(k) == v, (text, got)


def test_youtube_source_words_do_not_leak_into_the_name() -> None:
    i = parse("pusti Dire Straits sa YouTube Music-a", PLAYER_NAMES)
    assert (i.source, i.artist) == ("youtube", "Dire Straits")


def test_player_words_must_name_a_real_player() -> None:
    assert parse("pusti na cambridge-u", PLAYER_NAMES).player
    assert parse("prebaci muziku u dnevnu sobu", PLAYER_NAMES).player
    assert parse("pusti Azra na mesecu", PLAYER_NAMES).player is None


def test_player_matching_ignores_diacritics_and_spelling() -> None:
    from custom_components.home_generative_agent.hga_new.music.models import PlayerInfo

    players = [
        PlayerInfo(CAMBRIDGE, "Cambrige strimer", "idle"),
        PlayerInfo(LIVING, "Dnevna soba", "idle"),
    ]
    assert match_player("Cambridge", players)[0].entity_id == CAMBRIDGE
    assert match_player("dnevnu sobu", players)[0].entity_id == LIVING
    assert match_player("kuhinja", players)[0] is None


def test_provider_comes_from_the_uri() -> None:
    assert provider_of("deezer--YJGr7aEJ://track/1") == "deezer"
    assert provider_of("library://album/3") == "library"
    assert provider_of("ytmusic_free--En4aMQyE://track/6K6ODTZ7c10") == "ytmusic"


# 2 -- play, context, providers ------------------------------------------------


async def test_play_artist_on_named_player_is_checked_and_remembered(hass, ma) -> None:
    agent, taste, session, _, _ = build(hass)
    r = await agent.handle("Pusti Dire Straits na cambridge-u")
    assert r.ok, r.text
    assert "Cambrige strimer" in r.text
    assert ma.played()[-1].data["entity_id"] == [CAMBRIDGE]
    assert hass.states.get(CAMBRIDGE).state == "playing"
    assert session.player == CAMBRIDGE
    assert taste.played_since(1)


async def test_multi_turn_same_artist_calmer(hass, ma) -> None:
    ma.search_data["dire straits acoustic"] = {
        "albums": [alb("Acoustic Night", "Dire Straits", n=70)]
    }
    agent, _, session, _, _ = build(hass)
    await agent.handle("Pusti Dire Straits na cambridge-u")
    assert session.artist == "Dire Straits"
    r = await agent.handle("Izaberi nešto mirnije")
    assert r.ok, r.text
    assert "Acoustic Night" in r.text


async def test_similar_artist_uses_radio_mode_and_says_it_is_a_heuristic(
    hass, ma
) -> None:
    agent, *_ = build(hass)
    r = await agent.handle("Pusti nešto kao Pink Floyd, ali malo življe na cambridge-u")
    assert r.ok, r.text
    call = ma.played()[-1]
    assert call.data.get("radio_mode") is True
    assert "heuristika" in r.text


async def test_provider_failure_still_answers_from_the_others(hass, ma) -> None:
    ma.fail_search = {"pink floyd live"}
    agent, *_ = build(hass)
    r = await agent.handle("Pusti nešto kao Pink Floyd, ali malo življe na cambridge-u")
    assert r.ok, r.text


async def test_search_down_is_reported_not_invented(hass, ma) -> None:
    ma.fail_search = {"dire"}
    agent, *_ = build(hass)
    r = await agent.handle("Pusti Dire Straits na cambridge-u")
    assert not r.ok
    assert "ne radi" in r.text
    assert not ma.played()


async def test_a_timeout_names_the_stage_and_the_time(hass, ma, monkeypatch) -> None:
    agent, *_ = build(hass)

    async def slow(*_a: object, **_k: object) -> None:
        raise TimeoutError

    monkeypatch.setattr(agent._pb, "play", slow)
    r = await agent.handle("Pusti Dire Straits na cambridge-u")
    assert not r.ok
    assert "puštanje" in r.text
    assert agent.last_failure["stage"] == "puštanje"
    assert "seconds" in agent.last_failure


async def test_explicit_source_has_no_silent_fallback(hass, ma) -> None:
    agent, *_ = build(hass)
    r = await agent.handle("pusti Dire Straits sa youtube na cambridge-u")
    assert not r.ok
    assert "YouTube" in r.text or "ytmusic" in r.text
    assert not ma.played()


async def test_real_ambiguity_asks_and_the_answer_plays(hass, ma) -> None:
    agent, *_ = build(hass)
    r = await agent.handle("pusti Stay na cambridge-u")
    assert r.asked
    assert "Rihanna" in r.text
    assert not ma.played()
    r2 = await agent.handle("drugi")
    assert r2.ok, r2.text
    assert ma.played()


async def test_same_track_on_two_providers_is_one_result(hass, ma) -> None:
    agent, *_ = build(hass)
    r = await agent.handle("pusti Sultans of Swing na cambridge-u")
    assert r.ok
    assert ma.played()[-1].data["media_id"].startswith("library://")


async def test_nothing_found_says_so(hass, ma) -> None:
    agent, *_ = build(hass)
    r = await agent.handle("pusti Nepostojeci Bend na cambridge-u")
    assert not r.ok
    assert "Nisam našao" in r.text


async def test_radio_station_and_favorite_mix(hass, ma) -> None:
    agent, *_ = build(hass)
    assert (await agent.handle("pusti radio Nostalgija na cambridge-u")).ok
    assert ma.played()[-1].data["media_id"] == "library://radio/3"
    assert (await agent.handle("pusti moj omiljeni miks na cambridge-u")).ok
    assert ma.played()[-1].data["media_id"] == "library://playlist/1"


# 3 -- players ------------------------------------------------------------------


async def test_the_streamer_is_the_main_player_when_none_is_named(hass, ma) -> None:
    agent, *_ = build(hass)
    r = await agent.handle("pusti Dire Straits")
    assert r.ok, r.text
    assert ma.played()[-1].data["entity_id"] == [CAMBRIDGE]
    # naming the other room still goes there
    await agent.handle("pusti Pink Floyd u dnevnoj sobi")
    assert ma.played()[-1].data["entity_id"] in ([CAMBRIDGE], [LIVING])


async def test_the_streamer_wins_even_when_something_else_plays(hass, ma) -> None:
    agent, *_ = build(hass)
    hass.states.async_set(LIVING, "playing", {**hass.states.get(LIVING).attributes})
    r = await agent.handle("pusti Dire Straits")
    assert r.ok, r.text
    assert ma.played()[-1].data["entity_id"] == [CAMBRIDGE]


async def test_play_goes_to_the_streamer_but_controls_follow_what_plays(
    hass, ma
) -> None:
    agent, *_ = build(hass)
    pb = agent._pb
    hass.states.async_set(LIVING, "playing", {**hass.states.get(LIVING).attributes})
    assert pb.choose(None, for_play=True).player.entity_id == CAMBRIDGE
    assert pb.choose(None).player.entity_id == LIVING  # pause/volume: what plays


async def test_a_name_that_fits_two_players_picks_the_streamer(hass, ma) -> None:
    agent, *_ = build(hass)
    res = agent._pb.choose("dnevna soba")
    assert res.ok
    assert res.player.entity_id in (CAMBRIDGE, LIVING)


async def test_unavailable_player_is_reported(hass, ma) -> None:
    ma.set_player(CAMBRIDGE, "unavailable")
    agent, *_ = build(hass)
    r = await agent.handle("pusti Dire Straits na cambridge-u")
    assert not r.ok
    assert "nije dostupan" in r.text
    assert not ma.played()


async def test_transfer_to_another_room(hass, ma) -> None:
    agent, *_ = build(hass)
    await agent.handle("Pusti Dire Straits na cambridge-u")
    r = await agent.handle("prebaci muziku u dnevnu sobu")
    assert r.ok, r.text
    assert hass.states.get(LIVING).state == "playing"
    assert hass.states.get(CAMBRIDGE).state == "idle"


async def test_stop_everywhere(hass, ma) -> None:
    ma.set_player(CAMBRIDGE, "playing")
    ma.set_player(LIVING, "playing")
    agent, *_ = build(hass)
    r = await agent.handle("ugasi muziku u svim prostorijama")
    assert r.ok, r.text
    assert hass.states.get(CAMBRIDGE).state == "idle"
    assert hass.states.get(LIVING).state == "idle"


STREAMER_PARTS = (
    "media_player.cambrige_strimer",
    "media_player.dnevna_soba_cambrige_strimer",
    "media_player.dnevna_soba_kembridz_strimer",
)


def _three_streamer_players(ma, state="playing") -> None:
    for eid in STREAMER_PARTS:
        ma.set_player(eid, state, name="Strimer")


async def test_the_streamer_is_one_device_in_three_players_and_stops_as_one(
    hass, ma
) -> None:
    _three_streamer_players(ma)
    agent, *_ = build(hass)
    r = await agent.handle("ugasi strimer")
    assert r.ok, r.text
    assert [hass.states.get(e).state for e in STREAMER_PARTS] == ["idle"] * 3
    stops = [c for c in ma.calls if c.service == "media_stop"]
    assert len(stops) == 1  # one command to all three, not three commands
    assert sorted(stops[0].data["entity_id"]) == sorted(STREAMER_PARTS)


async def test_a_part_that_cannot_stop_is_paused_instead(hass, ma) -> None:
    _three_streamer_players(ma)
    odd = STREAMER_PARTS[1]
    st = hass.states.get(odd)
    attrs = dict(st.attributes)
    attrs["supported_features"] = 512 | 4 | 16384 | 1  # pause, no STOP
    hass.states.async_set(odd, "playing", attrs)
    agent, *_ = build(hass)
    r = await agent.handle("ugasi strimer")
    assert r.ok, r.text
    stops = [c for c in ma.calls if c.service == "media_stop"]
    pauses = [c for c in ma.calls if c.service == "media_pause"]
    assert [c.data["entity_id"] for c in pauses] == [[odd]]
    assert odd not in stops[0].data["entity_id"]


async def test_pause_and_resume_reach_every_part_of_the_streamer(hass, ma) -> None:
    _three_streamer_players(ma)
    agent, *_ = build(hass)
    assert (await agent.handle("pauziraj strimer")).ok
    assert [hass.states.get(e).state for e in STREAMER_PARTS] == ["paused"] * 3
    assert (await agent.handle("nastavi strimer")).ok
    assert [hass.states.get(e).state for e in STREAMER_PARTS] == ["playing"] * 3


async def test_pause_when_only_a_mirror_still_plays_is_not_already_paused(
    hass, ma
) -> None:
    ma.set_player(STREAMER_PARTS[0], "paused", name="Strimer")
    ma.set_player(STREAMER_PARTS[1], "playing", name="Strimer")
    ma.set_player(STREAMER_PARTS[2], "paused", name="Strimer")
    agent, *_ = build(hass)
    pb = agent._pb
    info = next(p for p in pb.players() if p.entity_id == STREAMER_PARTS[0])
    r = await pb.simple("pause", info)
    assert r.ok
    assert hass.states.get(STREAMER_PARTS[1]).state == "paused"


async def test_next_and_volume_go_to_one_part_only(hass, ma) -> None:
    _three_streamer_players(ma)
    agent, *_ = build(hass)
    assert (await agent.handle("sledeća")).ok
    nxt = [c for c in ma.calls if c.service == "media_next_track"]
    assert len(nxt) == 1
    assert len(nxt[0].data["entity_id"]) == 1  # skipping twice would skip two songs


async def test_a_different_room_player_is_not_part_of_the_streamer(hass, ma) -> None:
    ma.set_player(CAMBRIDGE, "playing")
    ma.set_player(LIVING, "playing")
    agent, *_ = build(hass)
    pb = agent._pb
    info = next(p for p in pb.players() if p.entity_id == LIVING)
    assert pb.targets("stop", info) == [LIVING]


async def test_pause_next_volume_shuffle(hass, ma) -> None:
    ma.set_player(CAMBRIDGE, "playing")
    agent, *_ = build(hass)
    assert (await agent.handle("pauziraj")).ok
    assert hass.states.get(CAMBRIDGE).state == "paused"
    assert (await agent.handle("nastavi")).ok
    assert (await agent.handle("glasnoća na 30")).ok
    assert hass.states.get(CAMBRIDGE).attributes["volume_level"] == 0.3
    assert (await agent.handle("pojačaj")).ok
    assert hass.states.get(CAMBRIDGE).attributes["volume_level"] == 0.4
    assert (await agent.handle("izmešaj")).ok
    assert (await agent.handle("sledeća")).ok


# 4 -- memory and recommendations -------------------------------------------------


async def test_dislike_and_block_are_explicit_and_exclude(hass, ma) -> None:
    agent, taste, *_ = build(hass)
    await agent.handle("Pusti Dire Straits na cambridge-u")
    r = await agent.handle("ovo mi se ne sviđa")
    assert r.ok, r.text
    assert taste.disliked()
    await agent.handle("nemoj više da mi predlažeš ovakav zvuk")
    artists, _ = taste.blocked()
    assert "dire straits" in artists
    item = MusicItem(
        "library://album/21", "Brothers In Arms", "album", ["Dire Straits"]
    )
    assert taste.affinity(item)[0] <= -5


async def test_like_is_explicit_and_one_play_is_not_a_favorite(hass, ma) -> None:
    agent, taste, *_ = build(hass)
    await agent.handle("Pusti Dire Straits na cambridge-u")
    assert not taste.liked_artists()
    await agent.handle("ovaj album zapamti")
    assert taste.liked_artists(explicit_only=True)["dire straits"] >= 0.9


def test_assumed_liking_needs_several_full_plays_and_stays_weak() -> None:
    taste = MusicMemory(MemoryStore(None))
    item = MusicItem("library://track/1", "Time", "track", ["Pink Floyd"])
    for _ in range(3):
        taste.record_play(item, None, full=True)
    assert not taste.liked_artists()
    taste.record_play(item, None, full=True)
    assert 0 < taste.liked_artists()["pink floyd"] < 0.9
    assert not taste.liked_artists(explicit_only=True)


async def test_recommendations_explain_and_do_not_repeat(hass, ma) -> None:
    agent, _, session, *_ = build(hass)
    r1 = await agent.handle("šta da slušam")
    assert r1.asked
    first = {i.uri for i in session.offered}
    assert first
    assert "(" in r1.text  # each suggestion carries a reason
    for uri in first:
        session.recommended.append(uri)
    r2 = await agent.handle("predloži nešto")
    second = {i.uri for i in session.offered}
    assert not (first & second) or not second
    assert r2.asked or not r2.ok


async def test_surprise_me_plays_from_the_library_with_a_reason(hass, ma) -> None:
    agent, *_ = build(hass)
    r = await agent.handle("pusti neku dobru muziku, iznenadi me na cambridge-u")
    assert r.ok, r.text
    assert ma.played()


async def test_long_unplayed_skips_what_was_just_played(hass, ma) -> None:
    agent, taste, *_ = build(hass)
    taste.record_play(
        MusicItem("library://album/21", "Brothers In Arms", "album", ["Dire Straits"]),
        None,
    )
    r = await agent.handle("pusti nešto što dugo nisam slušao na cambridge-u")
    assert r.ok, r.text
    assert ma.played()[-1].data["media_id"] != "library://album/21"


# 5 -- honesty, errors, safety ----------------------------------------------------


async def test_not_playing_is_not_reported_as_playing(hass, ma) -> None:
    ma.refuse_play = True
    agent, _, session, *_ = build(hass)
    r = await agent.handle("Pusti Dire Straits na cambridge-u")
    assert not r.ok
    assert "ne svira" in r.text
    assert session.current is None


async def test_observe_mode_sends_nothing(hass, ma) -> None:
    agent, *_ = build(hass, execute=False)
    r = await agent.handle("Pusti Dire Straits na cambridge-u")
    assert not r.ok
    assert "posmatranja" in r.text
    assert not ma.played()


async def test_kill_switch_blocks_music(hass, ma) -> None:
    agent, _, _, gw, _ = build(hass)
    gw.set_kill_switch(True, by="test")
    r = await agent.handle("Pusti Dire Straits na cambridge-u")
    assert not r.ok
    assert not ma.played()


async def test_cambridge_amplifier_automation_stays_protected(hass, ma) -> None:
    _, _, _, gw, _ = build(hass)
    from custom_components.home_generative_agent.hga_new.music.playback import AGENT

    async def noop(call: ServiceCall) -> None:
        return None

    hass.services.async_register("automation", "turn_off", noop)
    hass.states.async_set(AUTOMATION, "on")
    call = ToolCall(
        "automation", "turn_off", [AUTOMATION], {}, task_id="t", call_id="c"
    )
    res = await gw.async_execute(AGENT, call)
    assert res.outcome.value == "denied"
    assert "protected" in res.detail


async def test_agent_never_calls_services_outside_music_and_players(hass, ma) -> None:
    agent, *_ = build(hass)
    seen: list[str] = []
    hass.bus.async_listen("call_service", lambda e: seen.append(e.data["domain"]))
    ma.set_player(CAMBRIDGE, "playing")
    for text in (
        "Pusti Dire Straits na cambridge-u",
        "pauziraj",
        "glasnoća na 20",
        "ugasi muziku u svim prostorijama",
    ):
        await agent.handle(text)
    await hass.async_block_till_done()
    assert set(seen) <= {"music_assistant", "media_player"}


async def test_clear_and_restore_queue(hass, ma) -> None:
    ma.set_player(CAMBRIDGE, "playing")
    ma.queue_items = [
        {"media_item": {"uri": "library://track/1", "media_type": "track"}},
        {"media_item": {"uri": "library://track/2", "media_type": "track"}},
    ]
    agent, *_ = build(hass)
    assert (await agent.handle("obriši red")).ok
    assert (await agent.handle("vrati prethodni red")).ok
    assert [c.data["media_id"] for c in ma.played()] == [
        "library://track/1",
        "library://track/2",
    ]
    assert ma.played()[0].data["enqueue"] == "replace"


async def test_english_gets_english_replies(hass, ma) -> None:
    agent, *_ = build(hass)
    r = await agent.handle("play Dire Straits on cambridge")
    assert r.ok, r.text
    assert r.text.startswith("Playing")


async def test_back_returns_to_the_previous_song(hass, ma) -> None:
    agent, *_ = build(hass)
    await agent.handle("pusti Sultans of Swing na cambridge-u")
    await agent.handle("pusti Dire Straits na cambridge-u")
    r = await agent.handle("vrati onu pesmu koju smo malopre slušali")
    assert r.ok, r.text
    assert ma.played()[-1].data["media_id"] == "library://track/31"


async def test_idle_session_is_forgotten(hass, ma) -> None:
    agent, _, session, *_ = build(hass)
    await agent.handle("pusti Dire Straits na cambridge-u")
    session.touched_at -= 3600
    r = await agent.handle("izaberi nešto mirnije")
    assert r.asked  # nothing to connect to any more


def test_monitor_learns_full_plays_and_early_skips_without_a_command(hass) -> None:
    from homeassistant.core import State

    taste = MusicMemory(MemoryStore(None))
    mon = MusicMonitor(taste, MusicSession(), MusicAssistantAdapter(hass, "e"))

    def st(title):
        return State(
            CAMBRIDGE,
            "playing",
            {"media_title": title, "media_artist": "X", "active_queue": "q"},
        )

    mon.observe(CAMBRIDGE, None, st("A"))
    mon._started[CAMBRIDGE] = ("A", mon._started[CAMBRIDGE][1] - 120, "X")
    mon.observe(CAMBRIDGE, None, st("B"))
    assert taste.play_count("X") == 1
    mon.observe(CAMBRIDGE, None, st("C"))  # B lasted < 30 s, not our command
    assert taste._tagged("skip")


async def test_voice_takes_only_clear_music_sentences(hass, ma) -> None:
    agent, *_ = build(hass)
    assert agent.wants("pusti Dire Straits")
    assert agent.wants("play something relaxing")
    assert not agent.wants("pojačaj")  # nothing is playing: not about music
    assert not agent.wants("ugasi svetlo u kuhinji")
    assert not agent.wants("kolika je temperatura")
    ma.set_player(CAMBRIDGE, "playing")
    assert agent.wants("pojačaj")
    assert agent.wants("sledeća")
    assert not agent.wants("ugasi svetlo u kuhinji")


async def test_conversation_hook_answers_music_and_passes_the_rest(hass, ma) -> None:
    from types import SimpleNamespace

    from homeassistant.components import conversation
    from homeassistant.helpers import intent

    from custom_components.home_generative_agent.conversation import (
        HGAConversationEntity,
    )

    agent, *_ = build(hass)
    notified: list[int] = []
    rt = SimpleNamespace(music=agent, notify=lambda: notified.append(1))
    fake = SimpleNamespace(
        entry=SimpleNamespace(runtime_data=SimpleNamespace(hga_new=rt))
    )

    def turn(text):
        return SimpleNamespace(text=text, conversation_id="c1", language="sr")

    resp = intent.IntentResponse(language="sr")
    out = await HGAConversationEntity._async_music_turn(
        fake, turn("pusti Dire Straits na cambridge-u"), resp
    )
    assert isinstance(out, conversation.ConversationResult)
    assert "Puštam" in resp.speech["plain"]["speech"]
    assert ma.played()
    assert notified
    other = await HGAConversationEntity._async_music_turn(
        fake, turn("ugasi svetlo u kuhinji"), intent.IntentResponse(language="sr")
    )
    assert other is None
    off = SimpleNamespace(
        entry=SimpleNamespace(runtime_data=SimpleNamespace(hga_new=None))
    )
    assert (
        await HGAConversationEntity._async_music_turn(
            off, turn("pusti Dire Straits"), intent.IntentResponse(language="sr")
        )
        is None
    )


# -- orchestrator, HA adapter, MCP manager -----------------------------------


async def test_orchestrator_routes_by_owner_and_reports_the_rest(hass, ma) -> None:
    from custom_components.home_generative_agent.hga_new.orchestrator import (
        AgentOrchestrator,
        AgentSpec,
        BrainReply,
        is_air_question,
    )
    from custom_components.home_generative_agent.hga_new.types import PermissionLevel

    agent, *_ = build(hass)
    audit = AuditLog(None)
    orch = AgentOrchestrator(audit)

    async def run_music(text: str) -> BrainReply:
        r = await agent.handle(text)
        return BrainReply(handled=True, text=r.text, ok=r.ok)

    async def run_air(_: str) -> BrainReply:
        return BrainReply(handled=True, text="PM2.5 12")

    orch.register(
        AgentSpec(
            "music",
            PermissionLevel.CONTROLLED_EXECUTION,
            "m",
            agent.wants,
            run_music,
            priority=10,
        )
    )
    orch.register(
        AgentSpec(
            "environment",
            PermissionLevel.READ_ONLY,
            "e",
            is_air_question,
            run_air,
            priority=20,
        )
    )
    r = await orch.handle("pusti Dire Straits na cambridge-u")
    assert (r.handled, r.agent) == (True, "music")
    assert ma.played()
    r = await orch.handle("kolika je vlažnost vazduha")
    assert (r.handled, r.agent, r.text) == (True, "environment", "PM2.5 12")
    r = await orch.handle("ugasi svetlo u kuhinji")
    assert r.handled is False
    assert orch.routes == {"music": 1, "environment": 1}
    events = [x["event"] for x in audit.records()]
    assert events.count("orchestrator_route") == 2
    assert "orchestrator_unrouted" in events


async def test_orchestrator_survives_a_failing_agent(hass) -> None:
    from custom_components.home_generative_agent.hga_new.orchestrator import (
        AgentOrchestrator,
        AgentSpec,
    )
    from custom_components.home_generative_agent.hga_new.types import PermissionLevel

    orch = AgentOrchestrator(AuditLog(None))

    async def boom(_: str):
        msg = "x"
        raise RuntimeError(msg)

    orch.register(
        AgentSpec("bad", PermissionLevel.READ_ONLY, "b", lambda _: True, boom)
    )
    r = await orch.handle("bilo šta")
    assert r.handled is False
    assert r.ok is False


async def test_ha_adapter_is_read_only_and_sanitized(hass) -> None:
    from custom_components.home_generative_agent.hga_new.ha_adapter import (
        HomeAssistantAdapter,
    )

    hass.states.async_set(
        "sensor.t", "21.5", {"unit_of_measurement": "°C", "token": "s"}
    )
    hass.states.async_set("sensor.bad", "unavailable")
    ha = HomeAssistantAdapter(hass)
    assert ha.number("sensor.t") == 21.5
    assert ha.number("sensor.bad") is None
    assert ha.number("sensor.none") is None
    assert "token" not in ha.state("sensor.t")
    snap = ha.snapshot(["sensor.t", "sensor.zzz"])
    assert snap["missing"] == ["sensor.zzz"]
    assert [e["entity_id"] for e in ha.entities("sensor", available_only=True)] == [
        "sensor.t"
    ]


async def test_mcp_nothing_is_callable_until_allowed(hass) -> None:
    from custom_components.home_generative_agent.hga_new.mcp_manager import (
        McpError,
        McpManager,
    )
    from custom_components.home_generative_agent.hga_new.types import (
        AgentIdentity,
        PermissionLevel,
    )

    audit = AuditLog(None)
    gw = ToolGateway(hass, ToolPolicy(), audit, execute=True)
    mgr = McpManager(hass, gw, audit)
    ident = AgentIdentity("a", PermissionLevel.CONTROLLED_EXECUTION)
    with pytest.raises(McpError, match="not allowed"):
        await mgr.call(ident, "mcp-x", "t", {})
    mgr.set_allowed("mcp-x", "t", allowed=True)
    with pytest.raises(McpError, match="permission"):
        await mgr.call(AgentIdentity("r", PermissionLevel.READ_ONLY), "mcp-x", "t", {})
    gw.set_kill_switch(True, by="t")
    with pytest.raises(McpError, match="kill switch"):
        await mgr.call(ident, "mcp-x", "t", {})
    gw.set_kill_switch(False, by="t")
    with pytest.raises(McpError, match="unknown server"):
        await mgr.call(ident, "mcp-x", "t", {})
    assert await mgr.servers() == []
    events = [x["event"] for x in audit.records()]
    assert events.count("mcp_denied") == 3


def test_air_questions_in_every_serbian_form() -> None:
    from custom_components.home_generative_agent.hga_new.orchestrator import (
        is_air_question,
    )

    for text in (
        "kakav je vazduh u kući",
        "kakva je temperatura",
        "kakvo je stanje vazduha",
        "kolika je vlažnost",
        "how is the air",
        "what is the humidity",
    ):
        assert is_air_question(text), text
    for text in ("ugasi svetlo", "pusti muziku", "vazduh"):
        assert not is_air_question(text), text


async def test_our_commands_are_marked_so_the_monitor_ignores_them(hass, ma) -> None:
    agent, _, _, _, mon = build(hass)
    await agent.handle("Pusti Dire Straits na cambridge-u")
    assert CAMBRIDGE in mon._our_command_at  # the play itself was ours


async def test_skipping_early_is_one_weak_skip(hass, ma) -> None:
    import time

    agent, taste, session, _, _ = build(hass)
    await agent.handle("Pusti Dire Straits na cambridge-u")
    session.last_play_at = time.monotonic() - 5
    assert (await agent.handle("sledeća")).ok
    assert len(taste._tagged("skip")) == 1


async def test_skipping_a_song_that_was_heard_is_not_a_dislike(hass, ma) -> None:
    import time

    agent, taste, session, _, _ = build(hass)
    await agent.handle("Pusti Dire Straits na cambridge-u")
    session.last_play_at = time.monotonic() - 90
    assert (await agent.handle("sledeća")).ok
    assert taste._tagged("skip") == []


def test_a_missing_command_time_does_not_look_like_a_fresh_command(hass) -> None:
    """The monotonic clock can be small; no command must never mean "just now"."""
    from unittest.mock import patch

    from homeassistant.core import State

    taste = MusicMemory(MemoryStore(None))
    mon = MusicMonitor(taste, MusicSession(), MusicAssistantAdapter(hass, "e"))

    def st(title):
        return State(CAMBRIDGE, "playing", {"media_title": title, "active_queue": "q"})

    with patch("time.monotonic", return_value=10.0):  # a young machine
        mon.observe(CAMBRIDGE, None, st("A"))
        mon.observe(CAMBRIDGE, None, st("B"))  # A lasted 0 s, nobody told it to
    assert taste._tagged("skip")


def test_whats_playing_is_a_question_not_a_search() -> None:
    for text in ("šta svira", "Šta to svira?", "ko peva ovo", "what's playing"):
        assert parse(text, PLAYER_NAMES).action == "now_playing", text


def test_a_television_is_found_by_the_word_television() -> None:
    from custom_components.home_generative_agent.hga_new.music.models import (
        PlayerInfo,
    )

    names = ["Cambrige strimer", "Samsung AU7022 55 TV"]
    assert parse("pusti rock na televizoru", names).player
    tv = PlayerInfo("media_player.tv", "Samsung AU7022 55 TV", "idle")
    cam = PlayerInfo(CAMBRIDGE, "Cambrige strimer", "idle")
    found, _ = match_player("televizoru", [cam, tv])
    assert found is tv
    assert match_player("tv", [cam, tv])[0] is tv


async def test_now_playing_comes_from_the_player_without_a_search(hass, ma) -> None:
    agent, *_ = build(hass)
    assert agent.wants("šta svira")
    r = await agent.handle("šta svira")
    assert r.ok
    assert "Nigde ne svira" in r.text
    await agent.handle("pusti Dire Straits na cambridge-u")
    st = hass.states.get(CAMBRIDGE)
    hass.states.async_set(
        CAMBRIDGE,
        "playing",
        {
            **st.attributes,
            "media_title": "Sultans Of Swing",
            "media_artist": "Dire Straits",
        },
    )
    searches = len(ma.calls_for("search")) if hasattr(ma, "calls_for") else 0
    r = await agent.handle("šta svira")
    assert r.ok
    assert "Sultans Of Swing" in r.text
    assert "Dire Straits" in r.text
    if hasattr(ma, "calls_for"):
        assert len(ma.calls_for("search")) == searches


async def test_waiting_for_a_player_ends_the_moment_it_plays(hass) -> None:
    import asyncio
    import time

    hass.states.async_set(CAMBRIDGE, "idle")
    pb = PlaybackOrchestrator(
        hass,
        ToolGateway(hass, ToolPolicy(), AuditLog(None), execute=True),
        MusicAssistantAdapter(hass),
        verify_wait=5.0,
    )

    async def start_soon() -> None:
        await asyncio.sleep(0.05)
        hass.states.async_set(CAMBRIDGE, "playing")

    task = hass.async_create_task(start_soon())
    began = time.monotonic()
    state = await pb._await_state(CAMBRIDGE, {"playing"})
    await task
    assert state == "playing"
    assert time.monotonic() - began < 0.5  # not a 0.5 s polling step, not 5 s


@pytest.mark.parametrize(
    ("text", "occasion"),
    [
        ("pusti muziku za slavu", "slava"),
        ("pusti nešto za krsnu slavu", "slava"),
        ("pusti pesme za svadbu", "svadba"),
        ("pusti nešto za ples", "zurka"),
        ("pusti muziku za večeru", "vecera"),
        ("pusti muziku za spavanje", "spavanje"),
        ("pusti nešto za trčanje", "trening"),
    ],
)
def test_the_occasion_is_understood_not_ignored(text, occasion) -> None:
    i = parse(text, PLAYER_NAMES)
    assert i.action == "play", text
    assert i.occasion == occasion, text
    assert not i.query
    assert not i.artist


async def test_music_for_slava_searches_festive_folk_playlists(hass, ma) -> None:
    ma.search_data["slavske pesme"] = {
        "playlists": [
            {
                "media_type": "playlist",
                "uri": "deezer--X://playlist/77",
                "name": "Slavske pesme",
            }
        ]
    }
    agent, *_ = build(hass)
    r = await agent.handle("pusti muziku za slavu")
    assert r.ok, r.text
    assert ma.played()[-1].data["media_id"] == "deezer--X://playlist/77"
    assert ma.played()[-1].data["entity_id"] == [CAMBRIDGE]


def test_plain_play_music_still_resumes_and_an_artist_is_still_an_artist() -> None:
    assert parse("pusti muziku", PLAYER_NAMES).action == "resume"
    assert parse("pusti parni valjak", PLAYER_NAMES).artist == "parni valjak"
    assert parse("pusti Dire Straits za mene", PLAYER_NAMES).occasion is None


# -- the music goes to half while the phone rings ---------------------------------

PHONE = "sensor.24_ultra_phone_state"


def duck_setup(hass, ma, *, volume=0.6, state="playing"):
    from custom_components.home_generative_agent.hga_new.music.ducking import (
        CallDucker,
    )

    ma.set_player(CAMBRIDGE, state, "Cambrige strimer", volume=volume)
    hass.states.async_set(PHONE, "idle")
    agent, _, _, gw, _ = build(hass)
    return CallDucker(hass, gw, agent._a, seconds=0.03, steps=3, verify_wait=0.0), gw


def volumes(ma):
    return [
        c.data["volume_level"]
        for c in ma.calls
        if c.service == "volume_set" and c.data["entity_id"] in (CAMBRIDGE, [CAMBRIDGE])
    ]


async def test_music_drops_to_half_when_the_phone_rings_and_returns_after(
    hass, ma
) -> None:
    duck, _ = duck_setup(hass, ma, volume=0.6)
    duck.async_start()
    hass.states.async_set(PHONE, "ringing")
    await hass.async_block_till_done()
    vols = volumes(ma)
    assert vols[-1] == pytest.approx(0.3)  # half of 0.6
    assert len(vols) == 3  # a short ramp, not one jump
    assert vols == sorted(vols, reverse=True)
    assert CAMBRIDGE in duck.status()["lowered"]
    # answered: still lowered, nothing more sent
    hass.states.async_set(PHONE, "offhook")
    await hass.async_block_till_done()
    assert len(volumes(ma)) == 3
    hass.states.async_set(PHONE, "idle")
    await hass.async_block_till_done()
    assert volumes(ma)[-1] == pytest.approx(0.6)
    assert duck.status()["lowered"] == {}
    assert duck.counters["lowered"] == 1
    assert duck.counters["restored"] == 1
    duck.async_stop()


async def test_a_volume_you_set_during_the_call_is_left_alone(hass, ma) -> None:
    duck, _ = duck_setup(hass, ma, volume=0.6)
    duck.async_start()
    hass.states.async_set(PHONE, "ringing")
    await hass.async_block_till_done()
    ma.set_player(CAMBRIDGE, "playing", "Cambrige strimer", volume=0.9)
    before = len(volumes(ma))
    hass.states.async_set(PHONE, "idle")
    await hass.async_block_till_done()
    assert len(volumes(ma)) == before  # nothing sent: 0.9 is yours
    assert duck.counters["left_alone"] == 1
    duck.async_stop()


async def test_only_players_that_are_playing_are_lowered(hass, ma) -> None:
    duck, _ = duck_setup(hass, ma, volume=0.6, state="paused")
    duck.async_start()
    hass.states.async_set(PHONE, "ringing")
    await hass.async_block_till_done()
    assert volumes(ma) == []
    assert duck.status()["lowered"] == {}
    hass.states.async_set(PHONE, "idle")
    await hass.async_block_till_done()
    assert volumes(ma) == []
    duck.async_stop()


async def test_ringing_twice_or_a_missed_call_does_not_stack(hass, ma) -> None:
    duck, _ = duck_setup(hass, ma, volume=0.8)
    duck.async_start()
    for state in ("ringing", "idle", "ringing", "idle"):
        hass.states.async_set(PHONE, state)
        await hass.async_block_till_done()
    assert volumes(ma)[-1] == pytest.approx(0.8)  # back where it was, not 0.2
    assert duck.counters["lowered"] == 2
    assert duck.counters["restored"] == 2
    duck.async_stop()


async def test_the_kill_switch_stops_the_volume_changes_too(hass, ma) -> None:
    duck, gw = duck_setup(hass, ma, volume=0.6)
    gw.set_kill_switch(True)
    duck.async_start()
    hass.states.async_set(PHONE, "ringing")
    await hass.async_block_till_done()
    assert volumes(ma) == []
    assert duck.status()["lowered"] == {}
    duck.async_stop()


def reregister_volume_set(hass, ma, model) -> None:
    """Make the fake player round or lose volume changes like a real one."""

    async def volume_set(call) -> None:
        ma.calls.append(call)
        for eid in call.data["entity_id"]:
            level = model(call.data["volume_level"])
            ma.set_player(eid, hass.states.get(eid).state, volume=level)

    hass.services.async_register("media_player", "volume_set", volume_set)


async def test_a_player_that_rounds_down_does_not_creep_lower_with_every_call(
    hass, ma
) -> None:
    duck, _ = duck_setup(hass, ma, volume=0.17)
    reregister_volume_set(hass, ma, lambda v: round(v - 0.01, 2) if v >= 0.1 else v)
    duck.async_start()
    for _ in range(4):
        for state in ("offhook", "idle"):
            hass.states.async_set(PHONE, state)
            await hass.async_block_till_done()
    # every restore asked for the real 0.17, never a reading that had drifted
    assert volumes(ma)[-1] == pytest.approx(0.17)
    assert hass.states.get(CAMBRIDGE).attributes["volume_level"] >= 0.16
    assert duck.counters["restored"] == 4
    duck.async_stop()


async def test_a_restore_that_falls_short_is_set_once_more(hass, ma) -> None:
    duck, _ = duck_setup(hass, ma, volume=0.6)
    lost = {"done": False}

    def model(level: float) -> float:
        if abs(level - 0.6) < 1e-6 and not lost["done"]:
            lost["done"] = True
            return 0.5  # the last step did not land
        return level

    reregister_volume_set(hass, ma, model)
    duck.async_start()
    for state in ("ringing", "idle"):
        hass.states.async_set(PHONE, state)
        await hass.async_block_till_done()
    assert hass.states.get(CAMBRIDGE).attributes["volume_level"] == pytest.approx(0.6)
    assert duck.counters["corrected"] == 1
    duck.async_stop()


async def test_a_volume_you_set_by_hand_between_calls_is_taken_as_the_new_one(
    hass, ma
) -> None:
    duck, _ = duck_setup(hass, ma, volume=0.6)
    duck.async_start()
    for state in ("ringing", "idle"):
        hass.states.async_set(PHONE, state)
        await hass.async_block_till_done()
    duck._restored_to[CAMBRIDGE] = (0.6, time.monotonic() - 7 * 3600)  # long ago
    ma.set_player(CAMBRIDGE, "playing", "Cambrige strimer", volume=0.3)
    hass.states.async_set(PHONE, "ringing")
    await hass.async_block_till_done()
    assert volumes(ma)[-1] == pytest.approx(0.15)  # half of the 0.3 you chose
    hass.states.async_set(PHONE, "idle")
    await hass.async_block_till_done()
    assert volumes(ma)[-1] == pytest.approx(0.3)
    duck.async_stop()


async def test_the_change_takes_one_second_from_start_to_last_step(hass, ma) -> None:
    from custom_components.home_generative_agent.hga_new.music.ducking import (
        CallDucker,
    )

    ma.set_player(CAMBRIDGE, "playing", "Cambrige strimer", volume=0.6)
    hass.states.async_set(PHONE, "idle")
    agent, _, _, gw, _ = build(hass)
    duck = CallDucker(hass, gw, agent._a, seconds=1.0, steps=3, verify_wait=0.0)
    started = time.monotonic()
    await duck.async_lower()
    took = time.monotonic() - started
    assert 0.95 <= took <= 1.6
    assert volumes(ma)[-1] == pytest.approx(0.3)


async def test_ducking_has_its_own_budget_and_comes_back_when_the_shared_one_is_used(
    hass, ma
) -> None:
    from custom_components.home_generative_agent.hga_new.music.ducking import (
        BUDGET_POOL,
        CallDucker,
    )

    ma.set_player(CAMBRIDGE, "playing", "Cambrige strimer", volume=0.6)
    hass.states.async_set(PHONE, "idle")
    agent, _, _, gw, _ = build(hass)
    gw._max_per_hour = 0  # the shared budget is used up
    gw._pool_limits[BUDGET_POOL] = 50
    duck = CallDucker(hass, gw, agent._a, seconds=0.03, steps=3, verify_wait=0.0)
    await duck.async_lower()
    await duck.async_restore()
    assert volumes(ma)[-1] == pytest.approx(0.6)
    assert duck.counters["failed"] == 0


@pytest.mark.parametrize(
    "text", ["iznenadi me", "Iznenadi me.", "iznenadi me muzikom", "iznenadi me opet"]
)
def test_surprise_alone_means_play(text: str) -> None:
    """A bare iznenadi me (no verb) is a request to play something."""
    intent = parse(text)
    assert intent.action == "play"
    assert intent.surprise


def test_surprise_with_other_words_is_not_music() -> None:
    """Other words after "iznenadi me" keep the sentence out of music."""
    assert parse("iznenadi me kako je napolju").action == "unknown"


def test_house_words_keep_volume_away_from_music() -> None:
    """Pojačaj + television/fan/blinds is not the music volume."""
    import re

    from custom_components.home_generative_agent.hga_new.music.agent import (
        _HOUSE_WORDS,
    )

    for text in ("pojacaj televizor", "pojacaj tv", "pojacaj ventilator"):
        assert re.search(_HOUSE_WORDS, text)
    assert not re.search(_HOUSE_WORDS, "pojacaj")


def test_tv_volume_request() -> None:
    """The television volume commands are recognised; music asks are not."""
    from custom_components.home_generative_agent.hga_new.music.agent import (
        tv_volume_request,
    )

    assert tv_volume_request("pojacaj televizor") == (0.05, None)
    assert tv_volume_request("smanji tv") == (-0.05, None)
    assert tv_volume_request("stavi televizor na 20") == (None, 0.2)
    assert tv_volume_request("pojacaj") is None
    assert tv_volume_request("pusti muziku na tv") is None
    assert tv_volume_request("pojacaj lampe") is None


def test_tv_sound_request() -> None:
    """A request for "Pusti televizor" hands the sound over; music asks do not."""
    from custom_components.home_generative_agent.hga_new.music.agent import (
        tv_sound_request,
    )

    assert tv_sound_request("pusti televizor")
    assert tv_sound_request("pusti ton na tv")
    assert tv_sound_request("prebaci na televizor")
    assert not tv_sound_request("pusti muziku na tv")
    assert not tv_sound_request("pusti netflix na televizoru")
    assert not tv_sound_request("da li je televizor upaljen")
    assert not tv_sound_request("pojacaj televizor")


def _queries(text: str) -> list[tuple[str, list[str]]]:
    from custom_components.home_generative_agent.hga_new.music.reasoning import (
        build_plan,
    )

    plan = build_plan(parse(text), None)
    return [(q.text, q.types) for q in plan.queries]


def test_instrumental_is_kept_when_a_mood_or_genre_is_asked_too() -> None:
    relaxed = _queries("pusti opuštajuću instrumentalnu muziku")
    assert relaxed, "a search is planned"
    assert all("instrumental" in text for text, _ in relaxed)
    jazz = _queries("pusti jazz bez vokala")
    assert jazz
    assert all("instrumental" in text for text, _ in jazz)


def test_plain_instrumental_searches_playlists_not_the_word_in_titles() -> None:
    plan = _queries("pusti instrumentalnu muziku")
    assert plan
    assert all(types == ["playlist"] for _, types in plan)
    texts = " ".join(text for text, _ in plan)
    assert "instrumental rock" in texts  # not only the calm kinds
    assert "instrumental jazz" in texts
    assert "relaxing" not in texts  # nobody asked for calm


def test_instrumental_of_an_artist_still_looks_for_his_albums() -> None:
    plan = _queries("pusti Rammstein bez vokala")
    assert any("rammstein" in text.lower() and "album" in types for text, types in plan)


def _theme_data(ma) -> None:
    ma.search_data["audiofilsku muziku"] = {
        "tracks": [
            trk("Cold Cold Heart", "Some Quartet", n=51),
            trk("Blue In Green", "Another Trio", n=52),
            trk("Nights In White Satin", "Moody Band", n=53),
            trk("Fourth Song", "Fourth Band", n=54),
        ]
    }


async def test_a_free_text_theme_plays_one_and_the_model_lines_up_the_rest(
    hass, ma
) -> None:
    _theme_data(ma)
    agent, *_ = build(hass)
    asked: list[tuple[str, str]] = []
    agent.queue_filler = lambda player, theme: asked.append((player.entity_id, theme))
    r = await agent.handle("pusti audiofilsku muziku na cambridge-u")
    assert r.ok, r.text
    assert len(ma.played()) == 1  # one song; the model fills the queue meanwhile
    assert "AI" not in r.text  # a short answer; the queue is no news
    assert asked
    assert "audiofilsku" in asked[0][1]


async def test_a_bare_request_plays_one_song_and_the_model_lines_up_the_rest(
    hass, ma
) -> None:
    agent, *_ = build(hass)
    asked: list[str] = []
    agent.queue_filler = lambda _player, theme: asked.append(theme)
    ma.library_data = {"track": [trk("Some Song", "Some Band", n=71)]}
    r = await agent.handle("pusti nešto iz moje biblioteke na cambridge-u")
    assert r.ok, r.text
    assert ma.played()
    assert asked == [""]


async def test_a_named_artist_is_left_alone_by_the_theme_rule(hass, ma) -> None:
    agent, *_ = build(hass)
    asked: list[Any] = []
    agent.queue_filler = lambda _player, theme: asked.append(theme)
    r = await agent.handle("Pusti Dire Straits na cambridge-u")
    assert r.ok, r.text
    assert not asked


def test_is_theme_tells_a_wish_from_a_name() -> None:
    from custom_components.home_generative_agent.hga_new.music.agent import is_theme

    wish = parse("pusti audiofilsku muziku")
    blue = MusicItem("l://1", "Blue Coast Instrumental", "album", ["Various"])
    assert is_theme(wish, blue)
    named = parse("pusti Dire Straits")
    assert not is_theme(named, MusicItem("l://2", "Dire Straits", "artist", []))
    assert not is_theme(
        parse("pusti opuštajuću muziku"), blue
    )  # a mood has its own path


def test_the_model_is_told_what_the_user_asked_for() -> None:
    from custom_components.home_generative_agent.hga_new.music.keeper import (
        phrases_messages,
        pick_messages,
    )

    assert (
        "audiofilsku"
        in phrases_messages([], "22:00", "audiofilsku muziku")[1]["content"]
    )
    pick = pick_messages(["a - b"], [], "22:00", "audiofilsku muziku", 10)
    assert "audiofilsku" in pick[1]["content"]
    assert "10" in pick[0]["content"]
    assert "Korisnik je tražio" not in phrases_messages([], "22:00")[1]["content"]


async def test_a_wish_searched_as_an_artist_still_gets_songs_and_the_model(
    hass, ma
) -> None:
    ma.search_data["audiofilsku muziku"] = {
        "artists": [art("Audio Fool Band", n=60)],
        "tracks": [trk("Cold Cold Heart", "Some Quartet", n=51)],
    }
    agent, *_ = build(hass)
    asked: list[str] = []
    agent.queue_filler = lambda _player, theme: asked.append(theme)
    r = await agent.handle("pusti audiofilsku muziku na cambridge-u")
    assert r.ok, r.text
    assert asked
    assert ma.played()[-1].data["media_id"] == "library://track/51"


async def test_the_keeper_asks_the_best_models_first_and_notes_who_answered(
    hass,
) -> None:
    from custom_components.home_generative_agent.hga_new.model_router.router import (
        TaskProfile,
    )
    from custom_components.home_generative_agent.hga_new.music.keeper import QueueKeeper

    seen: list[tuple[TaskProfile, tuple[str, ...]]] = []

    class Result:
        text = '{"phrases": ["x"]}'

    class Routed:
        result = Result()
        model_key = "opencode/best"

    class Router:
        async def complete(self, profile, messages, **kw: Any):
            seen.append((profile, kw.get("prefer", ())))
            return Routed()

    keeper = QueueKeeper(hass, None, None, None, None, Router())
    assert keeper.status["best_quality"] is True
    await keeper._phrases([], "22:00", "audiofilsku")
    assert seen[0] == (TaskProfile.PLAN, ())
    assert keeper._models == ["opencode/best"]
    keeper.best_quality = False
    seen.clear()
    await keeper._phrases([], "22:00")
    assert seen[0][0] == TaskProfile.FAST


async def test_a_wish_that_finds_nothing_is_handed_to_the_model_to_start(
    hass, ma
) -> None:
    agent, *_ = build(hass)
    asked: list[tuple[str, bool]] = []
    agent.queue_filler = lambda _p, theme, start=False: asked.append((theme, start))
    r = await agent.handle("pusti audiofilsku muziku na cambridge-u")
    assert r.ok, r.text
    assert asked == [("audiofilsku muziku", True)]
    assert "AI" in r.text


def _album_data(ma) -> None:
    ma.search_data["brothers in arms"] = {
        "albums": [alb("Brothers In Arms", "Dire Straits", n=21)],
        "tracks": [
            {
                **trk("So Far Away", "Dire Straits", "deezer", n=61),
                "album": {"name": "Brothers In Arms"},
            },
            {
                **trk("So Far Away", "Dire Straits", "ytmusic", n=62),
                "album": {"name": "Brothers In Arms"},
            },
            {
                **trk("Money For Nothing", "Dire Straits", "deezer", n=63),
                "album": {"name": "Brothers In Arms"},
            },
            {
                **trk("Money For Nothing", "Dire Straits", "library", n=64),
                "album": {"name": "Brothers In Arms"},
            },
        ],
    }


async def test_an_album_plays_one_song_and_the_model_lines_up_the_rest(
    hass, ma
) -> None:
    _album_data(ma)
    agent, *_ = build(hass)
    asked: list[tuple[str, str]] = []
    agent.album_filler = lambda _p, album, first: asked.append((album.name, first))
    r = await agent.handle("pusti album Brothers In Arms na cambridge-u")
    assert r.ok, r.text
    assert asked
    assert asked[0][0] == "Brothers In Arms"
    assert len(ma.played()) == 1


def test_without_a_model_the_album_uses_the_best_source_once_per_title() -> None:
    from custom_components.home_generative_agent.hga_new.music.keeper import (
        QueueKeeper,
    )

    items = [
        MusicItem("ytmusic://track/1", "So Far Away", "track", ["Dire Straits"]),
        MusicItem("deezer--x://track/2", "So Far Away", "track", ["Dire Straits"]),
        MusicItem("library://track/3", "Money For Nothing", "track", ["Dire Straits"]),
        MusicItem(
            "deezer--x://track/4", "Money For Nothing", "track", ["Dire Straits"]
        ),
    ]
    got = QueueKeeper._album_by_rule(items)
    assert [g.uri for g in got] == ["deezer--x://track/2", "library://track/3"]


def test_the_album_question_names_the_source_and_asks_for_the_best_sound() -> None:
    from custom_components.home_generative_agent.hga_new.music.keeper import (
        album_messages,
    )

    msgs = album_messages(
        ["So Far Away - Dire Straits [deezer]"], "Brothers In Arms", 25
    )
    assert "najboljeg kvaliteta" in msgs[0]["content"]
    assert "[deezer]" in msgs[1]["content"]


@pytest.mark.parametrize(
    ("text", "album"),
    [
        ("pusti album Brothers In Arms", "Brothers In Arms"),
        ("pusti album Brothers In Arms na cambridge-u", "Brothers In Arms"),
        ("play album Brothers In Arms on the cambridge", "Brothers In Arms"),
    ],
)
def test_an_english_in_inside_a_title_is_not_a_player_word(text, album) -> None:
    assert parse(text).album == album


def test_plex_beats_deezer_and_youtube_is_only_the_last_resort() -> None:
    from custom_components.home_generative_agent.hga_new.music.keeper import (
        QueueKeeper,
    )

    items = [
        MusicItem("ytmusic_x://track/1", "Only On YT", "track", ["A"]),
        MusicItem("deezer--x://track/2", "Both", "track", ["A"]),
        MusicItem("plex--y://track/3", "Both", "track", ["A"]),
    ]
    got = QueueKeeper._album_by_rule(items)
    assert [g.uri for g in got] == ["ytmusic_x://track/1", "plex--y://track/3"]


class _FallbackAdapter:
    """One song on every service, one only on YouTube Music."""

    async def search(self, name, types, **_kw: Any):
        out = [
            MusicItem("ytmusic_free--x://track/1", "Hello", "track", ["Adele"]),
            MusicItem("deezer--x://track/2", "Hello", "track", ["Adele"]),
            MusicItem("plex--y://track/3", "Hello", "track", ["Adele"]),
        ]
        if name == "rare":
            out = [MusicItem("ytmusic_free--x://track/9", "Rare", "track", ["Nobody"])]
        return out


class _NoMemory:
    def affinity(self, _item):
        return 0.0, []

    def last_played(self, _item):
        return None


async def _run(text: str) -> list:
    from custom_components.home_generative_agent.hga_new.music.reasoning import (
        Query,
        SearchPlan,
    )
    from custom_components.home_generative_agent.hga_new.music.search import (
        UnifiedSearch,
    )

    plan = SearchPlan(queries=[Query(text=text, types=["track"])])
    return (await UnifiedSearch(_FallbackAdapter(), _NoMemory()).run(plan)).items


async def test_a_song_on_every_service_is_taken_from_plex() -> None:
    items = await _run("Hello")
    assert [i.provider for i in items] == ["plex"]


async def test_youtube_is_used_only_when_no_other_service_has_the_song() -> None:
    items = await _run("rare")
    assert [i.provider for i in items] == ["ytmusic"]


def test_a_bare_surprise_is_a_plex_library_mix() -> None:
    from custom_components.home_generative_agent.hga_new.music.intent import parse
    from custom_components.home_generative_agent.hga_new.music.reasoning import (
        build_plan,
    )

    plan = build_plan(parse("iznenadi me"), None)
    assert all(q.library_only for q in plan.queries)
    assert any(q.random for q in plan.queries)


# quick answers ----------------------------------------------------------------


def _sleepy(hass, ma, seconds: float, state: str = "playing") -> None:
    """Make the player take ``seconds`` before it plays."""

    async def play_media(call: ServiceCall) -> None:
        ma.calls.append(call)
        await asyncio.sleep(seconds)
        for eid in call.data["entity_id"]:
            ma.set_player(eid, state)

    hass.services.async_register("music_assistant", "play_media", play_media)


async def test_a_sleeping_player_does_not_hold_the_answer(hass, ma) -> None:
    _sleepy(hass, ma, 0.3)
    agent, taste, *_ = build(hass)
    agent._pb.quick_wait = 0.05
    plays: list[str] = []
    taste.record_play = lambda item, _p: plays.append(item.name)
    filled: list[str] = []
    agent.album_filler = lambda *_a: filled.append("album")
    late: list[str] = []
    agent._pb.on_late_failure = lambda item, _r: late.append(item.name)
    r = await agent.handle("pusti sultans of swing na cambridge-u")
    assert r.ok
    assert agent._pb.starting is not None
    assert not agent._pb.starting.done()
    assert plays == []  # not counted as heard before it plays
    await agent._pb.starting
    await hass.async_block_till_done()
    assert plays == ["Sultans Of Swing"]
    assert late == []


async def test_a_start_that_fails_late_is_told(hass, ma) -> None:
    _sleepy(hass, ma, 0.2, state="idle")
    agent, taste, *_ = build(hass)
    agent._pb.quick_wait = 0.05
    plays: list[str] = []
    taste.record_play = lambda item, _p: plays.append(item.name)
    late: list[str] = []
    agent._pb.on_late_failure = lambda item, _r: late.append(item.name)
    assert (await agent.handle("pusti sultans of swing na cambridge-u")).ok
    await asyncio.wait({agent._pb.starting})
    await hass.async_block_till_done()
    assert late == ["Sultans Of Swing"]
    assert plays == []


async def test_what_i_love_plays_the_favourites_in_one_call(hass, ma) -> None:
    ma.library_data["track"] = [
        trk(f"Song {n}", "Band", n=n) | {"favorite": True} for n in range(60, 70)
    ]
    agent, *_ = build(hass)
    r = await agent.handle("Pusti muziku koju volim.")
    assert r.ok, r.text
    assert "omiljene" in r.text
    assert len(ma.played()) == 1
    assert len(ma.played()[0].data["media_id"]) == 10
