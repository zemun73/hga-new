"""
Start an app on a Samsung television over the set's own local REST door.

The Samsung integrations send a "launch app" command that some sets ignore
(the user's UE55AU7022 does). The set itself still answers a plain ``POST`` to
``http://<tv>:8001/api/v2/applications/<app id>``, so that is what is used:
for the ``hga_tv_app`` test service and for the spoken "pusti Netflix".
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from .memory.semantic import fold
from .night_rules import CYRILLIC
from .orchestrator import BrainReply
from .tv import find_tv

if TYPE_CHECKING:
    from aiohttp import ClientSession
    from homeassistant.core import HomeAssistant

PORT = 8001
TIMEOUT_S = 6.0
BODY_MAX = 300


def _url(host: str, path: str) -> str:
    return f"http://{host}:{PORT}/api/v2/{path}"


async def _call(
    session: ClientSession, method: str, host: str, path: str
) -> dict[str, Any]:
    """Return the set's answer (status and a short body) or the error text."""
    try:
        async with session.request(
            method, _url(host, path), timeout=_timeout()
        ) as resp:
            body = (await resp.text())[:BODY_MAX]
            return {"method": method, "path": path, "status": resp.status, "body": body}
    except Exception as err:  # noqa: BLE001 - report any network failure as text
        return {"method": method, "path": path, "error": f"{type(err).__name__}: {err}"}


def _timeout() -> Any:
    from aiohttp import ClientTimeout  # noqa: PLC0415

    return ClientTimeout(total=TIMEOUT_S)


async def info(session: ClientSession, host: str) -> dict[str, Any]:
    """Ask the set who it is (read only)."""
    return await _call(session, "GET", host, "")


async def launch(session: ClientSession, host: str, app_id: str) -> dict[str, Any]:
    """Ask the set to start the app and return what it answered."""
    return await _call(session, "POST", host, f"applications/{app_id}")


# ---------------------------------------------------------------------------
# The spoken command: "pusti Netflix"
# ---------------------------------------------------------------------------

# Tizen app ids. Netflix was verified on the user's set; the others are the
# ids Samsung uses everywhere, so they should work on any 2017+ Tizen set.
APPS: dict[str, tuple[str, str]] = {
    "netflix": ("Netflix", "3201907018807"),
    "youtube": ("YouTube", "111299001912"),
    # The operator app, verified on the user's set.
    "eon": ("EON", "IaJ5S3D7jQ.eon"),
}
_ALIASES = {
    "netflix": "netflix",
    "neflix": "netflix",
    "netfliks": "netflix",
    "natflix": "netflix",
    "netflics": "netflix",
    "youtube": "youtube",
    "jutjub": "youtube",
    "jutub": "youtube",
    "jutjuba": "youtube",
    "youtubea": "youtube",
    "eon": "eon",
    "eona": "eon",
}
_VERB = re.compile(
    r"\b(pusti|pustiti|pokreni|pokrenuti|otvori|otvoriti|upali|stavi|daj|ukljuci|"
    r"prebaci|hocu|zelim|gledam|gledati|idemo)\b"
)
# "pusti pesmu sa youtube-a" is music, not the television app.
_MUSIC = re.compile(
    r"\b(muzik\w*|pesm\w*|pesama|album\w*|song\w*|track\w*|plejlist\w*|"
    r"playlist|radio|plejer\w*|kembridz|strimer\w*)\b"
)
_WORD = re.compile(r"[a-z0-9]+")
_DOWN = {"unavailable", "unknown"}
_OK = {200, 201}
_SAMSUNG_ENTRIES = ("samsungtv_custom", "samsungtv_smart", "samsungtv")


def _plain(text: str) -> str:
    """Return the sentence folded; speech-to-text often writes Cyrillic."""
    return fold(text.lower().translate(CYRILLIC))


def _app_in(text: str) -> str | None:
    for word in _WORD.findall(_plain(text)):
        if word in _ALIASES:
            return _ALIASES[word]
    return None


_FILLER = frozenset(
    {
        "na",
        "u",
        "sa",
        "me",
        "mi",
        "nam",
        "molim",
        "te",
        "televizoru",
        "televizor",
        "tv",
        "aplikaciju",
        "aplikacija",
        "app",
        "sada",
        "odmah",
        "jednu",
        "jedan",
        "ono",
        "da",
    }
)


def has_extra_request(text: str) -> bool:
    """Return whether the sentence wants more than the app (a film, a show)."""
    for word in _WORD.findall(_plain(text)):
        if word in _ALIASES or _VERB.fullmatch(word) or word in _FILLER:
            continue
        if any(word.startswith(a) for a in _ALIASES):  # "netflixu", "jutjubu"
            continue
        return True
    return False


def tv_host(hass: HomeAssistant) -> str | None:
    """Return the television's address from the Samsung integration entry."""
    for domain in _SAMSUNG_ENTRIES:
        for entry in hass.config_entries.async_entries(domain):
            host = entry.data.get("host")
            if host:
                return str(host)
    return None


def asks_for_tv_app(text: str) -> bool:
    """Return whether the sentence asks to start a known TV app ("pusti Netflix")."""
    t = _plain(text)
    return bool(_VERB.search(t)) and _app_in(t) is not None and not _MUSIC.search(t)


class TvAppAgent:
    """Starts an app on the television when asked ("pusti Netflix")."""

    def __init__(self, hass: HomeAssistant) -> None:
        """Keep the hass handle."""
        self._hass = hass

    def wants(self, text: str) -> bool:
        """Return whether the sentence asks to start a known TV app."""
        return asks_for_tv_app(text)

    async def run(self, text: str) -> BrainReply:
        """Start the app and say what happened, in one short sentence."""
        from homeassistant.helpers.aiohttp_client import (  # noqa: PLC0415
            async_get_clientsession,
        )

        key = _app_in(text)
        if key is None:
            return BrainReply(handled=False)
        name, app_id = APPS[key]
        tv = find_tv(self._hass)
        if tv is None or tv.state in _DOWN or tv.state == "off":
            return BrainReply(
                handled=True,
                text=f"Televizor je ugašen, pa {name} ne mogu da pokrenem.",
                agent="tv_app",
                ok=False,
                data={"acted": False},
            )
        host = tv_host(self._hass)
        if host is None:
            return BrainReply(
                handled=True,
                text="Ne znam adresu televizora, pa ne mogu da pokrenem aplikaciju.",
                agent="tv_app",
                ok=False,
                data={"acted": False},
            )
        answer = await launch(async_get_clientsession(self._hass), host, app_id)
        if answer.get("status") in _OK:
            return BrainReply(
                handled=True,
                text=(
                    f"Pokrećem {name} na televizoru, ali ne mogu da pustim "
                    "određeni sadržaj u njemu: njega biraš ti daljinskim."
                    if has_extra_request(text)
                    else f"Pokrećem {name} na televizoru."
                ),
                agent="tv_app",
                data={"acted": True, "app": name},
            )
        return BrainReply(
            handled=True,
            text=f"Televizor nije prihvatio {name}.",
            agent="tv_app",
            ok=False,
            data={"acted": False, "answer": answer},
        )
