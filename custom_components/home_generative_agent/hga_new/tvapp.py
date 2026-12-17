"""
Start an app on a Samsung television over the set's own local REST door.

The Samsung integrations only accept the "launch app" command and the set
ignores it on some models. Many sets still answer a plain ``POST`` to
``http://<tv>:8001/api/v2/applications/<app id>``. This module only does that
one call and reports exactly what the set answered, so it can be tried safely.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aiohttp import ClientSession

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
