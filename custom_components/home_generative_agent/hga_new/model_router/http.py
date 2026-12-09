# ruff: noqa: ASYNC109, PLR0913  # timeouts are forwarded to aiohttp by design
"""A small HTTP seam so adapters can be tested without the network."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import aiohttp

from .errors import TransientError

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(slots=True)
class HttpResponse:
    """Status, headers (lower-case keys) and decoded body."""

    status: int
    headers: dict[str, str] = field(default_factory=dict)
    json: Any = None
    text: str = ""


class HttpTransport(Protocol):
    """What an adapter needs from HTTP."""

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any = None,
        timeout: float = 60.0,
        auth: aiohttp.BasicAuth | None = None,
    ) -> HttpResponse:
        """Send one request; raise TransientError on network failure."""
        ...


class AiohttpTransport:
    """HttpTransport over an aiohttp session (HA's shared one in production)."""

    def __init__(self, session: aiohttp.ClientSession) -> None:
        """Use the given session; it is not closed here."""
        self._session = session

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any = None,
        timeout: float = 60.0,
        auth: aiohttp.BasicAuth | None = None,
    ) -> HttpResponse:
        """Send one request. Network errors and timeouts become TransientError."""
        try:
            async with self._session.request(
                method,
                url,
                headers=dict(headers or {}),
                json=json,
                auth=auth,
                timeout=aiohttp.ClientTimeout(total=timeout),
            ) as resp:
                text = await resp.text()
                body: Any = None
                if text and "json" in resp.headers.get("Content-Type", ""):
                    try:
                        body = await resp.json(content_type=None)
                    except ValueError:
                        body = None
                return HttpResponse(
                    status=resp.status,
                    headers={k.lower(): v for k, v in resp.headers.items()},
                    json=body,
                    text=text,
                )
        except TimeoutError as err:
            msg = f"timeout after {timeout:.0f}s"
            raise TransientError(msg) from err
        except aiohttp.ClientError as err:
            msg = f"connection error: {type(err).__name__}"
            raise TransientError(msg) from err
