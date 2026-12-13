"""
Two-way chat with the house over Telegram.

The Telegram bot integration already refuses every chat that is not on its
allowed list before it fires an event; this adds a second check of its own
(the chat must be the one allowed chat, and there must be exactly one) and then
hands the sentence to the same orchestrator the voice assistant uses, so the
same agents answer with the same Tool Gateway rules. The reply goes back
through the Gateway (``notify.send_message``, a recommendation-level tool).

Nothing that changes the configuration is reachable from here: the answers come
from the agents (music, night, news, environment, lights) and from three read
only commands (status, izvestaj, veze).
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import deque
from typing import TYPE_CHECKING, Any

from homeassistant.util import dt as dt_util

from . import refs
from .assistant import Assistant
from .chat import ChatAgent
from .confirm import ASK, Confirmations
from .gateway.audit import redact_text
from .model_router import TaskProfile
from .music.models import fold
from .report import telegram_notifier
from .types import AgentIdentity, PermissionLevel, ToolCall, new_task_id

if TYPE_CHECKING:
    from homeassistant.core import Event, HomeAssistant

    from .runtime import HgaNewRuntime

LOGGER = logging.getLogger(__name__)

IDENTITY = AgentIdentity("telegram", PermissionLevel.RECOMMENDATION)
EVENTS = ("telegram_text", "telegram_command", "telegram_callback")
BUTTON_YES = "/hga_da"
BUTTON_NO = "/hga_ne"
MAX_IN = 300
MAX_OUT = 480  # the Tool Gateway refuses a text field over 500 characters
MAX_PER_MINUTE = 10
WINDOW_S = 60
HUMAN_TIMEOUT_S = 15.0
_NUMBERS = re.compile(r"\d+")
PERSONA = (
    "Ti si kućni asistent koji ćaska sa vlasnikom kuće preko Telegrama. "
    "Prepiši dati odgovor tako da zvuči kao topao, prirodan čovek: kratko (do "
    "tri rečenice), na srpskom (ekavica, latinica), bez nabrajanja i bez "
    "emotikona osim ako je baš prirodno. NE dodaj nijednu činjenicu, broj, "
    "ime uređaja, obećanje ni radnju koje nema u datom odgovoru, i ne izostavi "
    "nijedan broj ni upozorenje. Ako je odgovor već prirodan, samo ga malo "
    "ulepšaj. Vrati samo prepisani tekst."
)
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_STRIP = str.maketrans({"_": " ", "*": "", "`": "", "[": "(", "]": ")"})
HELP = (
    "Piši mi kao na glas: 'pusti Dire Straits', 'laku noć', 'kakav je vazduh', "
    "'vesti'. Komande: status, izvestaj, veze."
)


def _out(text: str) -> str:
    text = redact_text(text).translate(_STRIP).strip()
    return text if len(text) <= MAX_OUT else text[: MAX_OUT - 1] + "…"


def faithful(original: str, rewritten: str) -> bool:
    """Return whether a rewrite kept every number and added none."""
    return set(_NUMBERS.findall(original)) == set(_NUMBERS.findall(rewritten))


def allowed_chats(hass: HomeAssistant) -> set[int]:
    """Return the chat ids the Telegram bot integration allows."""
    chats: set[int] = set()
    for entry in hass.config_entries.async_entries("telegram_bot"):
        for sub in entry.subentries.values():
            try:
                chats.add(int(sub.data["chat_id"]))
            except (KeyError, TypeError, ValueError):
                continue
    return chats


class TelegramChat:
    """Answer the one allowed Telegram chat."""

    def __init__(self, hass: HomeAssistant, runtime: HgaNewRuntime) -> None:
        """Bind to the runtime."""
        self._hass = hass
        self._rt = runtime
        self._seen: deque[Any] = deque(maxlen=100)
        self._times: deque[float] = deque(maxlen=MAX_PER_MINUTE)
        self.handled = 0
        self.refused = 0
        self.last_at: str | None = None
        self.last_error: str | None = None
        self.humanize = True
        self.chat = ChatAgent(runtime)
        self.assistant = Assistant(runtime, hass)
        self.assistant.chat = self.chat
        self.confirm = Confirmations(runtime, hass=hass)
        self.humanized = 0

    def why_not(self) -> str | None:
        """Return why the chat is not answering, or None when it is."""
        chats = allowed_chats(self._hass)
        if len(chats) != 1:
            return (
                "nijedan dozvoljeni Telegram chat"
                if not chats
                else "više dozvoljenih chatova, nije jasno koji je tvoj"
            )
        entity, why = telegram_notifier(self._hass)
        return None if entity else why

    def status(self) -> dict[str, Any]:
        """Return what the status service shows."""
        return {
            "listening": self.why_not() is None,
            "why_not": self.why_not(),
            "handled": self.handled,
            "refused": self.refused,
            "last_at": self.last_at,
            "humanized": self.humanized,
            "chat_answered": self.chat.answered + self.assistant.answered,
            "chat_rejected": self.chat.rejected + self.assistant.rejected,
            "assistant": self.assistant.status(),
            "last_error": self.last_error,
        }

    def accepts(self, data: dict[str, Any]) -> str | None:
        """Return the sentence to answer, or None when the message is not ours."""
        chats = allowed_chats(self._hass)
        if len(chats) != 1 or data.get("chat_id") not in chats:
            self.refused += 1
            return None
        key = (data.get("chat_id"), data.get("message_id") or data.get("id"))
        if key in self._seen:
            return None  # the same message twice
        self._seen.append(key)
        now = time.monotonic()
        if len(self._times) == MAX_PER_MINUTE and now - self._times[0] < WINDOW_S:
            self.refused += 1
            self._rt.audit.record("telegram_rate_limited")
            return None
        self._times.append(now)
        pressed = data.get("data")
        if pressed in (BUTTON_YES, BUTTON_NO):
            return pressed.lstrip("/")
        cmd = data.get("command")
        if isinstance(cmd, str) and cmd.startswith("/"):
            text: Any = cmd + " " + " ".join(str(a) for a in data.get("args") or [])
        else:
            text = data.get("text")
        if not isinstance(text, str):
            return None
        return _CTRL.sub(" ", text).strip()[:MAX_IN] or None

    def _command(self, word: str) -> str | None:
        """Answer a read-only command, or None when the word is not one."""
        if word in ("start", "pomoc", "help"):
            return HELP
        if word == "status":
            return self._status_text()
        if word in ("izvestaj", "izvestaji"):
            rep = self._rt.reporter
            return rep.preview(dt_util.now()) if rep else "Izveštaj nije aktivan."
        if word == "veze":
            found = refs.scan(self._hass)
            if not found:
                return "Nema pokvarenih veza."
            return f"Pokvarenih veza: {len(found)}. " + "; ".join(
                f"{b['name']} → {b['missing'][0]}" for b in found[:4]
            )
        return None

    async def answer(self, text: str) -> tuple[str, bool]:
        """Return (answer, already_in_a_human_voice) for one sentence."""
        if text in ("hga_da", "hga_ne"):  # a button, not a typed word
            if not self.confirm.waiting():
                return "Taj predlog je istekao ili je već obrađen.", False
            return await self.confirm.decide("yes" if text == "hga_da" else "no"), False
        decision = self.confirm.answer_of(text)
        if decision is not None:
            return await self.confirm.decide(decision), False
        done = self._command(fold(text).split(" ")[0])
        if done is not None:
            return done, False
        orch = self._rt.orchestrator
        if orch is not None:
            reply = await orch.handle_request(text, source="telegram")
            if reply.handled:
                out = reply.text or "Gotovo."
                proposal = (getattr(reply, "data", None) or {}).get("proposal")
                if proposal:
                    self.confirm.add(proposal)
                    if "reask" not in proposal:
                        out = f"{out.replace(' Nisam ništa pokrenuo.', '')} {ASK}"
                return out, False
        # no agent owns it: talk, from the brain's own facts (never acting)
        say, proposal = await self.assistant.reply(text)
        if proposal:
            self.confirm.add(proposal)
            say = f"{say} {ASK}"[:MAX_OUT]
        return say, True

    def _status_text(self) -> str:
        rt = self._rt
        parts: list[str] = []
        if rt.health is not None:
            comps = rt.health.report()["components"]
            bad = [n for n, lvl in comps.items() if lvl != "ok"]
            parts.append(
                "Zdravlje: sve u redu" if not bad else "Van reda: " + ", ".join(bad)
            )
        if rt.night is not None:
            night = rt.night.status()
            parts.append(
                f"Noćni režim: aktivan do {night.get('until')}"
                if night.get("active")
                else "Noćni režim: nije aktivan"
            )
        parts.append(
            "Režim: " + ("izvršavanje" if rt.gateway.execute_enabled else "posmatranje")
        )
        return ". ".join(parts) + "."

    async def _human(self, asked: str, answer: str) -> str:
        """Say the answer like a person; the plain answer when that fails."""
        router = getattr(self._rt, "router", None)
        if not self.humanize or router is None or not answer:
            return answer
        messages = [
            {"role": "system", "content": PERSONA},
            {
                "role": "user",
                "content": f"Vlasnik je napisao: {redact_text(asked)}\n"
                f"Odgovor sistema: {redact_text(answer)}",
            },
        ]
        try:
            routed = await asyncio.wait_for(
                router.complete(
                    TaskProfile.FAST, messages, max_tokens=220, temperature=0.5
                ),
                HUMAN_TIMEOUT_S,
            )
        except Exception:  # any failure: the plain answer goes out
            LOGGER.debug("Telegram answer not humanized", exc_info=True)
            return answer
        text = (getattr(routed.result, "text", "") or "").strip()
        if not text or len(text) > MAX_OUT or not faithful(answer, text):
            return answer  # empty, too long, or it changed a number
        self.humanized += 1
        return text

    async def on_event(self, event: Event) -> None:
        """Handle one Telegram event."""
        text = self.accepts(dict(event.data))
        if text is None:
            return
        self.last_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        self._rt.audit.record("telegram_in", chars=len(text))
        try:
            plain, spoken = await self.answer(text)
            answer = _out(plain if spoken else await self._human(text, plain))
        except Exception:
            LOGGER.exception("Telegram answer failed")
            self.last_error = "odgovor nije mogao da se napravi"
            answer = "Nešto je pošlo naopako, pokušaj ponovo."
        entity, why = telegram_notifier(self._hass)
        if entity is None:
            self.last_error = why
            return
        res = None
        if self.confirm.take_fresh():
            res = await self._rt.gateway.async_execute(
                IDENTITY,
                ToolCall(
                    "telegram_bot",
                    "send_message",
                    [],
                    {
                        "message": answer,
                        "inline_keyboard": [f"Da:{BUTTON_YES}", f"Ne:{BUTTON_NO}"],
                    },
                    task_id=new_task_id(),
                    reason="telegram proposal with buttons",
                ),
            )
            if not res.ok:  # buttons not possible: the typed da/ne still works
                self._rt.audit.record(
                    "telegram_buttons_failed", why=str(res.detail)[:100]
                )
        if res is None or not res.ok:
            res = await self._rt.gateway.async_execute(
                IDENTITY,
                ToolCall(
                    "notify",
                    "send_message",
                    [entity],
                    {"message": answer},
                    task_id=new_task_id(),
                    reason="telegram reply",
                ),
            )
        if res.ok:
            self.handled += 1
            self.last_error = None
            self._rt.audit.record("telegram_replied", chars=len(answer))
        else:
            self.last_error = f"{res.outcome.value}: {res.detail}"[:200]
            self._rt.audit.record("telegram_failed", reason=self.last_error)
        self._rt.notify()
