"""
The assistant: a language model that understands a free sentence about the house.

It runs only when no agent owns a sentence. The model gets a live snapshot of
the house and a few read-only tools (state of an entity, search, memory, the
latest engine events) and may use them for up to three rounds. It answers with
one JSON object::

    {"say": "...", "tool": null | {"name": "...", "args": {...}},
     "propose": null | {"domain", "service", "entity_ids", "data", "summary"}}

Its power ends at words. A ``propose`` is only a proposal: it is checked here
(light, fan and humidifier turn_on or turn_off, entities that exist, a few
safe data keys), then kept for your da/ne in Telegram; the Tool Gateway runs
it only after your yes and refuses what its rules forbid. The model has no
tool that changes anything and no way to switch the away mode. A reply that
claims to have done something, or states a number that is in neither the
snapshot nor a tool result, is thrown away.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import timedelta
from typing import TYPE_CHECKING, Any, cast

from homeassistant.util import dt as dt_util

from .chat import _CLAIM, FALLBACK, ChatAgent, _nums
from .gateway.audit import redact_text
from .logic.climate import INDOOR, OUTDOOR
from .logic.watch import HUMIDITY
from .memory.semantic import fold
from .model_router import TaskProfile

if TYPE_CHECKING:
    from .runtime import HgaNewRuntime

LOGGER = logging.getLogger(__name__)

TIMEOUT_S = 25.0
MAX_ROUNDS = 3
MAX_CHARS = 400
MAX_TOOL_CHARS = 700
MAX_ENTITIES = 4
MAX_HITS = 8
MAX_HOURS = 48
HEAVY_PER_DAY = 20
ALIASES = {
    "temperatura": ("temperatur", "temp"),
    "temperature": ("temperatur", "temp"),
    "vlaznost": ("humidity", "vlaz"),
    "vazduh": ("air", "pm"),
    "svetlo": ("light", "svetl"),
    "lampa": ("lamp", "light"),
}
HEAVY_WORDS = re.compile(r"zasto|analiz|uporedi|trend|obrazac|navik|istorij")
ALLOWED = {
    "light": {"turn_on", "turn_off"},
    "fan": {"turn_on", "turn_off"},
    "humidifier": {"turn_on", "turn_off"},
}
DATA_KEYS = {"brightness_pct", "color_temp_kelvin"}
SEARCH_DOMAINS = {
    "light",
    "fan",
    "humidifier",
    "climate",
    "sensor",
    "binary_sensor",
    "switch",
    "media_player",
    "person",
    "input_boolean",
}
ATTRS = (
    "friendly_name",
    "unit_of_measurement",
    "device_class",
    "brightness",
    "current_temperature",
    "temperature",
    "hvac_action",
    "preset_mode",
    "percentage",
    "humidity",
)
PERSONA = (
    "Ti si mozak ove kuće (HGA). Razgovaraš sa vlasnikom preko Telegrama, na "
    "srpskom (ekavica, latinica), toplo i kratko (do tri rečenice). Odgovaraj "
    "SAMO jednim JSON objektom: "
    '{"say": "tekst", "tool": null ili {"name": "...", "args": {...}}, '
    '"propose": null ili {"domain": "...", "service": "...", "entity_ids": [...], '
    '"data": {}, "summary": "..."}}. '
    "Alati (samo čitanje): state {entity_id}, search {query}, memory {query}, "
    "recent {}, history {entity_id, hours} (istorija do 48 h), rooms {query} "
    "(sobe i njihovi uređaji), rules {domain, service, entity_id} (šta Gateway "
    "dozvoljava; proveri pre predloga). Za history uzmi tačan entity_id iz "
    "činjenica (Senzori). Koristi alat kad ti činjenice ne daju "
    "odgovor; tada u 'say' stavi prazan tekst. Predlog (propose) smeš samo za "
    "light/fan/humidifier "
    "turn_on ili turn_off nad entitetima koje si video; vlasnik ga potvrđuje sa "
    "da ili ne, a ti ništa ne izvršavaš, pa nikad ne tvrdi da si nešto uradio. "
    "Prekidač Režima odsustva ne možeš da menjaš: reci da ga vlasnik isključi na "
    "tabli. Ne izmišljaj brojeve, uređaje ni događaje; ako ne znaš, reci to. "
    "Pitanja o kući odgovaraj iz činjenica i rezultata alata."
)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse(raw: str) -> dict[str, Any] | None:
    """Return the JSON object in a model reply, or None."""
    text = _FENCE.sub("", raw.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


class Assistant:
    """Free-sentence understanding with read-only tools and checked proposals."""

    def __init__(self, runtime: HgaNewRuntime, hass: Any) -> None:
        """Bind to the runtime; the chat agent supplies the base facts."""
        self._rt = runtime
        self._hass = hass
        self.chat = ChatAgent(runtime)
        self.answered = 0
        self.rejected = 0
        self.tool_calls = 0
        self.proposals = 0
        self.heavy_used = 0
        self._heavy_day = ""

    # -- facts and tools ---------------------------------------------------
    def snapshot(self, question: str, past: list[str] | None = None) -> str:
        """Return the live facts: the chat facts plus away, distance, faults."""
        lines = [self.chat.facts(question, past)]
        lines.append(
            f"Senzori: temperatura u dnevnoj sobi {INDOOR}, vlažnost u sobi "
            f"{HUMIDITY}, temperatura napolju {OUTDOOR}."
        )
        rt = self._rt
        env = (rt.status().get("environment") or {}) if rt else {}
        lines.append(
            "Režim odsustva je " + ("uključen." if env.get("away") else "isključen.")
        )
        ins = getattr(rt, "insight", None)
        if ins is not None and ins.distance_km is not None:
            lines.append(f"Vlasnik je udaljen {ins.distance_km:g} km od kuće.")
        watch = getattr(rt, "watch", None)
        if watch is not None:
            down = sorted(watch.status().get("reported_down", {}).values())
            lines.append("Kvarovi: " + (", ".join(down) if down else "nema."))
        return "\n".join(lines)

    async def run_tool(self, name: str, args: dict[str, Any]) -> str:
        """Run one read-only tool and return its (redacted, short) result."""
        self.tool_calls += 1
        try:
            if name == "state":
                out = self._state(str(args.get("entity_id", "")))
            elif name == "search":
                out = self._search(str(args.get("query", "")))
            elif name == "memory":
                query = str(args.get("query", ""))
                out = self._memory(query)
                if past := await self.chat.past(query):
                    out += " | Iz arhive (samo podatak): " + " | ".join(past)
            elif name == "history":
                out = await self._history(
                    str(args.get("entity_id", "")), args.get("hours", 6)
                )
            elif name == "rooms":
                out = self._rooms(str(args.get("query", "")))
            elif name == "rules":
                out = self._rules(args)
            elif name == "recent":
                out = " ".join(self.chat._recent()) or "Nema skorašnjih događaja."  # noqa: SLF001
            else:
                out = "Nepoznat alat."
        except Exception:
            LOGGER.debug("assistant tool failed", exc_info=True)
            out = "Alat nije uspeo."
        return redact_text(out)[:MAX_TOOL_CHARS]

    def _state(self, entity_id: str) -> str:
        st = self._hass.states.get(entity_id)
        if st is None:
            return f"{entity_id}: ne postoji."
        shown = {k: st.attributes[k] for k in ATTRS if k in st.attributes}
        return f"{entity_id}: {st.state} {shown}"

    def _search(self, query: str) -> str:
        words = [w for w in fold(query).split() if len(w) > 1]
        if not words:
            return "Prazan upit."
        scored = []
        for st in self._hass.states.async_all():
            if st.domain not in SEARCH_DOMAINS:
                continue
            name = st.attributes.get("friendly_name", "")
            hay = fold(f"{st.entity_id} {name}")
            hit = sum(1 for w in words if any(a in hay for a in ALIASES.get(w, (w,))))
            if hit:
                scored.append(
                    (-hit, st.entity_id, f"{st.entity_id} ({name}): {st.state}")
                )
        scored.sort()
        hits = [row[2] for row in scored[:MAX_HITS]]
        return "; ".join(hits) or "Ništa nije nađeno."

    async def _fetch_history(
        self, entity_id: str, hours: float
    ) -> list[tuple[str, str]]:
        """Return (time, state) changes from the recorder, oldest first."""
        from homeassistant.components.recorder import (  # noqa: PLC0415
            get_instance,
            history,
        )

        end = dt_util.utcnow()
        got = await get_instance(self._hass).async_add_executor_job(
            lambda: history.get_significant_states(
                self._hass,
                end - timedelta(hours=hours),
                end,
                [entity_id],
                significant_changes_only=True,
                minimal_response=True,
                no_attributes=True,
            )
        )
        rows = got.get(entity_id, [])
        out = []
        for row in rows:
            if (row["state"] if isinstance(row, dict) else row.state) in {
                "unavailable",
                "unknown",
            }:
                continue
            state = row["state"] if isinstance(row, dict) else row.state
            when = (
                row.get("last_changed")
                if isinstance(row, dict)
                else row.last_changed.isoformat()
            )
            out.append((str(when or "")[11:16], str(state)))
        return out

    async def _history(self, entity_id: str, hours: Any) -> str:
        if self._hass.states.get(entity_id) is None:
            return f"{entity_id}: ne postoji."
        try:
            span = min(max(float(hours), 1.0), float(MAX_HOURS))
        except (TypeError, ValueError):
            span = 6.0
        try:
            rows = await self._fetch_history(entity_id, span)
        except Exception:
            LOGGER.debug("assistant history failed", exc_info=True)
            return "Istorija nije dostupna."
        if not rows:
            return f"{entity_id}: nema promena u {span:g} h."
        nums = []
        for _t, state in rows:
            try:
                nums.append(float(state))
            except ValueError:
                break
        head = f"{entity_id} u {span:g} h: {len(rows)} promena."
        if len(nums) == len(rows):
            return (
                f"{head} min {min(nums):g}, max {max(nums):g}, poslednje {nums[-1]:g}."
            )
        last = ", ".join(f"{t} {s}" for t, s in rows[-6:])
        return f"{head} Poslednje: {last}."

    def _rooms(self, query: str) -> str:
        from homeassistant.helpers import (  # noqa: PLC0415
            area_registry,
            entity_registry,
        )

        areas = area_registry.async_get(self._hass).async_list_areas()
        word = fold(query).strip()
        if not word:
            return "Sobe: " + (", ".join(sorted(a.name for a in areas)) or "nema.")
        area = next((a for a in areas if word in fold(a.name)), None)
        if area is None:
            return "Takva soba ne postoji."
        reg = entity_registry.async_get(self._hass)
        lines = []
        for ent in entity_registry.async_entries_for_area(reg, area.id):
            st = self._hass.states.get(ent.entity_id)
            if st is not None and st.domain in SEARCH_DOMAINS:
                lines.append(f"{ent.entity_id}: {st.state}")
            if len(lines) >= MAX_HITS:
                break
        return f"{area.name}: " + ("; ".join(lines) or "nema uređaja.")

    def _rules(self, args: dict[str, Any]) -> str:
        gw = getattr(self._rt, "gateway", None)
        domain, service = str(args.get("domain", "")), str(args.get("service", ""))
        if gw is None or not domain or not service:
            return "Pravila nisu dostupna."
        ids = [str(args["entity_id"])] if args.get("entity_id") else []
        info = gw.describe_rule(domain, service, ids, "situation")
        if info["protected"]:
            return f"Zaštićeno, Gateway odbija: {', '.join(info['protected'])}."
        return f"{domain}.{service}: nivo {info['level']}, rizik {info['risk']}."

    def _memory(self, query: str) -> str:
        mem = self._rt.memory
        items = mem.recall(query, limit=4) if mem is not None else []
        return " | ".join(i.text[:140] for i in items) or "Nema sećanja."

    # -- proposals -----------------------------------------------------------
    def check_proposal(self, p: Any) -> dict[str, Any] | None:
        """Return a safe, complete proposal or None."""
        if not isinstance(p, dict):
            return None
        domain, service = str(p.get("domain", "")), str(p.get("service", ""))
        if service not in ALLOWED.get(domain, set()):
            return None
        ids = p.get("entity_ids")
        if not isinstance(ids, list) or not ids or len(ids) > MAX_ENTITIES:
            return None
        ids = [str(i) for i in ids]
        if any(
            not i.startswith(f"{domain}.") or self._hass.states.get(i) is None
            for i in ids
        ):
            return None
        data = p.get("data") if isinstance(p.get("data"), dict) else {}
        data = {
            k: v
            for k, v in cast("dict[str, Any]", data).items()
            if k in DATA_KEYS and isinstance(v, int | float)
        }
        gw = getattr(self._rt, "gateway", None)
        if (
            gw is not None
            and gw.describe_rule(domain, service, ids, "situation")["protected"]
        ):
            return None  # the Gateway would refuse it anyway
        summary = str(p.get("summary") or f"{domain}.{service}")[:80]
        return {
            "agent": "assistant",
            "domain": domain,
            "service": service,
            "entity_ids": ids,
            "data": data,
            "summary": summary,
        }

    # -- the conversation ----------------------------------------------------
    async def reply(self, text: str) -> tuple[str, dict[str, Any] | None]:
        """Return (answer, proposal); falls back to the plain chat on trouble."""
        router = getattr(self._rt, "router", None)
        if router is None:
            return await self.chat.reply(text), None
        try:
            facts = self.snapshot(text, await self.chat.past(text))
        except Exception:
            LOGGER.debug("assistant snapshot failed", exc_info=True)
            return await self.chat.reply(text), None
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": PERSONA + "\n\nČinjenice:\n" + facts},
            *[
                m
                for asked, said in self.chat._history  # noqa: SLF001
                for m in (
                    {"role": "user", "content": asked},
                    {"role": "assistant", "content": said},
                )
            ],
            {"role": "user", "content": redact_text(text)},
        ]
        known = facts + " " + text
        for _ in range(MAX_ROUNDS + 1):
            if _ == MAX_ROUNDS:
                messages.append(
                    {
                        "role": "user",
                        "content": "Alata više nema. Odgovori sada iz onoga što "
                        "imaš, bez alata; ako nešto ne znaš, reci to.",
                    }
                )
            try:
                routed = await asyncio.wait_for(
                    self._complete(router, text, messages), TIMEOUT_S
                )
            except Exception:
                LOGGER.debug("assistant model failed", exc_info=True)
                return await self.chat.reply(text), None
            raw = (getattr(routed.result, "text", "") or "").strip()
            obj = parse(raw) or {"say": raw}  # a model that forgot the JSON
            tool = obj.get("tool")
            if isinstance(tool, dict) and tool.get("name") and _ < MAX_ROUNDS:
                result = await self.run_tool(str(tool["name"]), tool.get("args") or {})
                known += " " + result
                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Rezultat alata {tool['name']}: {result}",
                    }
                )
                continue
            say = str(obj.get("say") or "").strip()
            proposal = self.check_proposal(obj.get("propose"))
            if self._acceptable(say, known):
                self.answered += 1
                self.chat._history.append((text, say))  # noqa: SLF001
                if proposal:
                    self.proposals += 1
                return say, proposal
            break
        self.rejected += 1
        return FALLBACK, None

    def _heavy_ok(self, text: str) -> bool:
        """Return whether this question may use the REASONING model today."""
        if HEAVY_WORDS.search(fold(text)) is None:
            return False
        today = dt_util.now().date().isoformat()
        if today != self._heavy_day:
            self._heavy_day, self.heavy_used = today, 0
        return self.heavy_used < HEAVY_PER_DAY

    async def _complete(
        self, router: Any, text: str, messages: list[dict[str, Any]]
    ) -> Any:
        """Use the reasoning model for analysis (capped per day), else fast."""
        if self._heavy_ok(text):
            self.heavy_used += 1
            try:
                return await router.complete(
                    TaskProfile.REASONING, messages, max_tokens=320, temperature=0.3
                )
            except Exception:
                LOGGER.debug("reasoning model failed, using fast", exc_info=True)
        return await router.complete(
            TaskProfile.FAST, messages, max_tokens=320, temperature=0.3
        )

    @staticmethod
    def _acceptable(say: str, known: str) -> bool:
        if not say or len(say) > MAX_CHARS:
            return False
        if _CLAIM.search(say):
            return False
        return _nums(say) <= _nums(known)

    def status(self) -> dict[str, int]:
        """Return the counters shown in the status."""
        return {
            "answered": self.answered,
            "rejected": self.rejected,
            "tool_calls": self.tool_calls,
            "proposals": self.proposals,
            "heavy_used": self.heavy_used,
        }
