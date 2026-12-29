"""
Which permission level and risk each tool needs.

Rules match ``domain.service`` first, then ``domain.*``. Anything unmatched
needs APPROVAL_REQUIRED: an agent can never act on an unknown tool on its own
grant. Protected entities are refused outright, whatever the grant (spec:
the Cambridge amplifier automations stay untouched; the WiZ bulbs were
released by the user on 2026-12-18).
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING

from ..types import PermissionLevel, Risk  # noqa: TID252

if TYPE_CHECKING:
    from collections.abc import Iterable

P = PermissionLevel


@dataclass(frozen=True, slots=True)
class ToolRule:
    """Required level and risk for one tool pattern."""

    level: PermissionLevel
    risk: Risk


_CONTROL = ToolRule(P.CONTROLLED_EXECUTION, Risk.LOW)
_CONTROL_MED = ToolRule(P.CONTROLLED_EXECUTION, Risk.MEDIUM)
_APPROVAL_HIGH = ToolRule(P.APPROVAL_REQUIRED, Risk.HIGH)
_APPROVAL_CRIT = ToolRule(P.APPROVAL_REQUIRED, Risk.CRITICAL)
_ADMIN = ToolRule(P.ADMINISTRATIVE, Risk.CRITICAL)

DEFAULT_RULES: dict[str, ToolRule] = {
    "light.*": _CONTROL,
    "switch.turn_on": _CONTROL_MED,
    "switch.turn_off": _CONTROL_MED,
    "switch.toggle": _CONTROL_MED,
    "fan.*": _CONTROL,
    "humidifier.*": _CONTROL,
    "climate.*": _CONTROL_MED,
    "media_player.*": _CONTROL,
    "music_assistant.*": _CONTROL,
    "notify.*": ToolRule(P.RECOMMENDATION, Risk.LOW),
    # the da/ne buttons under a Telegram proposal (a message, nothing else)
    "telegram_bot.send_message": ToolRule(P.RECOMMENDATION, Risk.LOW),
    "persistent_notification.create": ToolRule(P.RECOMMENDATION, Risk.LOW),
    "persistent_notification.dismiss": ToolRule(P.RECOMMENDATION, Risk.LOW),
    # a spoken warning on a satellite (a sentence, nothing is switched)
    "assist_satellite.announce": ToolRule(P.RECOMMENDATION, Risk.LOW),
    "scene.turn_on": _CONTROL_MED,
    "select.select_option": _CONTROL_MED,
    "cover.*": _APPROVAL_HIGH,
    "valve.*": _APPROVAL_HIGH,
    "vacuum.*": _CONTROL_MED,
    "lock.*": _APPROVAL_CRIT,
    "alarm_control_panel.*": _APPROVAL_CRIT,
    # Arming is less dangerous than disarming; both still wait for approval.
    "alarm_control_panel.alarm_arm_home": _APPROVAL_HIGH,
    "alarm_control_panel.alarm_arm_away": _APPROVAL_HIGH,
    "alarm_control_panel.alarm_arm_night": _APPROVAL_HIGH,
    "alarm_control_panel.alarm_arm_vacation": _APPROVAL_HIGH,
    "alarm_control_panel.alarm_arm_custom_bypass": _APPROVAL_HIGH,
    "siren.*": _APPROVAL_CRIT,
    # A snapshot only saves a picture the user already set the system up to take
    # (the video analyzer); the other camera services stay behind approval.
    "camera.*": _APPROVAL_HIGH,
    "camera.snapshot": _CONTROL_MED,
    "automation.*": _ADMIN,
    "script.*": _ADMIN,
    "scene.create": _ADMIN,
    "scene.apply": _ADMIN,
    "homeassistant.*": _ADMIN,
    "hassio.*": _ADMIN,
    "recorder.*": _ADMIN,
    "input_boolean.*": _ADMIN,
    # Switching a helper OFF is a controlled step; switching it ON stays admin.
    # Only an identity registered for the input_boolean domain can use it, and
    # today that is the presence insight (away mode off when you arrive; the
    # user approved this on 2026-12-13 and it works only on a day he arms).
    "input_boolean.turn_off": _CONTROL_MED,
    "input_number.*": _ADMIN,
    "input_select.*": _ADMIN,
    "input_text.*": _ADMIN,
    "input_datetime.*": _ADMIN,
    "shell_command.*": _ADMIN,
    "rest_command.*": _ADMIN,
    "python_script.*": _ADMIN,
}

UNKNOWN_RULE = _APPROVAL_HIGH

# Entities and patterns no agent may act on (spec section 31).
DEFAULT_PROTECTED: tuple[str, ...] = (
    "automation.gha_pojacalo_prema_stanju_strimera_cambridge_axn10",
    "automation.cambridge_strimer_automatsko_pojacalo",
)


class ToolPolicy:
    """Rules plus protected entities; both overridable from configuration."""

    def __init__(
        self,
        rules: dict[str, ToolRule] | None = None,
        protected: Iterable[str] = DEFAULT_PROTECTED,
    ) -> None:
        """Merge ``rules`` over the defaults."""
        self._rules = {**DEFAULT_RULES, **(rules or {})}
        self._protected = tuple(protected)
        self._exempt: dict[str, frozenset[str]] = {}
        self._allowed: dict[tuple[str, str], frozenset[str]] = {}

    def exempt_for(self, agent_id: str, entity_ids: Iterable[str]) -> None:
        """
        Let one agent act on exact entities a pattern would protect.

        A narrow, explicit exception the user asked for: exact entity ids only
        (no patterns), for that agent only. Every other agent and every other
        entity of the pattern stays protected, and all other checks still run.
        """
        ids = frozenset(str(e) for e in entity_ids if "*" not in str(e))
        self._exempt[agent_id] = self._exempt.get(agent_id, frozenset()) | ids

    def exemptions(self) -> dict[str, list[str]]:
        """Return the per-agent exceptions, for status and audit."""
        return {a: sorted(ids) for a, ids in self._exempt.items()}

    def allow_step(self, agent_id: str, tool: str, entity_id: str) -> None:
        """
        Let one agent do one step on one entity as an ordinary controlled step.

        For a step the user asked for whose tool is otherwise administrative.
        Everybody else, every other entity and every other step stay as they were.
        """
        key = (agent_id, tool)
        self._allowed[key] = self._allowed.get(key, frozenset()) | {entity_id}

    def rule_for_call(
        self, agent_id: str, domain: str, service: str, entity_ids: Iterable[str]
    ) -> ToolRule:
        """Return the rule for this agent's call on exactly these entities."""
        ids = set(entity_ids)
        if ids and ids <= self._allowed.get((agent_id, f"{domain}.{service}"), set()):
            return _CONTROL_MED
        return self.rule_for(domain, service)

    def rule_for(self, domain: str, service: str) -> ToolRule:
        """Return the rule for ``domain.service``."""
        return (
            self._rules.get(f"{domain}.{service}")
            or self._rules.get(f"{domain}.*")
            or UNKNOWN_RULE
        )

    def protected_hits(
        self, entity_ids: Iterable[str], agent_id: str | None = None
    ) -> list[str]:
        """Return the entities that match a protected pattern (and no exemption)."""
        exempt = self._exempt.get(agent_id or "", frozenset())
        return [
            e
            for e in entity_ids
            if e not in exempt and any(fnmatchcase(e, p) for p in self._protected)
        ]
