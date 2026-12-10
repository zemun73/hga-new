"""Deterministic Logic Engine: rules over Home Assistant states, no model."""

from .context import AutomationInfo, automations_for
from .engine import AGENT, Escalation, LogicDecision, LogicEngine, Outcome
from .readings import Reading, Validity, read
from .rules import ActionSpec, Fact, Facts, Input, Rule, collect

__all__ = [
    "AGENT",
    "ActionSpec",
    "AutomationInfo",
    "Escalation",
    "Fact",
    "Facts",
    "Input",
    "LogicDecision",
    "LogicEngine",
    "Outcome",
    "Reading",
    "Rule",
    "Validity",
    "automations_for",
    "collect",
    "read",
]
