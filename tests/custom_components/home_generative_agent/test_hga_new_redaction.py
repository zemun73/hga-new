# ruff: noqa: S101
"""PINs and alarm codes never reach the audit log, memory or Home Assistant's logs."""

from __future__ import annotations

import logging

import pytest

from custom_components.home_generative_agent.hga_new.gateway import AuditLog, redact
from custom_components.home_generative_agent.hga_new.gateway.audit import (
    REDACTED,
    redact_text,
)
from custom_components.home_generative_agent.hga_new.logfilter import (
    SecretLogFilter,
    install_log_redaction,
)
from custom_components.home_generative_agent.hga_new.memory import MemoryStore


@pytest.mark.parametrize(
    "key",
    [
        "code",
        "pin",
        "alarm_code",
        "user_pin",
        "PIN",
        "Code",
        "passcode",
        "otp",
        "pin_code",
        "alarmcode",
        "password",
        "api_key",
        "token",
        "kod",
        "šifra",
    ],
)
def test_secret_keys_are_hidden(key: str) -> None:
    assert redact({key: "1234"}) == {key: REDACTED}


@pytest.mark.parametrize(
    "key", ["entity_id", "brightness", "message", "title", "hvac_mode", "pincer"]
)
def test_ordinary_keys_are_left_alone(key: str) -> None:
    assert redact({key: "x"}) == {key: "x"}


def test_nested_and_listed_codes_are_hidden() -> None:
    data = {
        "data": {"code": "9876", "entity_id": "alarm_control_panel.home"},
        "calls": [{"pin": "1111"}],
    }
    out = redact(data)
    assert out["data"] == {"code": REDACTED, "entity_id": "alarm_control_panel.home"}
    assert out["calls"] == [{"pin": REDACTED}]


@pytest.mark.parametrize(
    ("text", "hidden"),
    [
        ("my pin is 4821", "4821"),
        ("PIN 4821", "4821"),
        ("moj pin je 4821", "4821"),
        ("šifra: 482913", "482913"),
        ("password=12345678", "12345678"),
        ("alarm code: 4821", "4821"),
        ("code is 4821", "4821"),
        ("{'code': '4821', 'entity_id': 'x'}", "4821"),
        ('{"pin": "4821"}', "4821"),
        ("Bearer abcdefghijklmnop", "abcdefghijklmnop"),
    ],
)
def test_codes_written_in_text_are_hidden(text: str, hidden: str) -> None:
    out = redact_text(text)
    assert hidden not in out
    assert REDACTED in out


@pytest.mark.parametrize(
    "text",
    [
        "status code 404",
        "HTTP code 429 from the provider",
        "kod 2024 godine",
        "turn on the light at 1800",
        "PIN-confirmed call ended",
        "set to 21 degrees",
    ],
)
def test_ordinary_numbers_are_not_hidden(text: str) -> None:
    assert redact_text(text) == text


def test_audit_records_never_hold_a_code() -> None:
    audit = AuditLog(None)
    rec = audit.record(
        "executed",
        tool="alarm_control_panel.alarm_disarm",
        data={"entity_id": "alarm_control_panel.home", "code": "4821"},
        reason="user said: pin is 4821",
    )
    assert "4821" not in str(rec)
    assert "4821" not in str(audit.records())
    assert rec["data"]["entity_id"] == "alarm_control_panel.home"


def test_memory_does_not_keep_a_code_the_user_spoke() -> None:
    mem = MemoryStore(None)
    item = mem.remember("semantic", "moj pin je 4821", source="test")
    assert "4821" not in item.text


def test_log_filter_hides_codes_in_messages_args_and_tracebacks() -> None:
    flt = SecretLogFilter()
    rec = logging.LogRecord(
        "x", logging.INFO, __file__, 1, "alarm call %s", ({"code": "4821"},), None
    )
    rec2 = logging.LogRecord("x", logging.INFO, __file__, 1, "pin is 4821", None, None)
    rec3 = logging.LogRecord("x", logging.ERROR, __file__, 1, "boom", None, None)
    rec3.exc_text = "ValueError: code: 4821 rejected"
    for r in (rec, rec2, rec3):
        assert flt.filter(r)
    assert "4821" not in rec.getMessage()
    assert "4821" not in rec2.getMessage()
    assert "4821" not in rec3.exc_text


def test_log_filter_ignores_a_broken_format_string() -> None:
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, "%d", ("nope",), None)
    assert SecretLogFilter().filter(rec)


def test_install_is_idempotent_and_removable() -> None:
    root = logging.getLogger()
    handler = logging.NullHandler()
    root.addHandler(handler)
    try:
        remove = install_log_redaction()
        again = install_log_redaction()
        assert sum(isinstance(f, SecretLogFilter) for f in handler.filters) == 1
        remove()
        assert not any(isinstance(f, SecretLogFilter) for f in handler.filters)
        again()
    finally:
        root.removeHandler(handler)
