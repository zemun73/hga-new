"""
Keep a spoken PIN out of the saved conversation.

The PIN is checked against the user's message while the turn runs. After that
it has no job: a PIN from an earlier turn is refused anyway. Yet the message,
and the tool call the model made with the PIN in it, would be written to the
conversation history (the checkpointer) and stay there. This wraps the
checkpointer so that what is *written* has the PIN hidden. The turn that is
running keeps its own copy and still sees the PIN.

Only what is certainly a PIN is hidden: a user message that is nothing but a
PIN (digits, spoken digits, a label such as "PIN"), and a ``pin`` argument of
a tool call. Other text is left alone, so nothing else changes.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from .helpers import _only_a_pin_reply, pin_digits

HIDDEN = "[PIN hidden]"
_PIN_KEYS = ("pin", "pin_code")
_CODE_KEY = "code"  # an alarm code: hidden only when the value looks like one
_CODE_VALUE = re.compile(r"[\d\s,.\-]{3,12}")
_ARG_JSON = re.compile(r'("(?:pin|pin_code)"\s*:\s*)"[^"]*"', re.IGNORECASE)
_CODE_JSON = re.compile(r'("code"\s*:\s*)"[\d\s,.\-]{3,12}"', re.IGNORECASE)


def _is_pin_only(text: str) -> bool:
    return (
        bool(text.strip()) and _only_a_pin_reply(text) and pin_digits(text) is not None
    )


def _scrub_args(args: Any) -> Any:
    if not isinstance(args, dict):
        return args
    out = dict(args)
    for key in _PIN_KEYS:
        if key in out:
            out[key] = HIDDEN
    code = out.get(_CODE_KEY)
    if isinstance(code, (str, int)) and _CODE_VALUE.fullmatch(str(code)):
        out[_CODE_KEY] = HIDDEN
    return out if out != args else args


def scrub_message(msg: BaseMessage) -> BaseMessage:
    """Return *msg* with a PIN hidden, or the same object when it has none."""
    if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
        if _is_pin_only(msg.content):
            return msg.model_copy(update={"content": HIDDEN})
        return msg
    if isinstance(msg, AIMessage):
        changed: dict[str, Any] = {}
        calls = [dict(c) for c in msg.tool_calls]
        new_calls = [{**c, "args": _scrub_args(c.get("args"))} for c in calls]
        if new_calls != calls:
            changed["tool_calls"] = new_calls
        raw = msg.additional_kwargs.get("tool_calls")
        if isinstance(raw, list):
            fixed = [_scrub_raw_call(c) for c in raw]
            if fixed != raw:
                changed["additional_kwargs"] = {
                    **msg.additional_kwargs,
                    "tool_calls": fixed,
                }
        return msg.model_copy(update=changed) if changed else msg
    return msg


def _scrub_raw_call(call: Any) -> Any:
    fn = call.get("function") if isinstance(call, dict) else None
    if not isinstance(fn, dict) or not isinstance(fn.get("arguments"), str):
        return call
    try:
        json.loads(fn["arguments"])
    except ValueError:
        return call
    hidden = _ARG_JSON.sub(lambda m: f'{m.group(1)}"{HIDDEN}"', fn["arguments"])
    hidden = _CODE_JSON.sub(lambda m: f'{m.group(1)}"{HIDDEN}"', hidden)
    return (
        call
        if hidden == fn["arguments"]
        else {**call, "function": {**fn, "arguments": hidden}}
    )


def scrub_value(value: Any) -> Any:
    """Return *value* with every PIN inside it hidden (a copy when it changed)."""
    if isinstance(value, BaseMessage):
        return scrub_message(value)
    if isinstance(value, list):
        out = [scrub_value(v) for v in value]
        return (
            out if any(a is not b for a, b in zip(out, value, strict=True)) else value
        )
    if isinstance(value, tuple):
        out_t = tuple(scrub_value(v) for v in value)
        same = all(a is b for a, b in zip(out_t, value, strict=True))
        return value if same else out_t
    if isinstance(value, dict):
        out_d = {k: scrub_value(v) for k, v in value.items()}
        return value if all(out_d[k] is value[k] for k in value) else out_d
    return value


def scrub_checkpoint(checkpoint: Any) -> Any:
    """Return the checkpoint with a PIN hidden in its channel values."""
    if not isinstance(checkpoint, dict):
        return checkpoint
    values = checkpoint.get("channel_values")
    if not isinstance(values, dict):
        return checkpoint
    new_values = scrub_value(values)
    return (
        checkpoint
        if new_values is values
        else {**checkpoint, "channel_values": new_values}
    )


def install_pin_scrub(saver: Any) -> None:
    """Make *saver* hide a PIN in whatever it writes (once; safe to call twice)."""
    base = type(saver)
    if getattr(base, "_hga_pin_scrub", False):
        return

    async def aput(
        self: Any, config: Any, checkpoint: Any, *args: Any, **kw: Any
    ) -> Any:
        return await base.aput(self, config, scrub_checkpoint(checkpoint), *args, **kw)

    async def aput_writes(
        self: Any, config: Any, writes: Any, *args: Any, **kw: Any
    ) -> Any:
        return await base.aput_writes(
            self, config, scrub_value(list(writes)), *args, **kw
        )

    saver.__class__ = type(
        base.__name__,
        (base,),
        {"aput": aput, "aput_writes": aput_writes, "_hga_pin_scrub": True},
    )
