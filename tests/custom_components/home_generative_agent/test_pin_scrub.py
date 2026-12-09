# ruff: noqa: S101
"""A spoken PIN is not written to the conversation history."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from custom_components.home_generative_agent.agent.pin_scrub import (
    HIDDEN,
    install_pin_scrub,
    scrub_message,
    scrub_value,
)


@pytest.mark.parametrize(
    "text",
    ["1234", "PIN 1234", "1 2 3 4", "one two three four", "PIN-code: 1, 2, 3, 4."],
)
def test_a_message_that_is_only_a_pin_is_hidden(text: str) -> None:
    out = scrub_message(HumanMessage(content=text))
    assert out.content == HIDDEN


@pytest.mark.parametrize(
    "text",
    [
        "turn on the light",
        "set the heating to 21 degrees",
        "I was born in 1985 and live at 12 Main Street",
        "",
        "12:34",
        "it's $1234",
    ],
)
def test_other_messages_are_left_alone(text: str) -> None:
    msg = HumanMessage(content=text)
    assert scrub_message(msg) is msg


def test_the_pin_argument_of_a_tool_call_is_hidden() -> None:
    msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "confirm_sensitive_action",
                "args": {"pin": "1234", "action_id": "a1"},
                "id": "t1",
            }
        ],
    )
    out = scrub_message(msg)
    assert out.tool_calls[0]["args"] == {"pin": HIDDEN, "action_id": "a1"}
    assert msg.tool_calls[0]["args"]["pin"] == "1234"  # the original is untouched


def test_an_alarm_code_is_hidden_but_other_code_is_not() -> None:
    msg = AIMessage(
        content="",
        tool_calls=[
            {"name": "alarm", "args": {"code": "4321"}, "id": "t1"},
            {"name": "py", "args": {"code": "print('hi')"}, "id": "t2"},
        ],
    )
    out = scrub_message(msg)
    assert out.tool_calls[0]["args"]["code"] == HIDDEN
    assert out.tool_calls[1]["args"]["code"] == "print('hi')"


def test_raw_openai_style_arguments_are_hidden() -> None:
    msg = AIMessage(
        content="",
        additional_kwargs={
            "tool_calls": [
                {
                    "id": "1",
                    "function": {"name": "x", "arguments": '{"pin": "1234", "a": 1}'},
                }
            ]
        },
    )
    out = scrub_message(msg)
    assert "1234" not in str(out.additional_kwargs)
    assert '"a": 1' in str(out.additional_kwargs)


def test_tool_messages_and_plain_values_pass_through() -> None:
    tm = ToolMessage(content="ok", tool_call_id="1")
    assert scrub_value([tm, "x", 3, {"a": None}])[0] is tm


async def test_the_saved_history_has_no_pin_and_the_running_turn_keeps_it() -> None:
    saver = MemorySaver()
    install_pin_scrub(saver)
    install_pin_scrub(saver)  # twice is the same as once
    human = HumanMessage(content="1234", id="h1")
    ai = AIMessage(
        content="",
        id="a1",
        tool_calls=[{"name": "confirm", "args": {"pin": "1234"}, "id": "t1"}],
    )
    keep = HumanMessage(content="turn on the lamp", id="h2")
    checkpoint = {
        "v": 1,
        "id": "1",
        "ts": "2026-01-01T00:00:00+00:00",
        "channel_values": {"messages": [keep, human, ai]},
        "channel_versions": {"messages": 1},
        "versions_seen": {},
        "pending_sends": [],
    }
    cfg = {"configurable": {"thread_id": "t", "checkpoint_ns": ""}}
    await saver.aput(cfg, checkpoint, {"source": "loop", "step": 0}, {"messages": 1})

    # What the running turn holds is not changed.
    assert human.content == "1234"
    assert ai.tool_calls[0]["args"]["pin"] == "1234"

    saved = await saver.aget_tuple(cfg)
    msgs = saved.checkpoint["channel_values"]["messages"]
    assert [m.content for m in msgs if isinstance(m, HumanMessage)] == [
        "turn on the lamp",
        HIDDEN,
    ]
    assert msgs[2].tool_calls[0]["args"]["pin"] == HIDDEN
    assert "1234" not in repr(saved)
