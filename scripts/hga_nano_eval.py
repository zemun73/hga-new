#!/usr/bin/env python3
# ruff: noqa: T201, D103 - a command line script
"""
Score the rules and a small model on made-up events, and time the model.

    python3 scripts/hga_nano_eval.py                        # rules only
    python3 scripts/hga_nano_eval.py http://HOST:8080       # a llama.cpp server

Only Python is needed. The events are invented and hand-labelled, so the result
says nothing about your house; it compares deciders on the same questions.
"""

import importlib.util
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORE = ROOT.parent / "custom_components/home_generative_agent/hga_new/nano/core.py"
spec = importlib.util.spec_from_file_location("nano_core", CORE)
core = importlib.util.module_from_spec(spec)
sys.modules["nano_core"] = core
spec.loader.exec_module(core)


def ask(url, event):
    body = {
        "messages": core.messages(event),
        "temperature": 0,
        "max_tokens": 60,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "decision", "schema": core.SCHEMA},
        },
    }
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def report(name, cases, answers):
    right = missed = false = 0
    for case, got in zip(cases, answers):
        want = (case["action"], case["task"])
        right += got is not None and (got.action, got.task) == want
        wants = want[0] in ("task", "escalate")
        acts = got is not None and got.action in ("task", "escalate")
        missed += wants and not acts
        false += acts and not wants
    print(
        f"{name}: correct {right}/{len(cases)}, missed {missed}, "
        f"false alarms {false}, invalid {sum(a is None for a in answers)}"
    )


def main():
    cases = json.loads((ROOT / "hga_nano_scenarios.json").read_text())
    report("rules", cases, [core.rules(c["event"]) for c in cases])
    if len(sys.argv) < 2:
        return
    answers, seconds = [], []
    for case in cases:
        start = time.perf_counter()
        answers.append(core.parse(ask(sys.argv[1], case["event"])))
        seconds.append(time.perf_counter() - start)
    report("model", cases, answers)
    seconds.sort()
    print(
        f"seconds per event: median {seconds[len(seconds) // 2]:.2f}, "
        f"95% under {seconds[int(len(seconds) * 0.95)]:.2f}"
    )


if __name__ == "__main__":
    main()
