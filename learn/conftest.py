"""Test plumbing for the ladder. Not part of any lesson.

Every step lives in a folder whose name starts with a digit (`04_loop`), which is not a valid
Python package name, and every step's main file is called `agent.py`. Importing them normally
would collide in `sys.modules` -- the second `import agent` would silently return the first
step's module, and a test would pass against the wrong code.

So each step is loaded by PATH under a unique module name. That is the only job of this file.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

LEARN = Path(__file__).parent


def load_step(step: str, module: str = "agent"):
    """Import `learn/<step>/<module>.py` fresh, under a name no other step can collide with.

    Later steps span several files (`from registry import Registry`), and several steps have a
    file with the same name. So before loading, the step's own folder goes first on sys.path
    and any cached sibling module is evicted -- otherwise step 06's `import registry` would
    quietly reuse step 05's, and the test would exercise last step's code.
    """
    step_dir = LEARN / step
    for entry in list(sys.path):
        if Path(entry).parent == LEARN:          # another step's folder from an earlier load
            sys.path.remove(entry)
    sys.path.insert(0, str(step_dir))
    for sibling in step_dir.glob("*.py"):
        if not sibling.name.startswith("test_"):
            sys.modules.pop(sibling.stem, None)

    path = step_dir / f"{module}.py"
    name = f"learn_{step}_{module}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # some modules (dataclasses) look themselves up here
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def step():
    """`step("04_loop")` -> the freshly-imported agent module for that step."""
    return load_step


class FakeModel:
    """A scripted OpenAI-format model: give it replies, it returns them in order.

    Records every request so a test can assert on what the agent actually SENT -- which is
    where most agent bugs live, since the reply is fake but the request is real.
    """

    def __init__(self, *replies: dict):
        self.replies = list(replies)
        self.requests: list[dict] = []

    def __call__(self, url, payload, **_):
        # A DEEP COPY, not the object. The agent keeps appending to the same `messages` list
        # after sending it, so storing a reference records a future the server never saw: the
        # "second request" would show four messages when the wire carried three. The real
        # transport serializes at send time (json.dumps); a fake must snapshot at send time
        # too, or it tests a different program than the one that runs.
        self.requests.append(copy.deepcopy(payload))
        if not self.replies:
            raise AssertionError(f"the agent made request #{len(self.requests)} "
                                 f"but only {len(self.requests) - 1} replies were scripted")
        return self.replies.pop(0)


def text_reply(text: str) -> dict:
    return {"choices": [{"finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}]}


def tool_reply(*calls: tuple[str, str, str]) -> dict:
    """calls: (id, name, arguments_json_string) -- arguments are a STRING on the wire."""
    return {"choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": i, "type": "function",
                        "function": {"name": n, "arguments": a}} for i, n, a in calls],
    }}]}
