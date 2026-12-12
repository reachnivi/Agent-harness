import json
import sys

import pytest

from conftest import load_step


def sse(*frames) -> bytes:
    return b"".join(f"data: {json.dumps(f)}\n\n".encode() for f in frames) + b"data: [DONE]\n\n"


def call(name, args, cid="c1"):
    return sse({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}}]})


def say(text):
    return sse({"choices": [{"delta": {"content": text}}]})


@pytest.fixture
def setup(tmp_path, monkeypatch):
    agent = load_step("07_permissions")
    policy = load_step("07_permissions", "policy")
    monkeypatch.setattr(agent, "ROOT", tmp_path)

    def run(bodies, gate):
        monkeypatch.setattr(agent, "post_stream", lambda u, p, k: [bodies.pop(0)])
        return agent.run_agent("go", gate=gate, guards=[policy.PathGuard(tmp_path)])

    return agent, policy, tmp_path, run


def test_a_declined_write_is_a_result_and_the_file_is_untouched(setup):
    agent, policy, root, run = setup
    gate = policy.Gate({"write_file": policy.ASK}, ask=lambda n, a: False)
    answer, history = run([call("write_file", {"path": "x.txt", "content": "hi"}),
                           say("Okay, I won't write it.")], gate)
    assert history[2]["content"] == "Error: the user declined to run this tool"
    assert not (root / "x.txt").exists()
    assert answer == "Okay, I won't write it.", "the model must get to adapt"


def test_an_approved_write_happens(setup):
    agent, policy, root, run = setup
    gate = policy.Gate({"write_file": policy.ASK}, ask=lambda n, a: True)
    run([call("write_file", {"path": "x.txt", "content": "hi"}), say("done")], gate)
    assert (root / "x.txt").read_text() == "hi"


def test_the_guard_beats_an_allow_everything_gate(setup):
    """THE distinction: configuration must not be able to switch off an invariant."""
    agent, policy, root, run = setup
    gate = policy.Gate({}, default=policy.ALLOW)          # the most permissive config possible
    _, history = run([call("read_file", {"path": "../../etc/passwd"}), say("ok")], gate)
    assert "outside the project root" in history[2]["content"]


def test_the_guard_runs_before_a_human_is_asked(setup):
    """No point asking someone to approve what an invariant will refuse anyway."""
    agent, policy, root, run = setup
    asked = []
    gate = policy.Gate({}, default=policy.ASK, ask=lambda n, a: asked.append(n) or True)
    run([call("write_file", {"path": "/etc/evil", "content": "x"}), say("ok")], gate)
    assert asked == []


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_a_symlink_pointing_outside_is_refused(setup, tmp_path_factory):
    agent, policy, root, run = setup
    outside = tmp_path_factory.mktemp("outside") / "secret.txt"
    outside.write_text("secret")
    (root / "innocent.txt").symlink_to(outside)
    gate = policy.Gate({}, default=policy.ALLOW)
    _, history = run([call("read_file", {"path": "innocent.txt"}), say("ok")], gate)
    assert "outside the project root" in history[2]["content"]


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_a_symlink_loop_is_refused_on_every_python_version(setup):
    agent, policy, root, run = setup
    (root / "a").symlink_to(root / "b")
    (root / "b").symlink_to(root / "a")
    _, history = run([call("read_file", {"path": "a"}), say("ok")],
                     policy.Gate({}, default=policy.ALLOW))
    assert history[2]["content"].startswith("Error: unusable path")


def test_deny_is_explained_to_the_model(setup):
    agent, policy, root, run = setup
    _, history = run([call("roll_dice", {}), say("ok")],
                     policy.Gate({"roll_dice": policy.DENY}))
    assert "denied by policy" in history[2]["content"]
