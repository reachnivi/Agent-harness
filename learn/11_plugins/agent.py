"""Step 11 -- plugins: the loop stops growing.

By step 10, every capability had edited the loop: a policy check, a session, compaction, a
depth counter, a UI callback. Its signature had eight parameters, and adding a ninth capability
meant a ninth edit.

Here the loop is ~60 lines that know nothing about any of that (loop.py), a ~100-line kernel
lets plugins find each other by name and listen to the loop's events (kernel.py), and every
capability from steps 05-10 is a plugin (plugins.py). The agent below is just a LIST of them.

This is dshpy/ in miniature: same five ideas, a twentieth of the size. Read this, then
dshpy/core/ will look familiar instead of foreign.

Run:   uv run learn/11_plugins/agent.py "what is 17 * 23?"
"""

import json
import os
import sys
from pathlib import Path

import plugins
from kernel import App
import loop
from session import Session

HERE = Path(__file__).parent


def build_app(**overrides) -> App:
    """The profile. Comment out a row to remove a capability -- nothing else changes.

    Order does not matter: `inject` decides activation. The loop is mounted FIRST here on
    purpose, before the llm and tools it needs. It waits, then activates when they arrive.
    """
    root = overrides.get("root", os.environ.get("LEARN_ROOT", "."))
    app = App()
    app.mount(loop, max_steps=8)                    # waits for llm + tools
    app.mount(plugins.llm,
              base_url=os.environ.get("LEARN_BASE_URL", "http://localhost:11434/v1"),
              model=os.environ.get("LEARN_MODEL", "qwen3-coder"),
              api_key=os.environ.get("LEARN_API_KEY", "ollama"))
    app.mount(plugins.tool_registry)
    app.mount(plugins.core_tools, root=root)
    app.mount(plugins.permissions, root=root,
              rules={"get_time": "allow", "calculate": "allow", "read_file": "allow",
                     "task": "allow", "write_file": "ask"})
    app.mount(plugins.compaction, at_chars=int(os.environ.get("LEARN_COMPACT_AT", "24000")))
    app.mount(plugins.subagents)
    app.mount(plugins.stream_ui)
    servers = json.loads(os.environ.get("LEARN_MCP") or json.dumps(
        {"text": [sys.executable, str(HERE / "example_server.py")]}))
    if servers:
        app.mount(plugins.mcp, servers=servers)
    return app


if __name__ == "__main__":
    app = build_app()
    try:
        args = sys.argv[1:]
        path = None
        if "--session" in args:
            i = args.index("--session")
            path, args = args[i + 1], args[:i] + args[i + 2:]
        app.loop.run(" ".join(args) or "What is 17 * 23?", session=Session(path))
        print()
    finally:
        app.dispose()        # unwinds every plugin: tools removed, MCP servers stopped
