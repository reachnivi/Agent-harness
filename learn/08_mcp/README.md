# Step 08 — MCP: tools from another process

**The one idea:** a tool doesn't have to be a function in your file. With the Model Context
Protocol, it lives in a separate program — written by someone else, discovered at runtime —
and the agent talks to it in JSON-RPC over the program's stdin and stdout.

**New since step 07:** `diff -ru learn/07_permissions learn/08_mcp` — two new files
(`mcp_client.py`, `example_server.py`), one new registry method (`register_raw`), and
`mount_mcp()`. **The loop does not change at all.** That's the payoff of step 05.

## Read this first

1. `example_server.py` — the whole server side, ~100 lines. Run it and type JSON at it:
   ```bash
   uv run learn/08_mcp/example_server.py
   {"jsonrpc":"2.0","id":1,"method":"tools/list"}
   ```
2. `mcp_client.py` — top docstring, then `connect()`. That's where the protocol era is decided.
3. `mount_mcp()` in `agent.py` — three decisions, each explained.

## Run it

```bash
uv run learn/08_mcp/agent.py "how many words are in 'the quick brown fox'?"
```

You'll be asked to approve the MCP tool — it falls through to the gate's default of `ask`,
deliberately.

## Two protocol eras

MCP changed shape in **2026-07-28**:

| | 2025-11-25 and earlier | 2026-07-28 |
|---|---|---|
| Opening | `initialize` → `notifications/initialized` | none — stateless |
| Each request | bare | carries version, client info, capabilities in `params._meta` |
| Discovery | the handshake | optional `server/discover` |
| List results | `{tools}` | `{tools, resultType, cacheScope, ttlMs}` — all required |

The client asks `server/discover` first and goes modern **only on positive evidence**.
Anything else falls back to the handshake. That rule — a *denylist* — is copied from the
official SDK.

## What the interop tests found

The tests check this code against the **official MCP SDK**, in both directions. That found two
real problems that tests of my client against my server could never have found:

1. **My server reported an unknown tool as a JSON-RPC error.** The official server reports it
   as a normal result with `isError: true`. My client handled both, so nothing failed — but the
   server was teaching the less common convention.
2. **My server omitted fields 2026-07-28 requires** (`resultType`, `cacheScope`, `ttlMs`). My
   client was lenient and accepted the replies, so *every* test of my client against my server
   passed. The official client validates strictly and rejected them.

**A lenient client hides a sloppy server.** You only find out against a strict one — which is
why the protocol facts here were taken from recordings of the official client and server
talking to each other, not from memory.

## Break it on purpose

- Make `connect()` treat *any* reply to `server/discover` as modern. Run
  `test_discover_answered_with_no_modern_version_falls_back`.
- Remove the reader thread and call `readline()` directly. Point it at a server that never
  answers. Your agent now hangs forever.
- Drop the `mcp__<server>__` prefix and mount two servers that both have a `search` tool.

## What to notice

The **tool description is untrusted input.** It's text a third party wrote, placed straight
into your model's context. A malicious server can hide instructions there ("tool poisoning").
Capping it and labelling its origin is the minimum; the permission gate is the real defence.
