# Step 06 — Streaming

**The one idea:** read the reply as it arrives, show each fragment immediately, and fold the
same fragments into the message the loop already understands.

**New since step 05:** `diff -ru learn/05_tool_registry learn/06_streaming` — a new file
(`stream.py`); the loop changes in about six lines.

## Read this first

1. `parse_sse()` in `stream.py` — the whole SSE format, by hand, in ~20 lines.
2. `Fold` — how fragments become a message. Note `arguments` is **concatenated, never parsed**
   until complete.
3. The marked block in `run_agent()` — the only real change to the loop.

## Run it

```bash
uv run learn/06_streaming/agent.py "count to ten slowly, then roll a d20"
```

## Break it on purpose

- In `parse_sse`, replace the incremental decoder with `chunk.decode()`. Run the test
  `test_a_multibyte_character_split_across_reads`. It fails on perfectly valid input.
- In `Fold.push`, `json.loads()` each arguments fragment as it arrives. Watch it explode
  halfway through a good reply.
- Drop `index` and key calls by position. Ask for two tools at once.

## What to notice

The loop barely changed. Streaming is a **transport** concern; a fold that returns the same
message shape as the non-streaming API keeps it out of everything above.
