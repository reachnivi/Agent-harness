# Step 02 — Conversation state

**The one idea:** the API is stateless. The `messages` list *is* the agent's memory, and
your code owns it.

**New since step 01:** `diff -ru learn/01_one_call learn/02_chat` — a list that grows.

## Read this first

`turn()` in `agent.py`. Three lines do the work: append yours, send all, append theirs.

## Run it

```bash
uv run learn/02_chat/agent.py
```

Tell it your name, talk about something else for three turns, then ask what your name is.
Then type `dump` and read the raw list.

## Break it on purpose

- Change `turn()` to send only `messages[-1:]` instead of the whole list. Watch the memory
  vanish. That is "compaction done badly", and it is what every context strategy is trying
  not to be.
- Comment out `messages.append(reply)`. From the model's side every turn now looks like the
  first.

## What to notice

You resend the **whole transcript** every turn and pay for it every time. That single fact is
why context engineering (step 09) exists.
