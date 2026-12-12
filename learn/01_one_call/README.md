# Step 01 — One call

**The one idea:** an LLM API is an HTTP POST with a JSON body. Nothing more.

## Read this first

`agent.py` — all of it. It is ~40 lines, and `post()` is the whole "SDK".

## Run it

```bash
ollama serve                    # another terminal
ollama pull qwen3-coder
uv run learn/01_one_call/agent.py "say hello in five words"
uv run learn/01_one_call/agent.py --raw "hi"
```

## Do this

1. Run `--raw` once and read the entire response. Find `choices`, `message`, `finish_reason`,
   and `usage`. Everything later in this ladder is built from these fields.
2. Point it at a different server by changing `LEARN_BASE_URL`. No code changes. That a model
   is just a URL is the first thing worth internalizing.

## Break it on purpose

- Set `LEARN_MODEL=does-not-exist`. Read the error. You will see this again.
- Remove the `Authorization` header and point at a real API. Read *that* error too.

## What to notice

The request is a **list** of messages, even for a single question. Step 02 is about why.
