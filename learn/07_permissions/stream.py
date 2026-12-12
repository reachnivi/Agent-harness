"""Streaming: read the response as it arrives, and fold the pieces back into a message.

Two consumers want the same stream for opposite reasons: a UI wants every fragment NOW, and
the loop needs the finished message to continue. So the stream is read once, each fragment is
shown immediately, and the same fragments are folded into one message. One fold, written once
-- dsh calls this the BlockAssembler, and the reason to have exactly one is that delta
accumulation looks trivial and has several independently-wrong implementations.
"""

import codecs
import json
import urllib.request
from typing import Iterable, Iterator


def post_stream(url: str, payload: dict, api_key: str) -> Iterator[bytes]:
    """Streaming over HTTP is just *not* calling .read() with no argument: read(n) returns as
    soon as n bytes exist. That is the entire mechanism at this layer."""
    request = urllib.request.Request(
        url,
        data=json.dumps({**payload, "stream": True}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        while chunk := response.read(1024):
            yield chunk


def parse_sse(chunks: Iterable[bytes]) -> Iterator[dict]:
    """Server-Sent Events: `data: <json>` lines, a blank line ends an event, `[DONE]` ends all.

    The two bugs this avoids, both on perfectly valid input:
      1. A socket read boundary is NOT a line boundary -- `data: {"te` and `xt":"hi"}` arrive
         separately. So buffer across reads and only act on complete lines.
      2. A read can split a multi-byte character (an emoji is 4 bytes). `chunk.decode()` then
         raises on valid input. An incremental decoder holds the half-character until the
         rest arrives.
    """
    decoder = codecs.getincrementaldecoder("utf-8")()
    buffer, data = "", []
    for chunk in chunks:
        buffer += decoder.decode(chunk)
        *lines, buffer = buffer.split("\n")        # keep the incomplete last line
        for line in lines:
            line = line.rstrip("\r")
            if line.startswith("data:"):
                data.append(line[5:].lstrip(" "))
            elif line == "" and data:              # blank line: dispatch the event
                payload = "\n".join(data)
                data = []
                if payload.strip() == "[DONE]":
                    return
                yield json.loads(payload)


class Fold:
    """Accumulate OpenAI-style deltas into one assistant message.

    Text arrives as `delta.content` fragments. Tool calls arrive as `delta.tool_calls[i]`
    fragments keyed by `index`: the id and name usually come once, the arguments arrive in
    pieces and must be CONCATENATED, then parsed only when complete. Parse a fragment and you
    get a JSONDecodeError halfway through a perfectly good reply.
    """

    def __init__(self) -> None:
        self.text: list[str] = []
        self.calls: dict[int, dict] = {}
        self.finish_reason = "stop"

    def push(self, frame: dict) -> str:
        """Fold one frame in. Returns any new text, so the caller can show it immediately."""
        new_text = ""
        for choice in frame.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                new_text += delta["content"]
                self.text.append(delta["content"])
            for part in delta.get("tool_calls") or []:
                call = self.calls.setdefault(part.get("index", 0),
                                             {"id": "", "name": "", "arguments": ""})
                call["id"] = part.get("id") or call["id"]
                fn = part.get("function") or {}
                call["name"] = fn.get("name") or call["name"]
                call["arguments"] += fn.get("arguments") or ""   # concatenate, never parse
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]
        return new_text

    def message(self) -> dict:
        """The finished message, in exactly the shape the non-streaming API returns."""
        msg = {"role": "assistant", "content": "".join(self.text) or None}
        if self.calls:
            msg["tool_calls"] = [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": c["arguments"]}}
                for _, c in sorted(self.calls.items())]
        return msg
