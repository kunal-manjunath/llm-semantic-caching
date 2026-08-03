"""Synthetic SSE replay for cached completions.

When a streaming request hits the cache we replay the stored non-streaming
completion as a sequence of SSE data-frames that closely mimic what a real
OpenAI streaming response looks like:

  data: {"id":…,"object":"chat.completion.chunk",…,"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

  data: {"id":…,…,"choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}

  …more content chunks…

  data: {"id":…,…,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

  data: [DONE]

Chunking strategy
-----------------
Content is split into *words* (space-separated tokens) and batched into
groups of ``words_per_chunk`` words before being emitted as a single SSE
frame.  This produces realistic-looking token-by-token streaming without
requiring access to the original token boundaries.

``words_per_chunk=1`` → one word per SSE frame (finest granularity).
``words_per_chunk=None`` → entire content in one frame (coarsest, minimises
                           client-side processing overhead).
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncGenerator


# ---------------------------------------------------------------------------
# Content splitting
# ---------------------------------------------------------------------------


def split_content(text: str, words_per_chunk: int | None = 3) -> list[str]:
    """Partition *text* into a list of word-batched segments.

    Parameters
    ----------
    text:
        The full assistant message text to split.
    words_per_chunk:
        Maximum number of whitespace-separated words per output segment.
        ``None`` returns the whole text as a single-element list.
        Trailing spaces / internal newlines are preserved so the
        reconstructed text equals ``text`` exactly.

    Returns
    -------
    list[str]
        Segments whose concatenation equals *text*.  Empty ``text`` yields
        an empty list.
    """
    if not text:
        return []
    if words_per_chunk is None:
        return [text]

    # Split at whitespace boundaries while keeping delimiters so that
    # concatenation is lossless.
    import re
    tokens = re.split(r"(\s+)", text)
    # tokens alternates: [word, ws, word, ws, …]; filter empties
    tokens = [t for t in tokens if t]

    segments: list[str] = []
    current_words = 0
    current: list[str] = []

    for token in tokens:
        current.append(token)
        if not token.strip():
            # whitespace token — does not count toward the word budget
            continue
        current_words += 1
        if current_words >= words_per_chunk:
            segments.append("".join(current))
            current = []
            current_words = 0

    if current:
        segments.append("".join(current))

    return segments


# ---------------------------------------------------------------------------
# SSE replay generator
# ---------------------------------------------------------------------------


async def replay_as_sse(
    completion: dict,
    *,
    words_per_chunk: int | None = 3,
) -> AsyncGenerator[bytes, None]:
    """Yield SSE-encoded bytes that replay a cached non-streaming *completion*.

    Parameters
    ----------
    completion:
        A chat-completion dict (already processed by
        ``exact.mutate_hit_response`` — i.e. fresh ``id`` and ``created``).
    words_per_chunk:
        How many words to batch per SSE content frame.  Use ``None`` to
        emit all content in one frame.

    Yields
    ------
    bytes
        UTF-8 encoded SSE frames, each terminated by ``\\n\\n``.

    Sequence emitted
    ----------------
    1. Role announcement chunk  — ``delta={"role": "assistant"}``
    2. One chunk per content segment
    3. Finish chunk             — ``delta={}, finish_reason=<value>``
    4. ``data: [DONE]\\n\\n``
    """
    completion_id: str = completion.get("id") or f"chatcmpl-cache-{uuid.uuid4().hex[:12]}"
    created: int = completion.get("created") or int(time.time())
    model: str = completion.get("model") or ""

    choices: list[dict] = completion.get("choices") or [{}]
    first_choice = choices[0] if choices else {}
    message: dict = first_choice.get("message") or {}
    content: str = message.get("content") or ""
    finish_reason: str = first_choice.get("finish_reason") or "stop"

    def _frame(delta: dict, finish: str | None = None) -> bytes:
        obj = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish,
                }
            ],
        }
        return ("data: " + json.dumps(obj, separators=(",", ":")) + "\n\n").encode()

    # 1. Role announcement
    yield _frame({"role": "assistant"})

    # 2. Content chunks
    for segment in split_content(content, words_per_chunk):
        yield _frame({"content": segment})

    # 3. Finish
    yield _frame({}, finish=finish_reason)

    # 4. Done sentinel
    yield b"data: [DONE]\n\n"
