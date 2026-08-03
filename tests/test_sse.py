"""Unit tests for proxy.sse — synthetic SSE replay of cached completions."""

from __future__ import annotations

import json

import pytest

from proxy.sse import replay_as_sse, split_content


# ---------------------------------------------------------------------------
# split_content
# ---------------------------------------------------------------------------


def test_split_content_empty():
    assert split_content("") == []


def test_split_content_none_chunk_size():
    text = "Hello world foo bar"
    assert split_content(text, None) == [text]


def test_split_content_single_word_per_chunk():
    result = split_content("Hello world", words_per_chunk=1)
    # With trailing space split as separate whitespace token, we expect
    # ["Hello ", "world"] — concatenation must equal the original.
    assert "".join(result) == "Hello world"
    assert len(result) == 2


def test_split_content_two_words_per_chunk():
    result = split_content("one two three four five", words_per_chunk=2)
    assert "".join(result) == "one two three four five"
    for segment in result[:-1]:
        # each non-last segment should contain at most 2 words
        words_in_seg = segment.split()
        assert len(words_in_seg) <= 2


def test_split_content_preserves_newlines():
    text = "line one\nline two\nline three"
    result = split_content(text, words_per_chunk=2)
    assert "".join(result) == text


def test_split_content_large_chunk_size():
    """When chunk_size > word count the whole text comes back in one piece."""
    text = "short message"
    result = split_content(text, words_per_chunk=100)
    assert result == [text]


def test_split_content_default_words_per_chunk():
    """Default (3 words/chunk) produces multiple segments for longer text."""
    text = "one two three four five six"
    result = split_content(text)  # default=3
    assert "".join(result) == text
    assert len(result) >= 2


# ---------------------------------------------------------------------------
# replay_as_sse — basic structure
# ---------------------------------------------------------------------------


def _collect_frames(gen) -> list[dict | str]:
    """Drive the async generator synchronously and return parsed frames."""
    import asyncio

    async def _drain():
        frames = []
        async for chunk in gen:
            text = chunk.decode()
            for line in text.strip().split("\n\n"):
                line = line.strip()
                if not line:
                    continue
                if line.startswith("data: "):
                    payload = line[6:]
                    if payload == "[DONE]":
                        frames.append("[DONE]")
                    else:
                        frames.append(json.loads(payload))
        return frames

    return asyncio.get_event_loop().run_until_complete(_drain())


_COMPLETION = {
    "id": "chatcmpl-cache-abc123",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from upstream!"},
            "finish_reason": "stop",
        }
    ],
}


def test_replay_starts_with_role_announcement():
    frames = _collect_frames(replay_as_sse(_COMPLETION))
    first = frames[0]
    assert isinstance(first, dict)
    assert first["choices"][0]["delta"] == {"role": "assistant"}
    assert first["choices"][0]["finish_reason"] is None


def test_replay_ends_with_done_sentinel():
    frames = _collect_frames(replay_as_sse(_COMPLETION))
    assert frames[-1] == "[DONE]"


def test_replay_second_to_last_is_finish_chunk():
    frames = _collect_frames(replay_as_sse(_COMPLETION))
    finish_frame = frames[-2]
    assert isinstance(finish_frame, dict)
    assert finish_frame["choices"][0]["finish_reason"] == "stop"
    assert finish_frame["choices"][0]["delta"] == {}


def test_replay_content_reassembles_correctly():
    frames = _collect_frames(replay_as_sse(_COMPLETION))
    # Collect all content deltas
    content_parts = [
        f["choices"][0]["delta"].get("content", "")
        for f in frames
        if isinstance(f, dict) and f["choices"][0]["delta"].get("content")
    ]
    assert "".join(content_parts) == "Hello from upstream!"


def test_replay_chunk_ids_are_consistent():
    """All chunk objects must share the same ``id``."""
    frames = _collect_frames(replay_as_sse(_COMPLETION))
    ids = {f["id"] for f in frames if isinstance(f, dict)}
    assert len(ids) == 1
    assert list(ids)[0] == "chatcmpl-cache-abc123"


def test_replay_model_propagated():
    frames = _collect_frames(replay_as_sse(_COMPLETION))
    models = {f["model"] for f in frames if isinstance(f, dict)}
    assert models == {"gpt-4o-mini"}


def test_replay_object_type():
    frames = _collect_frames(replay_as_sse(_COMPLETION))
    for frame in frames:
        if isinstance(frame, dict):
            assert frame["object"] == "chat.completion.chunk"


# ---------------------------------------------------------------------------
# replay_as_sse — chunking behaviour
# ---------------------------------------------------------------------------


def test_replay_one_word_per_chunk():
    frames = _collect_frames(replay_as_sse(_COMPLETION, words_per_chunk=1))
    content_frames = [
        f for f in frames
        if isinstance(f, dict) and f["choices"][0]["delta"].get("content")
    ]
    # "Hello from upstream!" → at least 3 words → at least 3 content frames
    assert len(content_frames) >= 3


def test_replay_single_chunk_no_split():
    frames = _collect_frames(replay_as_sse(_COMPLETION, words_per_chunk=None))
    content_frames = [
        f for f in frames
        if isinstance(f, dict) and f["choices"][0]["delta"].get("content")
    ]
    assert len(content_frames) == 1
    assert content_frames[0]["choices"][0]["delta"]["content"] == "Hello from upstream!"


# ---------------------------------------------------------------------------
# replay_as_sse — edge cases
# ---------------------------------------------------------------------------


def test_replay_empty_content():
    completion = {
        **_COMPLETION,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
    }
    frames = _collect_frames(replay_as_sse(completion))
    content_frames = [
        f for f in frames
        if isinstance(f, dict) and f["choices"][0]["delta"].get("content")
    ]
    # Empty content means zero content chunks
    assert content_frames == []
    assert frames[-1] == "[DONE]"


def test_replay_none_content():
    completion = {
        **_COMPLETION,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": None}, "finish_reason": "stop"}],
    }
    frames = _collect_frames(replay_as_sse(completion))
    assert frames[-1] == "[DONE]"


def test_replay_custom_finish_reason():
    completion = {
        **_COMPLETION,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "length"}
        ],
    }
    frames = _collect_frames(replay_as_sse(completion))
    finish_frame = frames[-2]
    assert finish_frame["choices"][0]["finish_reason"] == "length"


def test_replay_missing_choices():
    completion = {"id": "chatcmpl-x", "created": 1700000000, "model": "m"}
    frames = _collect_frames(replay_as_sse(completion))
    # Should not raise; should emit role + finish + DONE
    assert frames[-1] == "[DONE]"
