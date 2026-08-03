"""Tier-1 exact-match cache backed by Redis KV.

Each cached entry is stored as a JSON-serialized chat-completion object.
The key is the hex string produced by ``keys.make_exact_key``; the TTL
comes from ``config.CacheConfig.ttl_seconds``.

Responsibilities of this module
--------------------------------
* ``get`` / ``set`` — thin async wrappers around the Redis GET/SET commands.
* ``assemble_streaming_response`` — reconstruct a full completion dict from
  the raw SSE bytes accumulated in the streaming path's *sink* list.
* ``mutate_hit_response`` — rewrite ``id`` and ``created`` on every cache
  hit so downstream clients never observe duplicate completion IDs.
"""
from __future__ import annotations

import json
import time
import uuid

from redis.asyncio import Redis


# ---------------------------------------------------------------------------
# Redis get / set
# ---------------------------------------------------------------------------


async def get(client: Redis, key: str) -> dict | None:
    """Return the cached completion for *key*, or ``None`` on a miss.

    A ``None`` return can mean either a genuine miss *or* that the entry's TTL
    has expired — both cases are treated identically by the caller.
    """
    raw: bytes | None = await client.get(key)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return None


async def set(client: Redis, key: str, value: dict, ttl: int) -> None:
    """Store *value* under *key* with a TTL of *ttl* seconds."""
    await client.set(key, json.dumps(value, separators=(",", ":")), ex=ttl)


# ---------------------------------------------------------------------------
# Response assembly (streaming → full completion)
# ---------------------------------------------------------------------------


def assemble_streaming_response(chunks: list[bytes]) -> dict | None:
    """Reconstruct a complete chat-completion dict from raw SSE *chunks*.

    The *chunks* list is the sink populated during upstream streaming.  Each
    element may contain one or more ``data: ...\\n\\n`` lines.

    Returns ``None`` if the stream contained no parseable data chunks (e.g.
    the upstream returned an error stream).
    """
    raw_text = b"".join(chunks).decode("utf-8", errors="replace")

    completion_id: str | None = None
    model: str | None = None
    created: int | None = None
    role = "assistant"
    content_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict | None = None

    for line in raw_text.splitlines():
        line = line.strip()
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            continue
        try:
            chunk = json.loads(data)
        except (json.JSONDecodeError, ValueError):
            continue

        if completion_id is None:
            completion_id = chunk.get("id")
            model = chunk.get("model")
            created = chunk.get("created")

        for choice in chunk.get("choices", []):
            delta = choice.get("delta", {})
            if delta.get("role"):
                role = delta["role"]
            if delta.get("content"):
                content_parts.append(delta["content"])
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

        if chunk.get("usage"):
            usage = chunk["usage"]

    if completion_id is None:
        return None

    completion: dict = {
        "id": completion_id,
        "object": "chat.completion",
        "created": created or int(time.time()),
        "model": model or "",
        "choices": [
            {
                "index": 0,
                "message": {"role": role, "content": "".join(content_parts)},
                "finish_reason": finish_reason or "stop",
            }
        ],
    }
    if usage:
        completion["usage"] = usage
    return completion


# ---------------------------------------------------------------------------
# Hit-response mutation
# ---------------------------------------------------------------------------


def mutate_hit_response(completion: dict) -> dict:
    """Return a copy of *completion* with a fresh ``id`` and ``created``.

    Rewriting these fields on every cache hit ensures that clients never
    observe duplicate completion IDs across repeated requests.
    """
    out = dict(completion)
    out["id"] = f"chatcmpl-cache-{uuid.uuid4().hex[:12]}"
    out["created"] = int(time.time())
    return out


