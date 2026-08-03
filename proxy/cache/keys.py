"""Request normalization and cache key computation.

Two keys are produced for every cacheable request:

* **namespace** — stable across different user messages for the same
  (model, system prompt, tools, auth-key) combination.  Used as a TAG
  filter for the tier-2 HNSW semantic search.

* **exact key** — includes the namespace plus normalized non-system
  messages and sampling parameters.  Used as the Redis KV key for
  tier-1 exact-match lookup.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any


# Sampling parameters that affect output determinism and should be part of
# the exact-match key.
_SAMPLING_PARAMS: tuple[str, ...] = (
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "n",
    "stop",
    "seed",
    "frequency_penalty",
    "presence_penalty",
    "logit_bias",
)


def _stable_json(obj: Any) -> str:
    """Serialize *obj* to compact JSON with sorted keys for stable hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _normalize_message(msg: dict) -> dict:
    """Return a normalized copy of a single chat message.

    * String content is stripped of leading/trailing whitespace.
    * Only ``role``, ``content``, and ``name`` are kept (ignores runtime-
      only fields such as ``refusal`` or internal IDs).
    """
    content = msg.get("content")
    if isinstance(content, str):
        content = content.strip()
    out: dict = {"role": msg.get("role", ""), "content": content}
    if "name" in msg:
        out["name"] = msg["name"]
    return out


def normalize_messages(messages: list[dict]) -> list[dict]:
    """Return a normalized copy of *messages*."""
    return [_normalize_message(m) for m in messages]


def make_namespace(body: dict, auth_key: str = "") -> str:
    """Compute the namespace hash for a request.

    The namespace is the same for all requests that share the same model,
    system prompt, tools signature, and auth key — regardless of the actual
    user messages.  This allows the tier-2 semantic search to compare
    embeddings only within compatible request families.

    Args:
        body: The deserialized chat-completions request body.
        auth_key: The raw value of the caller's ``Authorization`` header (e.g.
            ``"Bearer sk-..."``).  Hashed before inclusion so the raw secret
            is never stored.
    """
    model: str = body.get("model", "")

    messages: list[dict] = body.get("messages", [])
    system_prompt: str | list | None = next(
        (m.get("content") for m in messages if m.get("role") == "system"),
        "",
    )
    if isinstance(system_prompt, str):
        system_prompt = system_prompt.strip()

    tools = body.get("tools") or body.get("functions")
    tools_sig: str = _stable_json(tools) if tools else ""

    # Include a short fingerprint of the auth key so different callers get
    # separate namespaces (avoids leaking one user's cache to another).
    auth_hash: str = hashlib.sha256(auth_key.encode()).hexdigest()[:16]

    payload = _stable_json(
        {
            "model": model,
            "system_prompt": system_prompt,
            "tools_sig": tools_sig,
            "auth_hash": auth_hash,
        }
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def make_exact_key(namespace: str, body: dict) -> str:
    """Compute the tier-1 exact-match Redis key for a request.

    Combines the pre-computed *namespace* with normalized non-system messages
    and sampling parameters so that semantically identical requests map to
    the same key.

    Returns a string of the form ``cache:exact:<sha256-hex>``.
    """
    messages: list[dict] = body.get("messages", [])
    # System messages are already captured in the namespace; exclude them here
    # so the same user messages always produce the same exact key regardless of
    # whether a system prompt is present.
    user_messages = [m for m in messages if m.get("role") != "system"]
    normalized = normalize_messages(user_messages)

    sampling = {k: body[k] for k in _SAMPLING_PARAMS if k in body}

    payload = _stable_json(
        {
            "namespace": namespace,
            "messages": normalized,
            "sampling": sampling,
        }
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()
    return f"cache:exact:{digest}"
