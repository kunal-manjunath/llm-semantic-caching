"""Redis-backed stats counters for the LLM caching proxy.

Counter keys (all under the ``stats:`` prefix)
-----------------------------------------------
stats:requests:total                          every /v1/chat/completions request
stats:hits:exact                              tier-1 exact-match hits
stats:hits:semantic                           tier-2 semantic hits
stats:misses                                  upstream fetches (cache miss)
stats:bypasses                                policy-bypassed requests
stats:tokens:prompt:saved                     cumulative prompt tokens saved
stats:tokens:completion:saved                 cumulative completion tokens saved
stats:tokens:model:<model>:prompt:saved       per-model prompt tokens saved
stats:tokens:model:<model>:completion:saved   per-model completion tokens saved
stats:feedback:log                            Redis list of JSON feedback entries

Namespace tracking (for purge-by-namespace)
--------------------------------------------
ns:<namespace>:keys   Redis Set of every exact-cache key belonging to this namespace.
                      Populated on write-back; used by ``purge_namespace``.
"""

from __future__ import annotations

import json
import logging
import time
import uuid

from redis.asyncio import Redis

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Key constants
# ---------------------------------------------------------------------------

_TOTAL = "stats:requests:total"
_EXACT_HITS = "stats:hits:exact"
_SEMANTIC_HITS = "stats:hits:semantic"
_MISSES = "stats:misses"
_BYPASSES = "stats:bypasses"
_PROMPT_SAVED = "stats:tokens:prompt:saved"
_COMPLETION_SAVED = "stats:tokens:completion:saved"
_FEEDBACK_LIST = "stats:feedback:log"
_FEEDBACK_MAX = 500  # ring-buffer size for feedback entries


def _model_prompt_key(model: str) -> str:
    return f"stats:tokens:model:{model}:prompt:saved"


def _model_completion_key(model: str) -> str:
    return f"stats:tokens:model:{model}:completion:saved"


def _ns_key(namespace: str) -> str:
    return f"ns:{namespace}:keys"


# ---------------------------------------------------------------------------
# Low-level increment helpers
# ---------------------------------------------------------------------------


async def _incr(client: Redis, key: str, amount: int = 1) -> None:
    try:
        if amount:
            await client.incrby(key, amount)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Stats counter incr failed (%s): %s", key, exc)


async def _get_int(client: Redis, key: str) -> int:
    try:
        val = await client.get(key)
        return int(val) if val else 0
    except Exception:  # noqa: BLE001
        return 0


async def _incr_token_stats(client: Redis, completion: dict) -> None:
    """Increment token-saved counters from a cached completion's ``usage`` block."""
    usage = completion.get("usage") or {}
    prompt = int(usage.get("prompt_tokens", 0))
    completion_tok = int(usage.get("completion_tokens", 0))
    model: str = str(completion.get("model") or "unknown")

    await _incr(client, _PROMPT_SAVED, prompt)
    await _incr(client, _model_prompt_key(model), prompt)
    await _incr(client, _COMPLETION_SAVED, completion_tok)
    await _incr(client, _model_completion_key(model), completion_tok)


# ---------------------------------------------------------------------------
# Public record helpers — called from main.py as background tasks
# ---------------------------------------------------------------------------


async def record_request(client: Redis) -> None:
    """Increment the total request counter once per /v1/chat/completions call."""
    await _incr(client, _TOTAL)


async def record_exact_hit(client: Redis, completion: dict) -> None:
    await _incr(client, _EXACT_HITS)
    await _incr_token_stats(client, completion)


async def record_semantic_hit(client: Redis, completion: dict) -> None:
    await _incr(client, _SEMANTIC_HITS)
    await _incr_token_stats(client, completion)


async def record_miss(client: Redis) -> None:
    await _incr(client, _MISSES)


async def record_bypass(client: Redis) -> None:
    await _incr(client, _BYPASSES)


async def track_namespace_key(client: Redis, namespace: str, exact_key: str, ttl: int) -> None:
    """Record *exact_key* in the per-namespace tracking set.

    Called from the write-back helpers after a successful tier-1 store so that
    ``purge_namespace`` can discover and delete all blobs for a given namespace.
    The tracking set itself expires at ``ttl * 2`` seconds to stay self-cleaning.
    """
    ns_k = _ns_key(namespace)
    try:
        await client.sadd(ns_k, exact_key)
        await client.expire(ns_k, ttl * 2)
    except Exception as exc:  # noqa: BLE001
        logger.debug("track_namespace_key failed (%s): %s", namespace, exc)


# ---------------------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------------------


async def record_feedback(
    client: Redis,
    cache_key: str,
    rating: int,
    comment: str = "",
) -> str:
    """Append a feedback entry to the bounded feedback log and return its ID."""
    entry_id = uuid.uuid4().hex
    entry = json.dumps(
        {
            "id": entry_id,
            "cache_key": cache_key,
            "rating": rating,
            "comment": comment,
            "ts": int(time.time()),
        },
        separators=(",", ":"),
    )
    try:
        await client.lpush(_FEEDBACK_LIST, entry)
        # Keep only the most recent _FEEDBACK_MAX entries.
        await client.ltrim(_FEEDBACK_LIST, 0, _FEEDBACK_MAX - 1)
    except Exception as exc:  # noqa: BLE001
        logger.warning("record_feedback failed: %s", exc)
    return entry_id


async def get_feedback(client: Redis, limit: int = 50) -> list[dict]:
    """Return up to *limit* most-recent feedback entries (newest first)."""
    try:
        raw = await client.lrange(_FEEDBACK_LIST, 0, limit - 1)
        return [json.loads(r) for r in raw]
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_feedback failed: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Stats aggregation
# ---------------------------------------------------------------------------


async def get_stats(client: Redis, pricing: dict) -> dict:
    """Return an aggregated stats snapshot including token and dollar savings.

    Args:
        client:  Async Redis client.
        pricing: Per-model pricing dict from ``Config.pricing``, e.g.
                 ``{"gpt-4o": {"input": 2.50, "output": 10.00}}``.
    """
    total = await _get_int(client, _TOTAL)
    exact_hits = await _get_int(client, _EXACT_HITS)
    semantic_hits = await _get_int(client, _SEMANTIC_HITS)
    misses = await _get_int(client, _MISSES)
    bypasses = await _get_int(client, _BYPASSES)
    prompt_saved = await _get_int(client, _PROMPT_SAVED)
    completion_saved = await _get_int(client, _COMPLETION_SAVED)

    cacheable = total - bypasses
    total_hits = exact_hits + semantic_hits
    hit_rate = total_hits / cacheable if cacheable > 0 else 0.0

    # Compute per-model dollar savings by scanning per-model counters.
    # OpenAI returns versioned model names (e.g. "gpt-4o-mini-2024-07-18") while
    # config.yaml uses base names ("gpt-4o-mini").  _resolve_pricing tries an
    # exact match first, then falls back to the longest prefix match so both
    # forms resolve correctly without requiring manual pricing table updates.
    def _resolve_pricing(model_name: str) -> dict:
        if model_name in pricing:
            return pricing[model_name]
        # Longest base-name prefix wins (e.g. "gpt-4o-mini" beats "gpt-4o").
        best_key = max(
            (k for k in pricing if model_name.startswith(k)),
            key=len,
            default=None,
        )
        return pricing[best_key] if best_key else {}

    dollars_by_model: dict[str, float] = {}
    tokens_by_model: dict[str, dict] = {}
    dollars_total = 0.0
    try:
        prefix = "stats:tokens:model:"
        suffix = ":prompt:saved"
        async for raw_key in client.scan_iter(f"{prefix}*{suffix}", count=200):
            k = raw_key.decode() if isinstance(raw_key, bytes) else raw_key
            model_name = k[len(prefix) : -len(suffix)]

            p_saved = await _get_int(client, k)
            c_saved = await _get_int(client, _model_completion_key(model_name))

            tokens_by_model[model_name] = {"prompt": p_saved, "completion": c_saved}

            model_pricing = _resolve_pricing(model_name)
            input_price: float = float(model_pricing.get("input", 0))
            output_price: float = float(model_pricing.get("output", 0))

            saved = (p_saved * input_price + c_saved * output_price) / 1_000_000
            dollars_by_model[model_name] = round(saved, 6)
            dollars_total += saved
    except Exception as exc:  # noqa: BLE001
        logger.warning("dollars_saved computation error: %s", exc)

    return {
        "total_requests": total,
        "exact_hits": exact_hits,
        "semantic_hits": semantic_hits,
        "total_hits": total_hits,
        "misses": misses,
        "bypasses": bypasses,
        "hit_rate": round(hit_rate, 4),
        "tokens_saved": {
            "prompt": prompt_saved,
            "completion": completion_saved,
            "total": prompt_saved + completion_saved,
            "by_model": tokens_by_model,
        },
        "dollars_saved": {
            "total": round(dollars_total, 6),
            "by_model": dollars_by_model,
        },
    }


# ---------------------------------------------------------------------------
# Purge helpers
# ---------------------------------------------------------------------------


async def purge_all(client: Redis) -> int:
    """Delete all cache blobs, semantic vectors, and namespace-tracking sets.

    Returns the total number of keys deleted.
    """
    deleted = 0
    try:
        for pattern in ("cache:exact:*", "sem:*", "ns:*:keys"):
            batch: list = []
            async for k in client.scan_iter(pattern, count=500):
                batch.append(k)
                if len(batch) >= 500:
                    deleted += await client.delete(*batch)
                    batch = []
            if batch:
                deleted += await client.delete(*batch)
    except Exception as exc:  # noqa: BLE001
        logger.warning("purge_all error: %s", exc)
    return deleted


async def purge_namespace(client: Redis, namespace: str) -> int:
    """Delete all exact-cache blobs and semantic vectors for *namespace*.

    Returns the count of deleted keys.
    """
    deleted = 0
    ns_k = _ns_key(namespace)
    try:
        exact_keys = await client.smembers(ns_k)
        if exact_keys:
            deleted += await client.delete(*exact_keys)

        # Semantic entries are stored under sem:<namespace>:<digest>
        sem_batch: list = []
        async for k in client.scan_iter(f"sem:{namespace}:*", count=500):
            sem_batch.append(k)
        if sem_batch:
            deleted += await client.delete(*sem_batch)

        await client.delete(ns_k)
    except Exception as exc:  # noqa: BLE001
        logger.warning("purge_namespace(%s) error: %s", namespace, exc)
    return deleted
