"""Prometheus metrics for the LLM semantic caching proxy.

All metric objects are module-level singletons that prometheus_client manages
in its default CollectorRegistry.  No FastAPI or Redis imports live here, which
keeps this module usable in tests without spinning up the full app.

Metric naming convention
------------------------
llm_cache_requests_total{model, result}
    result values: hit_exact | hit_semantic | miss | bypass

llm_cache_request_duration_seconds{result}
    Same result label values as above.

llm_cache_tokens_saved_total{model, token_type}
    token_type values: prompt | completion

llm_cache_dollars_saved_total{model}
    Estimated USD saved by serving from cache instead of upstream.

llm_cache_dollars_spent_total{model, reason}
    Estimated USD spent on upstream chat completions (miss | bypass).

llm_cache_similarity_score_histogram{result}
    result values: hit | near_miss
    Recorded at the semantic-cache decision point.

llm_cache_entries{tier}
    tier values: exact | semantic
    Gauge refreshed every ~30 s by a background task.

llm_cache_redis_expired_keys_total
    Running total of expired keys as reported by Redis INFO stats.
    Monotonically increasing gauge; use increase() / rate() in queries.

llm_cache_similarity_threshold
    Active cosine-similarity cut-off for semantic cache hits.
    Set once at process start from config.
"""

from __future__ import annotations

import logging

from prometheus_client import Counter, Gauge, Histogram

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Counters
# ---------------------------------------------------------------------------

cache_requests_total = Counter(
    "llm_cache_requests_total",
    "Total requests to /v1/chat/completions, labelled by model and cache result.",
    ["model", "result"],
)

tokens_saved_total = Counter(
    "llm_cache_tokens_saved_total",
    "Cumulative tokens avoided by serving from cache instead of upstream.",
    ["model", "token_type"],
)

dollars_saved_total = Counter(
    "llm_cache_dollars_saved_total",
    "Estimated USD saved by serving from cache (based on config.yaml pricing table).",
    ["model"],
)

dollars_spent_total = Counter(
    "llm_cache_dollars_spent_total",
    (
        "Estimated USD spent on upstream chat completions "
        "(based on response usage × config.yaml pricing table)."
    ),
    ["model", "reason"],
)

# ---------------------------------------------------------------------------
# Histograms
# ---------------------------------------------------------------------------

request_duration_seconds = Histogram(
    "llm_cache_request_duration_seconds",
    "End-to-end request latency in seconds, labelled by cache result.",
    ["result"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0],
)

similarity_score_histogram = Histogram(
    "llm_cache_similarity_score_histogram",
    (
        "Cosine similarity score distribution at the semantic-cache decision point. "
        "'hit' = score met threshold and blob was alive; "
        "'near_miss' = best candidate was below threshold."
    ),
    ["result"],
    buckets=[0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.0],
)

# ---------------------------------------------------------------------------
# Gauges
# ---------------------------------------------------------------------------

cache_entries = Gauge(
    "llm_cache_entries",
    "Current number of live entries in the cache, split by tier.",
    ["tier"],
)

redis_expired_keys = Gauge(
    "llm_cache_redis_expired_keys_total",
    (
        "Running total of keys that have expired in Redis (from INFO stats → expired_keys). "
        "Use increase() or rate() in Prometheus queries to derive eviction rate."
    ),
)

similarity_threshold = Gauge(
    "llm_cache_similarity_threshold",
    "Active cosine-similarity cut-off for semantic cache hits (from config).",
)

# ---------------------------------------------------------------------------
# Synchronous record helpers — safe to call from any async context
# ---------------------------------------------------------------------------


def record_request(model: str, result: str, duration_s: float) -> None:
    """Increment the requests counter and observe the latency histogram.

    Args:
        model:      Model name from the request body (e.g. ``"gpt-4o-mini"``).
        result:     One of ``hit_exact``, ``hit_semantic``, ``miss``, ``bypass``.
        duration_s: Elapsed seconds from the start of the request handler.
    """
    try:
        cache_requests_total.labels(model=model, result=result).inc()
        request_duration_seconds.labels(result=result).observe(duration_s)
    except Exception as exc:  # noqa: BLE001
        logger.debug("record_request failed: %s", exc)


def record_tokens_saved(model: str, prompt_tokens: int, completion_tokens: int) -> None:
    """Increment token-saved counters from a cache hit's usage block."""
    try:
        tokens_saved_total.labels(model=model, token_type="prompt").inc(prompt_tokens)
        tokens_saved_total.labels(model=model, token_type="completion").inc(completion_tokens)
    except Exception as exc:  # noqa: BLE001
        logger.debug("record_tokens_saved failed: %s", exc)


def record_dollars_saved(model: str, amount: float) -> None:
    """Increment the dollars-saved counter by *amount* USD for *model*."""
    try:
        if amount > 0:
            dollars_saved_total.labels(model=model).inc(amount)
    except Exception as exc:  # noqa: BLE001
        logger.debug("record_dollars_saved failed: %s", exc)


def record_dollars_spent(model: str, amount: float, reason: str) -> None:
    """Increment the dollars-spent counter by *amount* USD for *model*.

    Args:
        model:  Model name from the upstream response (or request fallback).
        amount: Estimated USD cost from the pricing table.
        reason: ``"miss"`` or ``"bypass"`` — why the request hit upstream.
    """
    try:
        if amount > 0:
            dollars_spent_total.labels(model=model, reason=reason).inc(amount)
    except Exception as exc:  # noqa: BLE001
        logger.debug("record_dollars_spent failed: %s", exc)


def record_similarity(score: float, result: str) -> None:
    """Observe a cosine similarity score in the similarity histogram.

    Args:
        score:  Cosine similarity value in [0, 1].
        result: ``"hit"`` when the score caused a cache hit,
                ``"near_miss"`` when the best candidate was below threshold.
    """
    try:
        similarity_score_histogram.labels(result=result).observe(score)
    except Exception as exc:  # noqa: BLE001
        logger.debug("record_similarity failed: %s", exc)


def set_similarity_threshold(value: float) -> None:
    """Publish the active similarity threshold as a Prometheus gauge."""
    try:
        similarity_threshold.set(value)
    except Exception as exc:  # noqa: BLE001
        logger.debug("set_similarity_threshold failed: %s", exc)


# ---------------------------------------------------------------------------
# Async gauge refresh — called by the background task in main.py
# ---------------------------------------------------------------------------


async def update_cache_size_gauges(redis_client) -> None:  # type: ignore[type-arg]
    """Refresh the ``llm_cache_entries`` and ``llm_cache_redis_expired_keys_total`` gauges.

    Counts live ``cache:exact:*`` and ``sem:*`` keys using SCAN (cursor-based,
    non-blocking) and reads ``expired_keys`` from ``INFO stats``.  Failures are
    logged at DEBUG level so a transient Redis hiccup never raises.
    """
    try:
        exact_count = 0
        async for _ in redis_client.scan_iter("cache:exact:*", count=500):
            exact_count += 1
        cache_entries.labels(tier="exact").set(exact_count)
    except Exception as exc:  # noqa: BLE001
        logger.debug("update_cache_size_gauges exact scan failed: %s", exc)

    try:
        sem_count = 0
        async for _ in redis_client.scan_iter("sem:*", count=500):
            sem_count += 1
        cache_entries.labels(tier="semantic").set(sem_count)
    except Exception as exc:  # noqa: BLE001
        logger.debug("update_cache_size_gauges semantic scan failed: %s", exc)

    try:
        info = await redis_client.info("stats")
        expired = int(info.get("expired_keys", 0))
        redis_expired_keys.set(expired)
    except Exception as exc:  # noqa: BLE001
        logger.debug("update_cache_size_gauges info failed: %s", exc)
