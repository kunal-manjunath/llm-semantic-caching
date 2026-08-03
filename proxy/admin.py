"""Admin API router: /admin/stats, /admin/purge, /admin/feedback, /admin/threshold.

Mount this router on the FastAPI ``app`` instance inside ``main.py``::

    from proxy.admin import router as admin_router
    app.include_router(admin_router)
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from proxy import stats as stats_mod
from proxy import threshold_tuner as tuner
from proxy.config import Config

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])


def _redis(request: Request):
    client = getattr(request.app.state, "redis", None)
    return client


def _config(request: Request) -> Config:
    return request.app.state.config


# ---------------------------------------------------------------------------
# GET /admin/stats
# ---------------------------------------------------------------------------


@router.get("/stats", summary="Cache hit rate, token savings, and dollar savings")
async def get_stats(request: Request):
    """Return aggregated cache statistics.

    Response fields
    ---------------
    ``total_requests``   All requests to ``/v1/chat/completions`` since last reset.
    ``exact_hits``       Tier-1 exact-match cache hits.
    ``semantic_hits``    Tier-2 semantic cache hits.
    ``total_hits``       ``exact_hits + semantic_hits``.
    ``misses``           Requests forwarded to the upstream.
    ``bypasses``         Requests that skipped the cache due to policy rules.
    ``hit_rate``         ``total_hits / (total_requests - bypasses)``, ``0.0`` if none.
    ``tokens_saved``     Cumulative prompt + completion tokens saved by cache hits.
    ``dollars_saved``    Estimated cost savings based on ``config.yaml`` pricing table.
    """
    client = _redis(request)
    if client is None:
        return JSONResponse({"error": "Redis unavailable"}, status_code=503)
    cfg = _config(request)
    result = await stats_mod.get_stats(client, cfg.pricing)
    return result


# ---------------------------------------------------------------------------
# DELETE /admin/purge
# ---------------------------------------------------------------------------


@router.delete("/purge", summary="Evict cached responses")
async def purge(
    request: Request,
    namespace: Annotated[
        str | None,
        Query(description="Namespace hash to purge; omit to purge everything"),
    ] = None,
):
    """Delete cache entries from Redis.

    * **No query param** — removes all ``cache:exact:*`` blobs, all ``sem:*``
      semantic vectors, and all ``ns:*:keys`` tracking sets.
    * **``?namespace=<sha256>``** — removes only blobs, vectors, and the
      tracking set that belong to the given namespace.  The namespace hash is
      available in the ``x-cache-key`` response header and can be computed
      with ``proxy.cache.keys.make_namespace``.
    """
    client = _redis(request)
    if client is None:
        return JSONResponse({"error": "Redis unavailable"}, status_code=503)

    if namespace:
        deleted = await stats_mod.purge_namespace(client, namespace)
        return {"purged": deleted, "namespace": namespace}

    deleted = await stats_mod.purge_all(client)
    return {"purged": deleted, "namespace": None}


# ---------------------------------------------------------------------------
# POST /admin/feedback
# ---------------------------------------------------------------------------


class FeedbackRequest(BaseModel):
    cache_key: str = Field(
        ...,
        description="Value of the ``x-cache-key`` response header from the hit",
    )
    rating: int = Field(
        ...,
        ge=-1,
        le=1,
        description="Quality signal: 1 = correct hit, -1 = bad hit, 0 = neutral",
    )
    comment: str = Field("", description="Optional free-text explanation")


@router.post("/feedback", summary="Record quality feedback for a cached response")
async def post_feedback(request: Request, body: FeedbackRequest):
    """Store a quality-feedback entry for a cache hit.

    Feedback is persisted in a Redis ring buffer (newest-first, capped at 500
    entries).  Use ``GET /admin/feedback`` to retrieve recent entries.
    """
    client = _redis(request)
    if client is None:
        return JSONResponse({"error": "Redis unavailable"}, status_code=503)

    entry_id = await stats_mod.record_feedback(
        client,
        cache_key=body.cache_key,
        rating=body.rating,
        comment=body.comment,
    )
    return {"id": entry_id, "status": "recorded"}


@router.get("/feedback", summary="List recent quality-feedback entries")
async def list_feedback(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=200, description="Max entries to return")] = 50,
):
    """Return up to *limit* most-recent feedback entries, newest first."""
    client = _redis(request)
    if client is None:
        return JSONResponse({"error": "Redis unavailable"}, status_code=503)

    entries = await stats_mod.get_feedback(client, limit=limit)
    return {"entries": entries, "count": len(entries)}


# ---------------------------------------------------------------------------
# GET /admin/threshold
# ---------------------------------------------------------------------------


@router.get("/threshold", summary="Current similarity threshold configuration")
async def get_threshold(request: Request):
    """Return the active similarity threshold and related cache configuration.

    Response fields
    ---------------
    ``similarity_threshold``  Cosine similarity required for a semantic cache hit.
    ``max_temperature``       Requests above this temperature bypass the cache.
    ``ttl_seconds``           Response blob time-to-live in Redis.
    """
    cfg = _config(request)
    return {
        "similarity_threshold": cfg.cache.similarity_threshold,
        "max_temperature": cfg.cache.max_temperature,
        "ttl_seconds": cfg.cache.ttl_seconds,
    }


# ---------------------------------------------------------------------------
# POST /admin/threshold/tune
# ---------------------------------------------------------------------------


class ThresholdTuneRequest(BaseModel):
    thresholds: list[float] | None = Field(
        None,
        description=(
            "Explicit list of threshold values to evaluate (e.g. [0.85, 0.90, 0.95]). "
            "When provided, the sweep parameters below are ignored."
        ),
    )
    threshold_min: float = Field(
        0.70,
        ge=0.0,
        le=1.0,
        description="Sweep start value (inclusive). Used when ``thresholds`` is not provided.",
    )
    threshold_max: float = Field(
        0.99,
        ge=0.0,
        le=1.0,
        description="Sweep end value (inclusive). Used when ``thresholds`` is not provided.",
    )
    threshold_step: float = Field(
        0.05,
        gt=0.0,
        le=0.5,
        description="Sweep step size. Used when ``thresholds`` is not provided.",
    )
    include_pair_details: bool = Field(
        False,
        description=(
            "Include per-pair similarity scores and classifications in each result row. "
            "Useful for debugging but significantly increases response size."
        ),
    )
    include_live_vectors: bool = Field(
        True,
        description=(
            "Scan live ``sem:*`` Redis keys and compute pairwise cosine similarities. "
            "Provides a cross-hit-rate table showing how aggressive each threshold is "
            "against your real cached queries. Set to ``false`` to skip (faster)."
        ),
    )
    max_live_vectors: int = Field(
        50,
        ge=2,
        le=200,
        description="Maximum number of live semantic vectors to sample for pairwise analysis.",
    )


@router.post(
    "/threshold/tune",
    summary="Evaluate similarity thresholds against labeled historical data",
)
async def tune_threshold(request: Request, body: ThresholdTuneRequest):
    """Run a threshold sweep against the bundled eval pairs and (optionally) live Redis vectors.

    Two data sources are used:

    **Eval pairs** (``tests/eval/eval_pairs.json``)
        15 ``should_match`` paraphrases + 18 ``must_not_match`` contrasting pairs with
        ground-truth labels.  Bag-of-words cosine similarity is computed for each pair,
        yielding precision / recall / F1 at every candidate threshold.

    **Live Redis vectors** (optional, requires Redis)
        All ``sem:*`` embeddings currently in the HNSW index are sampled (up to
        ``max_live_vectors``).  Pairwise cosine similarities between the L2-normalised
        float32 vectors are computed to show how aggressively each threshold would fire
        against your real cached queries.

    Threshold selection
    -------------------
    * **zero_false_positives** — lowest threshold where ``fp == 0`` on the eval pairs,
      maximising recall while guaranteeing no incorrect cache hits.
    * **best_f1** — threshold with the highest F1 score (may have false positives).
    * **recommendation** — synthesises the above into a single suggested value.

    Example request (explicit list)
    --------------------------------
    .. code-block:: json

        {"thresholds": [0.80, 0.85, 0.90, 0.92, 0.95]}

    Example request (sweep)
    -----------------------
    .. code-block:: json

        {"threshold_min": 0.75, "threshold_max": 0.99, "threshold_step": 0.05}
    """
    client = _redis(request)
    cfg = _config(request)

    # Build the list of thresholds to evaluate.
    if body.thresholds is not None:
        thresholds = [round(t, 4) for t in body.thresholds if 0.0 <= t <= 1.0]
    else:
        thresholds = []
        t = body.threshold_min
        while t <= body.threshold_max + 1e-9:
            thresholds.append(round(t, 4))
            t = round(t + body.threshold_step, 4)

    if not thresholds:
        return JSONResponse(
            {"error": "No valid thresholds in range. Check threshold_min, threshold_max, and threshold_step."},
            status_code=422,
        )

    # Load labeled eval pairs bundled with the project.
    pairs_data = tuner.load_eval_pairs()
    n_should = len(pairs_data.get("should_match", []))
    n_must_not = len(pairs_data.get("must_not_match", []))

    # Sweep all thresholds.
    results = tuner.sweep_thresholds(thresholds, pairs_data, body.include_pair_details)
    optimal = tuner.compute_optimal(results)
    recommendation = tuner.generate_recommendation(results)

    # Optional live Redis vector analysis.
    live_data: dict | None = None
    if body.include_live_vectors:
        if client is not None:
            try:
                live_data = await tuner.live_vector_summary(client, body.max_live_vectors)
            except Exception as exc:  # noqa: BLE001
                logger.warning("live_vector_summary error: %s", exc)
                live_data = {"error": str(exc)}
        else:
            live_data = {"error": "Redis unavailable — live vector analysis skipped."}

    # Serialize ThresholdResult objects into plain dicts.
    serialized_results: list[dict] = []
    for r in results:
        row: dict = {
            "threshold": r.threshold,
            "tp": r.tp,
            "fp": r.fp,
            "tn": r.tn,
            "fn": r.fn,
            "precision": r.precision,
            "recall": r.recall,
            "f1": r.f1,
            "false_positive_rate": r.false_positive_rate,
            "accuracy": r.accuracy,
            "viable": r.viable,
        }
        if body.include_pair_details:
            row["pair_details"] = [
                {
                    "id": ps.id,
                    "text_a": ps.text_a,
                    "text_b": ps.text_b,
                    "note": ps.note,
                    "similarity": ps.similarity,
                    "expected": ps.expected,
                    "prediction": ps.prediction,
                    "correct": ps.correct,
                }
                for ps in r.pair_scores
            ]
        serialized_results.append(row)

    return {
        "current_threshold": cfg.cache.similarity_threshold,
        "data_sources": {
            "eval_pairs": {
                "should_match": n_should,
                "must_not_match": n_must_not,
                "total": n_should + n_must_not,
                "similarity_method": "bag_of_words_cosine",
                "note": (
                    "BOW cosine provides threshold ordering without requiring the "
                    "upstream embedding API. Pair scores will differ from the real "
                    "HNSW distances but the threshold ranking is preserved."
                ),
            },
            "live_vectors": live_data,
        },
        "thresholds_evaluated": len(results),
        "results": serialized_results,
        "optimal": optimal,
        "recommendation": recommendation,
    }
