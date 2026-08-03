"""Similarity threshold evaluation against labeled pairs and live Redis vectors.

Public API
----------
* ``load_eval_pairs``         — load labeled pairs from eval_pairs.json.
* ``bow_similarity``          — bag-of-words cosine similarity (no external deps).
* ``evaluate_threshold``      — TP/FP/TN/FN + derived metrics at one threshold.
* ``sweep_thresholds``        — evaluate a list of thresholds and return results.
* ``compute_optimal``         — find best threshold(s) from a sweep.
* ``generate_recommendation`` — plain-English recommendation from sweep results.
* ``live_vector_summary``     — scan live Redis semantic vectors, pairwise cosine stats.
"""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

from redis.asyncio import Redis

# ---------------------------------------------------------------------------
# Eval pairs loading
# ---------------------------------------------------------------------------

# Primary location: bundled inside the proxy package so it is always present
# in the Docker image (the Dockerfile copies proxy/ but not tests/).
# Fallback: tests/eval/ for local development without a full install.
_PAIRS_CANDIDATES = [
    Path(__file__).resolve().parent / "eval_pairs.json",
    Path(__file__).resolve().parent.parent / "tests" / "eval" / "eval_pairs.json",
]


def _default_pairs_file() -> Path:
    for p in _PAIRS_CANDIDATES:
        if p.exists():
            return p
    return _PAIRS_CANDIDATES[0]  # load_eval_pairs handles the missing-file case


def load_eval_pairs(path: Path | None = None) -> dict:
    """Load labeled pairs from *path*, defaulting to the bundled ``eval_pairs.json``.

    Search order when *path* is not provided:

    1. ``proxy/eval_pairs.json`` — bundled with the package, always present in Docker.
    2. ``tests/eval/eval_pairs.json`` — authoritative source for local dev / CI.

    Returns ``{"should_match": [...], "must_not_match": [...]}`` or an empty
    structure if neither file exists.
    """
    p = path or _default_pairs_file()
    if not p.exists():
        return {"should_match": [], "must_not_match": []}
    with p.open() as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Bag-of-words cosine similarity (no external dependencies)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _bow_vector(tokens: list[str], vocab: list[str]) -> list[float]:
    counts: dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    return [float(counts.get(w, 0)) for w in vocab]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def bow_similarity(text_a: str, text_b: str) -> float:
    """Return bag-of-words cosine similarity in ``[0.0, 1.0]``."""
    ta, tb = _tokenize(text_a), _tokenize(text_b)
    vocab = sorted(set(ta) | set(tb))
    if not vocab:
        return 0.0
    return _cosine(_bow_vector(ta, vocab), _bow_vector(tb, vocab))


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class PairScore:
    """Similarity score and classification for a single labeled pair."""

    id: str
    text_a: str
    text_b: str
    note: str
    similarity: float
    expected: str   # "match" | "no_match"
    prediction: str  # "match" | "no_match"
    correct: bool


@dataclass
class ThresholdResult:
    """Classification metrics for one threshold value against the eval pair set."""

    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    accuracy: float
    viable: bool  # True when fp == 0 (no incorrect cache hits)
    pair_scores: list[PairScore] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Threshold evaluation helpers
# ---------------------------------------------------------------------------


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def evaluate_threshold(
    threshold: float,
    pairs_data: dict,
    include_pair_details: bool = False,
) -> ThresholdResult:
    """Compute TP/FP/TN/FN and derived metrics for *threshold* against labeled pairs.

    ``should_match`` pairs contribute TP (score ≥ threshold) or FN (score < threshold).
    ``must_not_match`` pairs contribute FP (score ≥ threshold) or TN (score < threshold).

    Args:
        threshold:           Cosine similarity cut-off to evaluate.
        pairs_data:          Dict with ``"should_match"`` and ``"must_not_match"`` lists.
        include_pair_details: When *True*, attach per-pair :class:`PairScore` objects.
    """
    should_match = pairs_data.get("should_match", [])
    must_not_match = pairs_data.get("must_not_match", [])

    pair_scores: list[PairScore] = []
    tp = fp = tn = fn = 0

    for pair in should_match:
        sim = bow_similarity(pair["a"], pair["b"])
        matched = sim >= threshold
        tp += int(matched)
        fn += int(not matched)
        if include_pair_details:
            pair_scores.append(
                PairScore(
                    id=pair["id"],
                    text_a=pair["a"],
                    text_b=pair["b"],
                    note=pair.get("note", ""),
                    similarity=round(sim, 4),
                    expected="match",
                    prediction="match" if matched else "no_match",
                    correct=matched,
                )
            )

    for pair in must_not_match:
        sim = bow_similarity(pair["a"], pair["b"])
        matched = sim >= threshold
        fp += int(matched)
        tn += int(not matched)
        if include_pair_details:
            pair_scores.append(
                PairScore(
                    id=pair["id"],
                    text_a=pair["a"],
                    text_b=pair["b"],
                    note=pair.get("note", ""),
                    similarity=round(sim, 4),
                    expected="no_match",
                    prediction="match" if matched else "no_match",
                    correct=not matched,
                )
            )

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    fpr = _safe_div(fp, fp + tn)
    accuracy = _safe_div(tp + tn, tp + fp + tn + fn)

    return ThresholdResult(
        threshold=round(threshold, 4),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        false_positive_rate=round(fpr, 4),
        accuracy=round(accuracy, 4),
        viable=fp == 0,
        pair_scores=pair_scores,
    )


def sweep_thresholds(
    thresholds: list[float],
    pairs_data: dict,
    include_pair_details: bool = False,
) -> list[ThresholdResult]:
    """Evaluate every threshold in *thresholds* (sorted, deduplicated).

    Returns a list of :class:`ThresholdResult` in ascending threshold order.
    """
    seen: set[float] = set()
    results: list[ThresholdResult] = []
    for t in sorted(round(t, 4) for t in thresholds):
        if t in seen:
            continue
        seen.add(t)
        results.append(evaluate_threshold(t, pairs_data, include_pair_details))
    return results


# ---------------------------------------------------------------------------
# Optimal threshold selection
# ---------------------------------------------------------------------------


def compute_optimal(results: list[ThresholdResult]) -> dict:
    """Identify the best threshold(s) from a sweep.

    Returns a dict with two keys:

    * ``"zero_false_positives"`` — lowest viable threshold (``fp == 0``), which
      maximises recall while guaranteeing no incorrect cache hits.  ``None`` when
      every threshold has at least one false positive.
    * ``"best_f1"`` — threshold with the highest F1 score (may have false positives).
    """
    if not results:
        return {"zero_false_positives": None, "best_f1": None}

    viable = [r for r in results if r.viable]
    best_f1_result = max(results, key=lambda r: r.f1)

    zero_fp_best = min(viable, key=lambda r: r.threshold) if viable else None

    return {
        "zero_false_positives": (
            {
                "threshold": zero_fp_best.threshold,
                "recall": zero_fp_best.recall,
                "f1": zero_fp_best.f1,
            }
            if zero_fp_best
            else None
        ),
        "best_f1": {
            "threshold": best_f1_result.threshold,
            "f1": best_f1_result.f1,
            "fp": best_f1_result.fp,
        },
    }


def generate_recommendation(results: list[ThresholdResult]) -> dict:
    """Return a recommended threshold with a plain-English rationale.

    Priority: lowest viable threshold (``fp == 0``) → best F1 as fallback.
    """
    if not results:
        return {"threshold": None, "rationale": "No results to evaluate."}

    viable = sorted([r for r in results if r.viable], key=lambda r: r.threshold)
    if viable:
        rec = viable[0]
        return {
            "threshold": rec.threshold,
            "rationale": (
                f"Threshold {rec.threshold} is the lowest value with zero false positives "
                f"(recall={rec.recall:.1%}, precision={rec.precision:.1%}, F1={rec.f1:.4f}). "
                "It maximises cache hit rate while guaranteeing no incorrect cache hits."
            ),
        }

    best = max(results, key=lambda r: r.f1)
    return {
        "threshold": best.threshold,
        "rationale": (
            f"Best available F1 ({best.f1:.4f}) at threshold {best.threshold}, "
            f"but {best.fp} false positive(s) remain at this level. "
            "Consider raising the threshold to eliminate false positives entirely."
        ),
    }


# ---------------------------------------------------------------------------
# Live Redis vector analysis
# ---------------------------------------------------------------------------


async def live_vector_summary(client: Redis, max_vectors: int = 50) -> dict:
    """Scan live semantic vectors from Redis and compute pairwise cosine similarities.

    Fetches up to *max_vectors* ``sem:*`` hash entries, decodes each ``vec`` field
    (little-endian float32), and computes all pairwise dot-products (which equal
    cosine similarity because the vectors are L2-normalised at upsert time).

    Returns a summary dict with:

    * ``total_vectors``                — total ``sem:*`` keys found in Redis.
    * ``sampled_vectors``              — how many were fetched for pairwise analysis.
    * ``namespaces``                   — distinct namespace prefixes seen.
    * ``pairwise_similarities``        — descriptive statistics over all pairs.
    * ``cross_hit_rates_by_threshold`` — per-threshold fraction of pairs that would
      produce a cache hit (similarity ≥ threshold).
    """
    vectors: list[bytes] = []
    key_count = 0
    namespaces: set[str] = set()

    async for raw_key in client.scan_iter("sem:*", count=500):
        key_count += 1
        k = raw_key.decode() if isinstance(raw_key, bytes) else raw_key
        parts = k.split(":", 2)
        if len(parts) >= 2:
            namespaces.add(parts[1])

        if len(vectors) < max_vectors:
            raw_vec = await client.hget(k, "vec")
            if raw_vec:
                vectors.append(raw_vec)

    base = {
        "total_vectors": key_count,
        "sampled_vectors": len(vectors),
        "namespaces": len(namespaces),
    }

    if len(vectors) < 2:
        return {
            **base,
            "pairwise_similarities": None,
            "cross_hit_rates_by_threshold": None,
            "note": "Fewer than 2 live vectors available — populate the cache first.",
        }

    float_vecs: list[list[float]] = []
    for raw_vec in vectors:
        n = len(raw_vec) // 4
        float_vecs.append(list(struct.unpack(f"<{n}f", raw_vec)))

    scores: list[float] = []
    for i in range(len(float_vecs)):
        for j in range(i + 1, len(float_vecs)):
            sim = sum(a * b for a, b in zip(float_vecs[i], float_vecs[j]))
            scores.append(max(0.0, min(1.0, sim)))

    scores.sort()
    n = len(scores)
    mean_score = sum(scores) / n
    median_score = scores[n // 2]

    thresholds_to_check = [round(t / 100, 2) for t in range(50, 100, 5)]
    cross_hit_rates: dict[str, dict] = {}
    for t in thresholds_to_check:
        hits = sum(1 for s in scores if s >= t)
        cross_hit_rates[str(t)] = {
            "pairs_above_threshold": hits,
            "cross_hit_rate": round(_safe_div(hits, n), 4),
        }

    return {
        **base,
        "pairwise_similarities": {
            "pair_count": n,
            "mean": round(mean_score, 4),
            "median": round(median_score, 4),
            "min": round(scores[0], 4),
            "max": round(scores[-1], 4),
            "p25": round(scores[n // 4], 4),
            "p75": round(scores[3 * n // 4], 4),
        },
        "cross_hit_rates_by_threshold": cross_hit_rates,
    }
