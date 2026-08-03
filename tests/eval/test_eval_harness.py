"""Eval harness: correctness testing of the semantic cache similarity threshold.

Validates two properties using labeled prompt pairs from ``eval_pairs.json``:

1. **Zero false positives** on ``must_not_match`` pairs (hard constraint):
   completely unrelated prompts must never score >= threshold.

2. **Acceptable true-positive rate** on ``should_match`` pairs (soft constraint):
   paraphrases should mostly score above their own similarity floor.

Embedding strategy
------------------
The harness uses a lightweight bag-of-words (BOW) TF-IDF-like cosine similarity
that needs no external API or model download — CI-safe and deterministic.

For integration testing against a real embedding model, set:
    EVAL_EMBED_UPSTREAM=https://api.openai.com
    EVAL_EMBED_MODEL=text-embedding-3-small
    EVAL_AUTH_HEADER=Bearer sk-...

When those variables are set the harness calls ``proxy.cache.semantic.async_embed``
and the results reflect the real model's similarity scores.

Threshold
---------
The default ``SIMILARITY_THRESHOLD`` mirrors ``config.yaml`` (0.90).  Override
via the ``EVAL_SIMILARITY_THRESHOLD`` environment variable.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import struct
from pathlib import Path
from typing import NamedTuple

import pytest

# ---------------------------------------------------------------------------
# Load labeled pairs
# ---------------------------------------------------------------------------

_PAIRS_FILE = Path(__file__).parent / "eval_pairs.json"


def _load_pairs() -> dict:
    with _PAIRS_FILE.open() as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# BOW cosine similarity (no external deps)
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
    """Return bag-of-words cosine similarity between two strings."""
    ta, tb = _tokenize(text_a), _tokenize(text_b)
    vocab = sorted(set(ta) | set(tb))
    if not vocab:
        return 0.0
    va = _bow_vector(ta, vocab)
    vb = _bow_vector(tb, vocab)
    return _cosine(va, vb)


# ---------------------------------------------------------------------------
# Real embedding (optional, requires env vars)
# ---------------------------------------------------------------------------

_EVAL_UPSTREAM = os.getenv("EVAL_EMBED_UPSTREAM", "")
_EVAL_MODEL = os.getenv("EVAL_EMBED_MODEL", "text-embedding-3-small")
_EVAL_AUTH = os.getenv("EVAL_AUTH_HEADER", "")

_USE_REAL_EMBED = bool(_EVAL_UPSTREAM and _EVAL_AUTH)


def _bytes_to_floats(b: bytes) -> list[float]:
    n = len(b) // 4
    return list(struct.unpack(f"<{n}f", b))


async def _real_similarity(text_a: str, text_b: str) -> float:
    """Embed both texts via the upstream API and return cosine similarity."""
    from proxy.cache.semantic import async_embed  # noqa: PLC0415

    vec_a = await async_embed(text_a, _EVAL_UPSTREAM, _EVAL_MODEL, _EVAL_AUTH)
    vec_b = await async_embed(text_b, _EVAL_UPSTREAM, _EVAL_MODEL, _EVAL_AUTH)
    fa = _bytes_to_floats(vec_a)
    fb = _bytes_to_floats(vec_b)
    # Both vecs are L2-normalised by async_embed → dot product = cosine similarity
    return sum(x * y for x, y in zip(fa, fb))


def _compute_similarity(text_a: str, text_b: str) -> float:
    """Return similarity score using the configured strategy."""
    if _USE_REAL_EMBED:
        return asyncio.get_event_loop().run_until_complete(_real_similarity(text_a, text_b))
    return bow_similarity(text_a, text_b)


# ---------------------------------------------------------------------------
# Threshold configuration
# ---------------------------------------------------------------------------

_DEFAULT_THRESHOLD = 0.90  # mirrors config.yaml default


def _threshold() -> float:
    raw = os.getenv("EVAL_SIMILARITY_THRESHOLD", "")
    try:
        return float(raw)
    except (ValueError, TypeError):
        return _DEFAULT_THRESHOLD


# ---------------------------------------------------------------------------
# NamedTuple for result tracking
# ---------------------------------------------------------------------------


class PairResult(NamedTuple):
    pair_id: str
    text_a: str
    text_b: str
    similarity: float
    threshold: float
    matched: bool


# ---------------------------------------------------------------------------
# Must-not-match: ZERO false positives (parametrized per pair)
# ---------------------------------------------------------------------------

_pairs_data = _load_pairs()
_must_not_pairs = _pairs_data["must_not_match"]
_should_match_pairs = _pairs_data["should_match"]


@pytest.mark.parametrize(
    "pair",
    _must_not_pairs,
    ids=[p["id"] for p in _must_not_pairs],
)
def test_must_not_match_zero_false_positives(pair: dict):
    """Every must-not-match pair must score BELOW the similarity threshold.

    A failure here means the cache would incorrectly serve a cached response
    for a completely unrelated question — a correctness regression.
    """
    sim = _compute_similarity(pair["a"], pair["b"])
    threshold = _threshold()
    assert sim < threshold, (
        f"False positive! Pair '{pair['id']}' scored {sim:.4f} >= threshold {threshold}.\n"
        f"  a: {pair['a']!r}\n"
        f"  b: {pair['b']!r}\n"
        f"  note: {pair.get('note', '')}"
    )


# ---------------------------------------------------------------------------
# Should-match: report true-positive rate (soft assertion)
# ---------------------------------------------------------------------------

# BOW similarity of paraphrases varies widely (0.1–0.9 depending on wording).
# The per-pair floor for BOW mode is intentionally low: we just verify that
# the metric isn't completely broken (i.e., returns non-zero for any paraphrase).
# Real embeddings should comfortably exceed the cache threshold.
_BOW_PARAPHRASE_FLOOR = 0.10  # any real paraphrase shares at least one content word
_REAL_PARAPHRASE_FLOOR = 0.90  # real embeddings should comfortably exceed threshold


@pytest.mark.parametrize(
    "pair",
    _should_match_pairs,
    ids=[p["id"] for p in _should_match_pairs],
)
def test_should_match_shares_meaningful_similarity(pair: dict):
    """Should-match pairs must score above the paraphrase floor.

    This catches cases where two semantically equivalent prompts would
    *never* produce a semantic cache hit — e.g. a broken embed function
    that returns random vectors for all inputs.
    """
    sim = _compute_similarity(pair["a"], pair["b"])
    floor = _REAL_PARAPHRASE_FLOOR if _USE_REAL_EMBED else _BOW_PARAPHRASE_FLOOR
    assert sim >= floor, (
        f"Should-match pair '{pair['id']}' scored {sim:.4f} < floor {floor}.\n"
        f"  a: {pair['a']!r}\n"
        f"  b: {pair['b']!r}\n"
        f"  note: {pair.get('note', '')}"
    )


# ---------------------------------------------------------------------------
# Aggregate report: separation between match and no-match distributions
# ---------------------------------------------------------------------------


def test_similarity_gap_between_classes():
    """Mean similarity of should-match pairs must exceed mean of must-not-match.

    This sanity-checks that the similarity metric (BOW or real embedding)
    actually discriminates between paraphrases and unrelated prompts.
    """
    match_scores = [
        _compute_similarity(p["a"], p["b"]) for p in _should_match_pairs
    ]
    no_match_scores = [
        _compute_similarity(p["a"], p["b"]) for p in _must_not_pairs
    ]

    mean_match = sum(match_scores) / len(match_scores)
    mean_no_match = sum(no_match_scores) / len(no_match_scores)

    assert mean_match > mean_no_match, (
        f"Embedding failed to separate classes: "
        f"mean_match={mean_match:.4f}, mean_no_match={mean_no_match:.4f}"
    )


def test_max_must_not_match_score_is_below_threshold():
    """The highest-scoring must-not-match pair must remain below threshold.

    Equivalent to the per-pair parametrized test but expressed as a single
    aggregate assertion that also prints a full summary on failure.
    """
    threshold = _threshold()
    results: list[PairResult] = []

    for pair in _must_not_pairs:
        sim = _compute_similarity(pair["a"], pair["b"])
        results.append(
            PairResult(
                pair_id=pair["id"],
                text_a=pair["a"],
                text_b=pair["b"],
                similarity=sim,
                threshold=threshold,
                matched=sim >= threshold,
            )
        )

    false_positives = [r for r in results if r.matched]

    if false_positives:
        lines = [
            f"EVAL FAILURE — {len(false_positives)} false positive(s) at threshold={threshold}:"
        ]
        for r in false_positives:
            lines.append(
                f"  [{r.pair_id}] sim={r.similarity:.4f}  a={r.text_a!r}  b={r.text_b!r}"
            )
        scores_str = ", ".join(f"{r.similarity:.4f}" for r in results)
        lines.append(f"All scores: {scores_str}")
        pytest.fail("\n".join(lines))


@pytest.mark.skipif(not _USE_REAL_EMBED, reason="TP rate test requires real embeddings (set EVAL_EMBED_UPSTREAM + EVAL_AUTH_HEADER)")
def test_should_match_true_positive_rate():
    """At least 85 % of should-match pairs must score above the threshold.

    This test only runs when real embedding API credentials are configured.
    BOW similarity cannot reliably reproduce high cosine similarity for
    synonym-heavy paraphrases, so the TP rate check is skipped in BOW mode.
    """
    threshold = _threshold()
    scores = [_compute_similarity(p["a"], p["b"]) for p in _should_match_pairs]
    hits = sum(1 for s in scores if s >= threshold)
    rate = hits / len(scores)

    assert rate >= 0.85, (
        f"True-positive rate {rate:.2%} ({hits}/{len(scores)}) < 85%. "
        f"Scores: {[f'{s:.4f}' for s in scores]}"
    )
