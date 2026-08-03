"""Unit tests for proxy/threshold_tuner.py.

Tests cover:
- bow_similarity correctness
- evaluate_threshold metric calculations
- sweep_thresholds ordering and deduplication
- compute_optimal threshold selection
- generate_recommendation rationale
- load_eval_pairs file loading
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from proxy.threshold_tuner import (
    PairScore,
    ThresholdResult,
    bow_similarity,
    compute_optimal,
    evaluate_threshold,
    generate_recommendation,
    load_eval_pairs,
    sweep_thresholds,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_result(
    threshold: float,
    tp: int,
    fp: int,
    tn: int,
    fn: int,
) -> ThresholdResult:
    """Construct a ThresholdResult with consistent derived metrics."""
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    acc = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0.0
    return ThresholdResult(
        threshold=threshold,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        false_positive_rate=round(fpr, 4),
        accuracy=round(acc, 4),
        viable=fp == 0,
    )


# ---------------------------------------------------------------------------
# bow_similarity
# ---------------------------------------------------------------------------


class TestBowSimilarity:
    def test_identical_text_returns_one(self):
        assert bow_similarity("hello world", "hello world") == pytest.approx(1.0)

    def test_empty_both_returns_zero(self):
        assert bow_similarity("", "") == 0.0

    def test_one_empty_returns_zero(self):
        assert bow_similarity("hello world", "") == 0.0

    def test_completely_disjoint_vocabulary_returns_zero(self):
        assert bow_similarity("cat dog bird", "fish boat rocket") == pytest.approx(0.0)

    def test_partial_overlap_between_zero_and_one(self):
        sim = bow_similarity("sort list python", "python sort dictionary")
        assert 0.0 < sim < 1.0

    def test_symmetry(self):
        a = "What is the capital of France?"
        b = "Which city serves as the capital of France?"
        assert bow_similarity(a, b) == pytest.approx(bow_similarity(b, a))

    def test_case_insensitive(self):
        assert bow_similarity("Hello World", "hello world") == pytest.approx(1.0)

    def test_punctuation_stripped(self):
        # Non-alphanumeric chars are stripped by the tokenizer
        assert bow_similarity("sort! list.", "sort list") == pytest.approx(1.0)

    def test_should_match_pair_higher_than_must_not_match(self):
        # Paraphrases should score higher than unrelated topics
        sim_match = bow_similarity("What is the capital of France?", "Which city is the capital of France?")
        sim_no_match = bow_similarity("What is the capital of France?", "How do I bake a chocolate cake?")
        assert sim_match > sim_no_match


# ---------------------------------------------------------------------------
# evaluate_threshold
# ---------------------------------------------------------------------------


class TestEvaluateThreshold:
    @pytest.fixture
    def simple_pairs(self):
        return {
            "should_match": [
                {"id": "sm1", "a": "sort list python", "b": "python sort list", "note": ""},
                {"id": "sm2", "a": "hello world test", "b": "hello world test", "note": ""},
            ],
            "must_not_match": [
                {"id": "mnm1", "a": "cat eats fish", "b": "train departs station", "note": ""},
                {"id": "mnm2", "a": "quantum physics theory", "b": "bake chocolate cake recipe", "note": ""},
            ],
        }

    def test_threshold_zero_all_pairs_match(self, simple_pairs):
        r = evaluate_threshold(0.0, simple_pairs)
        # Every pair scores >= 0.0 → all should_match are TP, all must_not_match are FP
        assert r.tp == 2
        assert r.fp == 2
        assert r.tn == 0
        assert r.fn == 0

    def test_threshold_above_one_no_pairs_match(self, simple_pairs):
        r = evaluate_threshold(1.01, simple_pairs)
        assert r.tp == 0
        assert r.fp == 0
        assert r.tn == 2
        assert r.fn == 2

    def test_viable_when_fp_is_zero(self, simple_pairs):
        # At threshold 1.01 no pair matches → fp=0 → viable=True
        r = evaluate_threshold(1.01, simple_pairs)
        assert r.viable is True

    def test_not_viable_when_fp_exists(self, simple_pairs):
        r = evaluate_threshold(0.0, simple_pairs)
        assert r.viable is False

    def test_precision_formula(self, simple_pairs):
        r = evaluate_threshold(0.5, simple_pairs)
        if r.tp + r.fp > 0:
            expected = r.tp / (r.tp + r.fp)
            assert r.precision == pytest.approx(expected, abs=0.001)

    def test_recall_formula(self, simple_pairs):
        r = evaluate_threshold(0.5, simple_pairs)
        if r.tp + r.fn > 0:
            expected = r.tp / (r.tp + r.fn)
            assert r.recall == pytest.approx(expected, abs=0.001)

    def test_f1_formula(self, simple_pairs):
        r = evaluate_threshold(0.5, simple_pairs)
        if r.precision + r.recall > 0:
            expected = 2 * r.precision * r.recall / (r.precision + r.recall)
            assert r.f1 == pytest.approx(expected, abs=0.001)

    def test_accuracy_formula(self, simple_pairs):
        r = evaluate_threshold(0.5, simple_pairs)
        total = r.tp + r.fp + r.tn + r.fn
        if total > 0:
            assert r.accuracy == pytest.approx((r.tp + r.tn) / total, abs=0.001)

    def test_false_positive_rate_formula(self, simple_pairs):
        r = evaluate_threshold(0.5, simple_pairs)
        if r.fp + r.tn > 0:
            expected = r.fp / (r.fp + r.tn)
            assert r.false_positive_rate == pytest.approx(expected, abs=0.001)

    def test_tp_plus_fn_equals_should_match_count(self, simple_pairs):
        r = evaluate_threshold(0.5, simple_pairs)
        assert r.tp + r.fn == len(simple_pairs["should_match"])

    def test_fp_plus_tn_equals_must_not_match_count(self, simple_pairs):
        r = evaluate_threshold(0.5, simple_pairs)
        assert r.fp + r.tn == len(simple_pairs["must_not_match"])

    def test_pair_details_included_when_requested(self, simple_pairs):
        r = evaluate_threshold(0.5, simple_pairs, include_pair_details=True)
        total_pairs = len(simple_pairs["should_match"]) + len(simple_pairs["must_not_match"])
        assert len(r.pair_scores) == total_pairs

    def test_pair_details_empty_by_default(self, simple_pairs):
        r = evaluate_threshold(0.5, simple_pairs)
        assert r.pair_scores == []

    def test_pair_details_fields(self, simple_pairs):
        r = evaluate_threshold(0.5, simple_pairs, include_pair_details=True)
        for ps in r.pair_scores:
            assert isinstance(ps, PairScore)
            assert ps.expected in ("match", "no_match")
            assert ps.prediction in ("match", "no_match")
            assert isinstance(ps.correct, bool)
            assert 0.0 <= ps.similarity <= 1.0

    def test_should_match_pair_detail_expected_is_match(self, simple_pairs):
        r = evaluate_threshold(0.5, simple_pairs, include_pair_details=True)
        sm_ids = {p["id"] for p in simple_pairs["should_match"]}
        for ps in r.pair_scores:
            if ps.id in sm_ids:
                assert ps.expected == "match"

    def test_must_not_match_pair_detail_expected_is_no_match(self, simple_pairs):
        r = evaluate_threshold(0.5, simple_pairs, include_pair_details=True)
        mnm_ids = {p["id"] for p in simple_pairs["must_not_match"]}
        for ps in r.pair_scores:
            if ps.id in mnm_ids:
                assert ps.expected == "no_match"

    def test_empty_pairs_data(self):
        r = evaluate_threshold(0.9, {"should_match": [], "must_not_match": []})
        assert r.tp == r.fp == r.tn == r.fn == 0
        assert r.precision == 0.0
        assert r.recall == 0.0
        assert r.f1 == 0.0
        assert r.viable is True

    def test_threshold_stored_rounded(self):
        r = evaluate_threshold(0.912345678, {"should_match": [], "must_not_match": []})
        assert r.threshold == pytest.approx(0.9123, abs=0.0001)


# ---------------------------------------------------------------------------
# sweep_thresholds
# ---------------------------------------------------------------------------


class TestSweepThresholds:
    @pytest.fixture
    def minimal_pairs(self):
        return {
            "should_match": [{"id": "s1", "a": "hello world", "b": "hello world", "note": ""}],
            "must_not_match": [{"id": "m1", "a": "hello", "b": "quantum xyz", "note": ""}],
        }

    def test_results_sorted_by_threshold(self, minimal_pairs):
        results = sweep_thresholds([0.9, 0.7, 0.8], minimal_pairs)
        thresholds = [r.threshold for r in results]
        assert thresholds == sorted(thresholds)

    def test_deduplication(self, minimal_pairs):
        results = sweep_thresholds([0.9, 0.9, 0.9], minimal_pairs)
        assert len(results) == 1

    def test_returns_one_result_per_unique_threshold(self, minimal_pairs):
        results = sweep_thresholds([0.7, 0.8, 0.9, 0.8], minimal_pairs)
        assert len(results) == 3

    def test_empty_threshold_list(self, minimal_pairs):
        results = sweep_thresholds([], minimal_pairs)
        assert results == []

    def test_each_result_is_threshold_result(self, minimal_pairs):
        results = sweep_thresholds([0.8, 0.9], minimal_pairs)
        for r in results:
            assert isinstance(r, ThresholdResult)


# ---------------------------------------------------------------------------
# compute_optimal
# ---------------------------------------------------------------------------


class TestComputeOptimal:
    def test_zero_fp_picks_lowest_viable_threshold(self):
        results = [
            _make_result(0.80, tp=15, fp=2, tn=16, fn=0),
            _make_result(0.90, tp=12, fp=0, tn=18, fn=3),
            _make_result(0.95, tp=10, fp=0, tn=18, fn=5),
        ]
        opt = compute_optimal(results)
        # Lowest viable (highest recall) is 0.90
        assert opt["zero_false_positives"]["threshold"] == 0.90

    def test_zero_fp_is_none_when_all_have_fp(self):
        results = [
            _make_result(0.80, tp=15, fp=2, tn=16, fn=0),
            _make_result(0.85, tp=14, fp=1, tn=17, fn=1),
        ]
        opt = compute_optimal(results)
        assert opt["zero_false_positives"] is None

    def test_best_f1_field_is_present(self):
        results = [
            _make_result(0.90, tp=12, fp=0, tn=18, fn=3),
            _make_result(0.80, tp=15, fp=1, tn=17, fn=0),
        ]
        opt = compute_optimal(results)
        assert "best_f1" in opt
        assert opt["best_f1"]["threshold"] in {0.80, 0.90}

    def test_empty_results(self):
        opt = compute_optimal([])
        assert opt["zero_false_positives"] is None
        assert opt["best_f1"] is None

    def test_zero_fp_includes_recall_and_f1(self):
        results = [_make_result(0.90, tp=12, fp=0, tn=18, fn=3)]
        opt = compute_optimal(results)
        assert "recall" in opt["zero_false_positives"]
        assert "f1" in opt["zero_false_positives"]

    def test_best_f1_includes_fp(self):
        results = [_make_result(0.80, tp=14, fp=1, tn=17, fn=1)]
        opt = compute_optimal(results)
        assert "fp" in opt["best_f1"]


# ---------------------------------------------------------------------------
# generate_recommendation
# ---------------------------------------------------------------------------


class TestGenerateRecommendation:
    def test_prefers_lowest_viable_threshold(self):
        results = [
            _make_result(0.80, tp=15, fp=2, tn=16, fn=0),
            _make_result(0.90, tp=12, fp=0, tn=18, fn=3),
            _make_result(0.95, tp=10, fp=0, tn=18, fn=5),
        ]
        rec = generate_recommendation(results)
        assert rec["threshold"] == 0.90  # lowest with zero FP

    def test_falls_back_to_best_f1_when_all_have_fp(self):
        results = [
            _make_result(0.70, tp=15, fp=3, tn=15, fn=0),
            _make_result(0.80, tp=14, fp=2, tn=16, fn=1),
        ]
        rec = generate_recommendation(results)
        assert rec["threshold"] is not None
        assert "false positive" in rec["rationale"].lower()

    def test_recommendation_has_rationale_string(self):
        results = [_make_result(0.90, tp=12, fp=0, tn=18, fn=3)]
        rec = generate_recommendation(results)
        assert isinstance(rec["rationale"], str)
        assert len(rec["rationale"]) > 0

    def test_empty_results(self):
        rec = generate_recommendation([])
        assert rec["threshold"] is None

    def test_rationale_mentions_zero_false_positives_for_viable(self):
        results = [_make_result(0.90, tp=12, fp=0, tn=18, fn=3)]
        rec = generate_recommendation(results)
        assert "zero false positives" in rec["rationale"].lower()


# ---------------------------------------------------------------------------
# load_eval_pairs
# ---------------------------------------------------------------------------


class TestLoadEvalPairs:
    def test_loads_bundled_file(self):
        pairs = load_eval_pairs()
        assert "should_match" in pairs
        assert "must_not_match" in pairs

    def test_bundled_file_has_pairs(self):
        pairs = load_eval_pairs()
        assert len(pairs["should_match"]) > 0
        assert len(pairs["must_not_match"]) > 0

    def test_returns_empty_for_missing_file(self, tmp_path):
        pairs = load_eval_pairs(tmp_path / "nonexistent.json")
        assert pairs == {"should_match": [], "must_not_match": []}

    def test_loads_custom_file(self, tmp_path):
        custom = {
            "should_match": [{"id": "x1", "a": "foo", "b": "foo", "note": ""}],
            "must_not_match": [{"id": "x2", "a": "foo", "b": "bar", "note": ""}],
        }
        p = tmp_path / "custom_pairs.json"
        p.write_text(json.dumps(custom))
        pairs = load_eval_pairs(p)
        assert len(pairs["should_match"]) == 1
        assert len(pairs["must_not_match"]) == 1

    def test_bundled_pairs_have_required_fields(self):
        pairs = load_eval_pairs()
        for pair in pairs["should_match"] + pairs["must_not_match"]:
            assert "id" in pair
            assert "a" in pair
            assert "b" in pair


# ---------------------------------------------------------------------------
# Integration: evaluate real eval_pairs.json at a high threshold
# ---------------------------------------------------------------------------


class TestRealEvalPairsAtHighThreshold:
    """Smoke-tests using the actual eval_pairs.json at a strict threshold."""

    def test_must_not_match_have_zero_fp_at_high_threshold(self):
        """At threshold=1.0 nothing matches — no false positives."""
        pairs = load_eval_pairs()
        r = evaluate_threshold(1.0, pairs)
        assert r.fp == 0

    def test_should_match_all_fn_at_threshold_above_one(self):
        pairs = load_eval_pairs()
        r = evaluate_threshold(1.01, pairs)
        assert r.fn == len(pairs["should_match"])
        assert r.tn == len(pairs["must_not_match"])

    def test_sweep_produces_monotone_recall(self):
        """Increasing threshold should not increase recall (non-increasing)."""
        pairs = load_eval_pairs()
        thresholds = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]
        results = sweep_thresholds(thresholds, pairs)
        recalls = [r.recall for r in results]
        for i in range(len(recalls) - 1):
            assert recalls[i] >= recalls[i + 1] - 1e-6, (
                f"Recall increased from {recalls[i]} to {recalls[i+1]} "
                f"at thresholds {results[i].threshold} → {results[i+1].threshold}"
            )

    def test_sweep_produces_monotone_false_positive_rate(self):
        """Increasing threshold should not increase FPR (non-increasing)."""
        pairs = load_eval_pairs()
        thresholds = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]
        results = sweep_thresholds(thresholds, pairs)
        fprs = [r.false_positive_rate for r in results]
        for i in range(len(fprs) - 1):
            assert fprs[i] >= fprs[i + 1] - 1e-6
