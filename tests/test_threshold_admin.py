"""Integration tests for the threshold tuner admin endpoints.

Covers:
- GET  /admin/threshold         — current config
- POST /admin/threshold/tune    — sweep with explicit list, sweep mode,
                                  pair_details flag, live_vectors flag,
                                  Redis-unavailable path, bad request handling.

Uses fakeredis as a drop-in Redis replacement and the ASGI test transport so
no real network connections or Redis server are required.
"""

from __future__ import annotations

import struct

import fakeredis.aioredis as fakeredis
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from proxy.config import load_config
from proxy.main import app


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def admin_client():
    """AsyncClient pointed at the proxy app with a fresh fakeredis instance."""
    app.state.config = load_config()
    app.state.redis = fakeredis.FakeRedis(decode_responses=False)
    app.state.semantic_enabled = False

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=True),
        base_url="http://testserver",
    ) as client:
        yield client

    await app.state.redis.aclose()
    del app.state.config
    del app.state.redis


# ---------------------------------------------------------------------------
# Helper: inject fake semantic vectors into fakeredis
# ---------------------------------------------------------------------------


def _unit_vec(dims: int, value: float) -> bytes:
    """Return a dims-dimensional unit vector (all components equal, L2-normalised)."""
    component = value / (dims ** 0.5)
    floats = [component] * dims
    norm = sum(x * x for x in floats) ** 0.5
    floats = [x / norm for x in floats]
    return struct.pack(f"<{dims}f", *floats)


async def _seed_vectors(redis_client, namespace: str = "ns1", count: int = 3, dims: int = 16):
    """Insert *count* fake semantic vector entries into fakeredis."""
    for i in range(count):
        key = f"sem:{namespace}:digest{i:04d}"
        rk = f"cache:exact:key{i:04d}"
        vec = _unit_vec(dims, float(i + 1))
        await redis_client.hset(key, mapping={"ns": namespace, "rk": rk, "vec": vec})


# ---------------------------------------------------------------------------
# GET /admin/threshold
# ---------------------------------------------------------------------------


async def test_get_threshold_returns_config(admin_client: AsyncClient):
    resp = await admin_client.get("/admin/threshold")
    assert resp.status_code == 200
    data = resp.json()
    assert "similarity_threshold" in data
    assert "max_temperature" in data
    assert "ttl_seconds" in data


async def test_get_threshold_values_match_config(admin_client: AsyncClient):
    cfg = load_config()
    resp = await admin_client.get("/admin/threshold")
    data = resp.json()
    assert data["similarity_threshold"] == cfg.cache.similarity_threshold
    assert data["max_temperature"] == cfg.cache.max_temperature
    assert data["ttl_seconds"] == cfg.cache.ttl_seconds


# ---------------------------------------------------------------------------
# POST /admin/threshold/tune — explicit threshold list
# ---------------------------------------------------------------------------


async def test_tune_explicit_thresholds_returns_200(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.85, 0.90, 0.95], "include_live_vectors": False},
    )
    assert resp.status_code == 200


async def test_tune_explicit_thresholds_count(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.80, 0.85, 0.90], "include_live_vectors": False},
    )
    data = resp.json()
    assert data["thresholds_evaluated"] == 3
    assert len(data["results"]) == 3


async def test_tune_deduplicates_thresholds(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90, 0.90, 0.90], "include_live_vectors": False},
    )
    data = resp.json()
    assert data["thresholds_evaluated"] == 1


async def test_tune_results_sorted_ascending(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.95, 0.80, 0.90], "include_live_vectors": False},
    )
    data = resp.json()
    thresholds = [r["threshold"] for r in data["results"]]
    assert thresholds == sorted(thresholds)


async def test_tune_result_has_required_fields(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90], "include_live_vectors": False},
    )
    data = resp.json()
    row = data["results"][0]
    for field in ("threshold", "tp", "fp", "tn", "fn", "precision", "recall", "f1",
                  "false_positive_rate", "accuracy", "viable"):
        assert field in row, f"Missing field: {field}"


async def test_tune_top_level_fields(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90], "include_live_vectors": False},
    )
    data = resp.json()
    for key in ("current_threshold", "data_sources", "thresholds_evaluated",
                "results", "optimal", "recommendation"):
        assert key in data, f"Missing top-level key: {key}"


async def test_tune_current_threshold_matches_config(admin_client: AsyncClient):
    cfg = load_config()
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90], "include_live_vectors": False},
    )
    data = resp.json()
    assert data["current_threshold"] == cfg.cache.similarity_threshold


async def test_tune_eval_pairs_data_source_populated(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90], "include_live_vectors": False},
    )
    data = resp.json()
    ep = data["data_sources"]["eval_pairs"]
    assert ep["should_match"] > 0
    assert ep["must_not_match"] > 0
    assert ep["total"] == ep["should_match"] + ep["must_not_match"]
    assert ep["similarity_method"] == "bag_of_words_cosine"


async def test_tune_optimal_field_present(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.85, 0.90, 0.95], "include_live_vectors": False},
    )
    data = resp.json()
    assert "zero_false_positives" in data["optimal"]
    assert "best_f1" in data["optimal"]


async def test_tune_recommendation_has_threshold_and_rationale(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.85, 0.90], "include_live_vectors": False},
    )
    data = resp.json()
    rec = data["recommendation"]
    assert "threshold" in rec
    assert "rationale" in rec
    assert isinstance(rec["rationale"], str)


# ---------------------------------------------------------------------------
# POST /admin/threshold/tune — sweep mode (threshold_min/max/step)
# ---------------------------------------------------------------------------


async def test_tune_sweep_mode_produces_correct_count(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={
            "threshold_min": 0.80,
            "threshold_max": 0.95,
            "threshold_step": 0.05,
            "include_live_vectors": False,
        },
    )
    data = resp.json()
    # 0.80, 0.85, 0.90, 0.95 → 4 thresholds
    assert data["thresholds_evaluated"] == 4


async def test_tune_sweep_results_in_valid_range(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={
            "threshold_min": 0.85,
            "threshold_max": 0.95,
            "threshold_step": 0.05,
            "include_live_vectors": False,
        },
    )
    data = resp.json()
    for row in data["results"]:
        assert 0.85 <= row["threshold"] <= 0.95


# ---------------------------------------------------------------------------
# POST /admin/threshold/tune — include_pair_details
# ---------------------------------------------------------------------------


async def test_tune_pair_details_not_included_by_default(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90], "include_live_vectors": False},
    )
    data = resp.json()
    assert "pair_details" not in data["results"][0]


async def test_tune_pair_details_included_when_requested(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90], "include_pair_details": True, "include_live_vectors": False},
    )
    data = resp.json()
    row = data["results"][0]
    assert "pair_details" in row
    assert isinstance(row["pair_details"], list)
    assert len(row["pair_details"]) > 0


async def test_tune_pair_details_fields(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90], "include_pair_details": True, "include_live_vectors": False},
    )
    data = resp.json()
    for detail in data["results"][0]["pair_details"]:
        for field in ("id", "text_a", "text_b", "note", "similarity", "expected", "prediction", "correct"):
            assert field in detail, f"Missing pair_detail field: {field}"


async def test_tune_pair_details_expected_values(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90], "include_pair_details": True, "include_live_vectors": False},
    )
    data = resp.json()
    for detail in data["results"][0]["pair_details"]:
        assert detail["expected"] in ("match", "no_match")
        assert detail["prediction"] in ("match", "no_match")
        assert isinstance(detail["correct"], bool)


# ---------------------------------------------------------------------------
# POST /admin/threshold/tune — live Redis vector analysis
# ---------------------------------------------------------------------------


async def test_tune_live_vectors_skipped_when_disabled(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90], "include_live_vectors": False},
    )
    data = resp.json()
    assert data["data_sources"]["live_vectors"] is None


async def test_tune_live_vectors_empty_redis(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90], "include_live_vectors": True},
    )
    data = resp.json()
    lv = data["data_sources"]["live_vectors"]
    assert lv is not None
    assert lv["total_vectors"] == 0
    assert lv["pairwise_similarities"] is None


async def test_tune_live_vectors_with_seeded_data(admin_client: AsyncClient):
    await _seed_vectors(app.state.redis, count=3, dims=16)

    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90], "include_live_vectors": True, "max_live_vectors": 10},
    )
    data = resp.json()
    lv = data["data_sources"]["live_vectors"]
    assert lv["total_vectors"] == 3
    assert lv["sampled_vectors"] == 3
    # 3 vectors → C(3,2) = 3 pairs
    assert lv["pairwise_similarities"]["pair_count"] == 3
    assert lv["cross_hit_rates_by_threshold"] is not None


async def test_tune_live_vectors_stats_fields(admin_client: AsyncClient):
    await _seed_vectors(app.state.redis, count=4, dims=16)

    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90], "include_live_vectors": True},
    )
    data = resp.json()
    ps = data["data_sources"]["live_vectors"]["pairwise_similarities"]
    for field in ("pair_count", "mean", "median", "min", "max", "p25", "p75"):
        assert field in ps, f"Missing pairwise_similarities field: {field}"


async def test_tune_live_vectors_cross_hit_rate_keys(admin_client: AsyncClient):
    await _seed_vectors(app.state.redis, count=3, dims=16)

    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90], "include_live_vectors": True},
    )
    data = resp.json()
    rates = data["data_sources"]["live_vectors"]["cross_hit_rates_by_threshold"]
    # Thresholds from 0.50 to 0.95 in steps of 0.05
    assert "0.5" in rates or "0.50" in rates or any(k.startswith("0.5") for k in rates)
    for t_key, t_val in rates.items():
        assert "pairs_above_threshold" in t_val
        assert "cross_hit_rate" in t_val
        assert 0.0 <= t_val["cross_hit_rate"] <= 1.0


async def test_tune_live_vectors_respects_max_limit(admin_client: AsyncClient):
    await _seed_vectors(app.state.redis, count=10, dims=16)

    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90], "include_live_vectors": True, "max_live_vectors": 3},
    )
    data = resp.json()
    lv = data["data_sources"]["live_vectors"]
    assert lv["total_vectors"] == 10
    assert lv["sampled_vectors"] <= 3


# ---------------------------------------------------------------------------
# POST /admin/threshold/tune — Redis unavailable
# ---------------------------------------------------------------------------


async def test_tune_redis_unavailable_still_returns_eval_pair_results(admin_client: AsyncClient):
    original = app.state.redis
    app.state.redis = None
    try:
        resp = await admin_client.post(
            "/admin/threshold/tune",
            json={"thresholds": [0.90], "include_live_vectors": True},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["thresholds_evaluated"] == 1
        # Live vectors gracefully degraded
        lv = data["data_sources"]["live_vectors"]
        assert lv is not None
        assert "error" in lv
    finally:
        app.state.redis = original


async def test_tune_redis_unavailable_eval_pairs_still_valid(admin_client: AsyncClient):
    original = app.state.redis
    app.state.redis = None
    try:
        resp = await admin_client.post(
            "/admin/threshold/tune",
            json={"thresholds": [0.90, 0.95], "include_live_vectors": False},
        )
        data = resp.json()
        assert data["thresholds_evaluated"] == 2
        for row in data["results"]:
            total = row["tp"] + row["fp"] + row["tn"] + row["fn"]
            assert total > 0
    finally:
        app.state.redis = original


# ---------------------------------------------------------------------------
# POST /admin/threshold/tune — input validation
# ---------------------------------------------------------------------------


async def test_tune_invalid_threshold_step_zero_rejected(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"threshold_min": 0.80, "threshold_max": 0.95, "threshold_step": 0.0},
    )
    assert resp.status_code == 422


async def test_tune_threshold_above_one_filtered_out(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [1.5, 2.0], "include_live_vectors": False},
    )
    # All thresholds > 1.0 are filtered → empty list → 422
    assert resp.status_code == 422


async def test_tune_mixed_valid_invalid_thresholds(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.85, 1.5, 0.90], "include_live_vectors": False},
    )
    data = resp.json()
    # Only the two valid thresholds survive
    assert data["thresholds_evaluated"] == 2


async def test_tune_max_live_vectors_below_min_rejected(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/threshold/tune",
        json={"thresholds": [0.90], "include_live_vectors": True, "max_live_vectors": 1},
    )
    assert resp.status_code == 422
