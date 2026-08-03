"""Tests for the admin API: /admin/stats, /admin/purge, /admin/feedback.

Uses fakeredis as a drop-in Redis replacement and the ASGI test transport so
no real network connections or Redis server are required.
"""

from __future__ import annotations

import json

import fakeredis.aioredis as fakeredis
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from proxy import stats as stats_mod
from proxy.cache import exact as exact_mod
from proxy.cache.keys import make_exact_key, make_namespace
from proxy.config import load_config
from proxy.main import app


# ---------------------------------------------------------------------------
# Shared fixture: proxy client with fakeredis and no upstream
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
# Helper: pre-populate a cache entry and bump stats via the module API
# ---------------------------------------------------------------------------

_COMPLETION = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello!"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}

_BODY = {
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "Hello"}],
}


async def _seed_cache(redis_client, completion=None, body=None):
    """Store one completion in the exact cache and return (namespace, exact_key)."""
    completion = completion or _COMPLETION
    body = body or _BODY
    ns = make_namespace(body, auth_key="")
    key = make_exact_key(ns, body)
    await exact_mod.set(redis_client, key, completion, ttl=3600)
    await stats_mod.track_namespace_key(redis_client, ns, key, ttl=3600)
    return ns, key


# ---------------------------------------------------------------------------
# GET /admin/stats — zero state
# ---------------------------------------------------------------------------


async def test_stats_zero_state(admin_client: AsyncClient):
    resp = await admin_client.get("/admin/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_requests"] == 0
    assert data["exact_hits"] == 0
    assert data["semantic_hits"] == 0
    assert data["misses"] == 0
    assert data["bypasses"] == 0
    assert data["hit_rate"] == 0.0
    assert data["tokens_saved"]["total"] == 0
    assert data["dollars_saved"]["total"] == 0.0


# ---------------------------------------------------------------------------
# GET /admin/stats — after recording counters directly
# ---------------------------------------------------------------------------


async def test_stats_after_exact_hits(admin_client: AsyncClient):
    redis_client = app.state.redis

    await stats_mod.record_request(redis_client)
    await stats_mod.record_request(redis_client)
    await stats_mod.record_exact_hit(redis_client, _COMPLETION)
    await stats_mod.record_exact_hit(redis_client, _COMPLETION)

    resp = await admin_client.get("/admin/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_requests"] == 2
    assert data["exact_hits"] == 2
    assert data["hit_rate"] == 1.0
    # 2 hits × 10 prompt tokens + 2 hits × 5 completion tokens = 30 total
    assert data["tokens_saved"]["prompt"] == 20
    assert data["tokens_saved"]["completion"] == 10
    assert data["tokens_saved"]["total"] == 30
    # per-model breakdown present
    assert "gpt-4o-mini" in data["tokens_saved"]["by_model"]
    assert data["tokens_saved"]["by_model"]["gpt-4o-mini"]["prompt"] == 20


async def test_stats_hit_rate_with_misses(admin_client: AsyncClient):
    redis_client = app.state.redis

    # 1 hit out of 2 cacheable requests
    await stats_mod.record_request(redis_client)
    await stats_mod.record_request(redis_client)
    await stats_mod.record_exact_hit(redis_client, _COMPLETION)
    await stats_mod.record_miss(redis_client)

    resp = await admin_client.get("/admin/stats")
    data = resp.json()
    assert data["hit_rate"] == 0.5


async def test_stats_bypasses_excluded_from_hit_rate(admin_client: AsyncClient):
    redis_client = app.state.redis

    # 1 hit, 1 miss, 1 bypass → cacheable = 2, hit_rate = 0.5
    await stats_mod.record_request(redis_client)
    await stats_mod.record_request(redis_client)
    await stats_mod.record_request(redis_client)
    await stats_mod.record_exact_hit(redis_client, _COMPLETION)
    await stats_mod.record_miss(redis_client)
    await stats_mod.record_bypass(redis_client)

    resp = await admin_client.get("/admin/stats")
    data = resp.json()
    assert data["total_requests"] == 3
    assert data["bypasses"] == 1
    assert data["hit_rate"] == 0.5


async def test_stats_dollars_saved(admin_client: AsyncClient):
    redis_client = app.state.redis

    # gpt-4o: input=$2.50/1M, output=$10.00/1M
    # 10 prompt tokens saved + 5 completion tokens saved = 0.000025 + 0.00005 = $0.000075
    completion_gpt4o = dict(_COMPLETION, model="gpt-4o")
    await stats_mod.record_exact_hit(redis_client, completion_gpt4o)

    resp = await admin_client.get("/admin/stats")
    data = resp.json()
    assert "gpt-4o" in data["dollars_saved"]["by_model"]
    assert data["dollars_saved"]["total"] > 0.0


async def test_stats_dollars_saved_versioned_model_name(admin_client: AsyncClient):
    """OpenAI returns versioned names like gpt-4o-mini-2024-07-18; pricing should
    resolve via prefix match against the base name in config.yaml."""
    redis_client = app.state.redis

    # Simulate what OpenAI actually returns in the completion body
    versioned = dict(_COMPLETION, model="gpt-4o-mini-2024-07-18")
    await stats_mod.record_exact_hit(redis_client, versioned)

    resp = await admin_client.get("/admin/stats")
    data = resp.json()

    # Tokens tracked under the versioned name
    assert "gpt-4o-mini-2024-07-18" in data["tokens_saved"]["by_model"]
    # Dollar savings resolved via prefix match to gpt-4o-mini pricing
    assert data["dollars_saved"]["by_model"].get("gpt-4o-mini-2024-07-18", 0) > 0.0
    assert data["dollars_saved"]["total"] > 0.0


async def test_stats_semantic_hit_counted(admin_client: AsyncClient):
    redis_client = app.state.redis

    await stats_mod.record_request(redis_client)
    await stats_mod.record_semantic_hit(redis_client, _COMPLETION)

    resp = await admin_client.get("/admin/stats")
    data = resp.json()
    assert data["semantic_hits"] == 1
    assert data["total_hits"] == 1
    assert data["hit_rate"] == 1.0


# ---------------------------------------------------------------------------
# DELETE /admin/purge — all
# ---------------------------------------------------------------------------


async def test_purge_all_removes_exact_keys(admin_client: AsyncClient):
    redis_client = app.state.redis
    ns, key = await _seed_cache(redis_client)

    assert await redis_client.get(key) is not None

    resp = await admin_client.delete("/admin/purge")
    assert resp.status_code == 200
    data = resp.json()
    assert data["purged"] >= 1
    assert data["namespace"] is None

    assert await redis_client.get(key) is None


async def test_purge_all_removes_namespace_tracking_set(admin_client: AsyncClient):
    redis_client = app.state.redis
    ns, key = await _seed_cache(redis_client)

    from proxy.stats import _ns_key
    assert await redis_client.scard(_ns_key(ns)) > 0

    await admin_client.delete("/admin/purge")

    assert await redis_client.scard(_ns_key(ns)) == 0


# ---------------------------------------------------------------------------
# DELETE /admin/purge?namespace=<ns>
# ---------------------------------------------------------------------------


async def test_purge_namespace_removes_only_target_keys(admin_client: AsyncClient):
    redis_client = app.state.redis

    body_a = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hello"}]}
    body_b = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi there"}]}

    ns_a, key_a = await _seed_cache(redis_client, body=body_a)
    ns_b, key_b = await _seed_cache(redis_client, body=body_b)

    resp = await admin_client.delete(f"/admin/purge?namespace={ns_a}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["namespace"] == ns_a

    # ns_a's blob is gone; ns_b's blob is still present
    assert await redis_client.get(key_a) is None
    assert await redis_client.get(key_b) is not None


# ---------------------------------------------------------------------------
# POST /admin/feedback
# ---------------------------------------------------------------------------


async def test_post_feedback_returns_id(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/feedback",
        json={"cache_key": "cache:exact:abc123", "rating": 1, "comment": "Great answer"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "id" in data
    assert data["status"] == "recorded"
    assert len(data["id"]) == 32  # UUID hex


async def test_post_feedback_invalid_rating(admin_client: AsyncClient):
    resp = await admin_client.post(
        "/admin/feedback",
        json={"cache_key": "cache:exact:abc123", "rating": 5},
    )
    assert resp.status_code == 422


async def test_feedback_retrieved_via_get(admin_client: AsyncClient):
    for i in range(3):
        await admin_client.post(
            "/admin/feedback",
            json={"cache_key": f"cache:exact:key{i}", "rating": 1 if i % 2 == 0 else -1},
        )

    resp = await admin_client.get("/admin/feedback")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 3
    assert len(data["entries"]) == 3

    # newest entry is first (lpush order)
    entry = data["entries"][0]
    assert "id" in entry
    assert "cache_key" in entry
    assert "rating" in entry
    assert "ts" in entry


async def test_feedback_limit_param(admin_client: AsyncClient):
    for i in range(10):
        await admin_client.post(
            "/admin/feedback",
            json={"cache_key": f"cache:exact:k{i}", "rating": 0},
        )

    resp = await admin_client.get("/admin/feedback?limit=3")
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 3


# ---------------------------------------------------------------------------
# Redis unavailable path
# ---------------------------------------------------------------------------


async def test_stats_503_when_redis_unavailable(admin_client: AsyncClient):
    original = app.state.redis
    app.state.redis = None
    try:
        resp = await admin_client.get("/admin/stats")
        assert resp.status_code == 503
    finally:
        app.state.redis = original


async def test_purge_503_when_redis_unavailable(admin_client: AsyncClient):
    original = app.state.redis
    app.state.redis = None
    try:
        resp = await admin_client.delete("/admin/purge")
        assert resp.status_code == 503
    finally:
        app.state.redis = original


async def test_feedback_503_when_redis_unavailable(admin_client: AsyncClient):
    original = app.state.redis
    app.state.redis = None
    try:
        resp = await admin_client.post(
            "/admin/feedback",
            json={"cache_key": "key", "rating": 1},
        )
        assert resp.status_code == 503
    finally:
        app.state.redis = original
