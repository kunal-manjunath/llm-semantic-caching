"""Tests for tier-2 semantic cache: proxy.cache.semantic + main.py integration.

Strategy
--------
* Unit tests cover the pure helpers (``messages_to_text``,
  ``_normalize_floats_to_bytes``, ``async_embed``, ``upsert``, ``search``)
  using mocked httpx and mocked Redis — no model download, no network, no
  Redis Stack required.
* Integration tests re-use the ``sem_proxy_client`` fixture and
  monkey-patch the semantic module to verify:
  - A semantic hit returns ``x-cache: hit-semantic`` with a similarity header.
  - A semantic miss (below threshold) falls through to the upstream.
  - A dangling vector (blob TTL expired) is cleaned up and treated as a miss.
  - The write-back task upserts to the semantic index after a miss.
"""

from __future__ import annotations

import math
import random
import struct
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import urlparse

import fakeredis.aioredis as fakeredis
import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from httpx import ASGITransport, AsyncClient

import proxy.cache.semantic as sem_mod
import proxy.main as main_mod
from proxy.cache import exact, keys
from proxy.config import load_config
from proxy.main import app


# ---------------------------------------------------------------------------
# Helpers — no numpy, pure stdlib
# ---------------------------------------------------------------------------

def _make_vec(dims: int = 1536, seed: int = 42) -> bytes:
    """Return a deterministic unit-normed float32 vector as bytes."""
    rng = random.Random(seed)
    v = [rng.gauss(0.0, 1.0) for _ in range(dims)]
    norm = math.sqrt(sum(x * x for x in v))
    v = [x / norm for x in v]
    return struct.pack(f"<{dims}f", *v)


def _vec_to_floats(b: bytes) -> list[float]:
    n = len(b) // 4
    return list(struct.unpack(f"<{n}f", b))


# ---------------------------------------------------------------------------
# Unit tests — messages_to_text
# ---------------------------------------------------------------------------


def test_messages_to_text_basic():
    messages = [{"role": "user", "content": "Hello"}]
    assert sem_mod.messages_to_text(messages) == "Hello"


def test_messages_to_text_excludes_system():
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
    ]
    assert sem_mod.messages_to_text(messages) == "Hello"


def test_messages_to_text_includes_assistant():
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
        {"role": "user", "content": "How are you?"},
    ]
    result = sem_mod.messages_to_text(messages)
    assert "Hello" in result
    assert "Hi there" in result
    assert "How are you?" in result


def test_messages_to_text_multi_modal():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this"},
                {"type": "image_url", "image_url": {"url": "http://example.com/img.png"}},
            ],
        }
    ]
    assert sem_mod.messages_to_text(messages) == "Describe this"


def test_messages_to_text_empty_messages():
    assert sem_mod.messages_to_text([]) == ""


def test_messages_to_text_only_system():
    messages = [{"role": "system", "content": "You are helpful."}]
    assert sem_mod.messages_to_text(messages) == ""


def test_messages_to_text_strips_whitespace():
    messages = [{"role": "user", "content": "  Hello  "}]
    assert sem_mod.messages_to_text(messages) == "Hello"


# ---------------------------------------------------------------------------
# Unit tests — _normalize_floats_to_bytes
# ---------------------------------------------------------------------------


def test_normalize_returns_bytes_of_correct_size():
    floats = [1.0] * 1536
    result = sem_mod._normalize_floats_to_bytes(floats)
    assert isinstance(result, bytes)
    assert len(result) == 1536 * 4


def test_normalize_produces_unit_norm():
    rng = random.Random(0)
    floats = [rng.gauss(0, 1) * 5 for _ in range(1536)]
    result = sem_mod._normalize_floats_to_bytes(floats)
    recovered = _vec_to_floats(result)
    norm = math.sqrt(sum(x * x for x in recovered))
    assert abs(norm - 1.0) < 1e-5, f"Expected unit norm, got {norm}"


def test_normalize_handles_zero_vector():
    floats = [0.0] * 384
    result = sem_mod._normalize_floats_to_bytes(floats)
    recovered = _vec_to_floats(result)
    assert all(x == 0.0 for x in recovered)


def test_normalize_little_endian_packing():
    """Verify the bytes decode back to the same values via struct."""
    floats = [1.0, 2.0, 3.0]
    norm = math.sqrt(14.0)
    expected = [1.0 / norm, 2.0 / norm, 3.0 / norm]
    result = sem_mod._normalize_floats_to_bytes(floats)
    recovered = list(struct.unpack("<3f", result))
    for a, b in zip(expected, recovered):
        assert abs(a - b) < 1e-6


# ---------------------------------------------------------------------------
# Unit tests — async_embed (mocked httpx)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_embed_returns_bytes():
    dims = 1536
    raw_floats = [0.5] * dims
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {"data": [{"embedding": raw_floats}]}

    with patch("proxy.cache.semantic.httpx.AsyncClient") as MockClient:
        instance = AsyncMock()
        instance.post = AsyncMock(return_value=mock_response)
        instance.__aenter__ = AsyncMock(return_value=instance)
        instance.__aexit__ = AsyncMock(return_value=False)
        MockClient.return_value = instance

        result = await sem_mod.async_embed(
            "hello",
            "https://api.openai.com",
            "text-embedding-3-small",
            "Bearer sk-test",
        )

    assert isinstance(result, bytes)
    assert len(result) == dims * 4


@pytest.mark.asyncio
async def test_async_embed_result_is_unit_normed():
    dims = 1536
    raw_floats = [2.0] * dims  # non-unit vector
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {"data": [{"embedding": raw_floats}]}

    with patch("proxy.cache.semantic.httpx.AsyncClient") as MockClient:
        instance = AsyncMock()
        instance.post = AsyncMock(return_value=mock_response)
        instance.__aenter__ = AsyncMock(return_value=instance)
        instance.__aexit__ = AsyncMock(return_value=False)
        MockClient.return_value = instance

        result = await sem_mod.async_embed(
            "hello", "https://api.openai.com", "text-embedding-3-small", "Bearer sk-test"
        )

    recovered = _vec_to_floats(result)
    norm = math.sqrt(sum(x * x for x in recovered))
    assert abs(norm - 1.0) < 1e-5


@pytest.mark.asyncio
async def test_async_embed_raises_on_http_error():
    with patch("proxy.cache.semantic.httpx.AsyncClient") as MockClient:
        instance = AsyncMock()
        instance.post = AsyncMock(side_effect=httpx.HTTPStatusError(
            "401", request=MagicMock(), response=MagicMock()
        ))
        instance.__aenter__ = AsyncMock(return_value=instance)
        instance.__aexit__ = AsyncMock(return_value=False)
        MockClient.return_value = instance

        with pytest.raises(httpx.HTTPStatusError):
            await sem_mod.async_embed(
                "hello", "https://api.openai.com", "text-embedding-3-small", "Bearer bad-key"
            )


@pytest.mark.asyncio
async def test_async_embed_forwards_auth_header():
    """The Authorization header must be forwarded to the embedding endpoint."""
    raw_floats = [1.0] * 1536
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {"data": [{"embedding": raw_floats}]}

    with patch("proxy.cache.semantic.httpx.AsyncClient") as MockClient:
        instance = AsyncMock()
        instance.post = AsyncMock(return_value=mock_response)
        instance.__aenter__ = AsyncMock(return_value=instance)
        instance.__aexit__ = AsyncMock(return_value=False)
        MockClient.return_value = instance

        await sem_mod.async_embed(
            "hello", "https://api.openai.com", "text-embedding-3-small", "Bearer sk-mykey"
        )

        call_kwargs = instance.post.call_args.kwargs
        assert call_kwargs["headers"]["Authorization"] == "Bearer sk-mykey"


# ---------------------------------------------------------------------------
# Unit tests — upsert (mocked Redis)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_upsert_calls_hset_and_expire():
    mock_redis = AsyncMock()
    namespace = "abc123"
    response_key = "cache:exact:deadbeef"
    embedding = _make_vec()
    ttl = 3600

    await sem_mod.upsert(mock_redis, namespace, response_key, embedding, ttl)

    mock_redis.hset.assert_called_once()
    mapping = mock_redis.hset.call_args.kwargs["mapping"]
    assert mapping[sem_mod._NS_FIELD] == namespace
    assert mapping[sem_mod._RK_FIELD] == response_key
    assert mapping[sem_mod._VEC_FIELD] == embedding

    expire_args = mock_redis.expire.call_args.args
    assert expire_args[1] == ttl


@pytest.mark.asyncio
async def test_upsert_key_is_deterministic():
    response_key = "cache:exact:aaaa"
    namespace = "ns1"
    keys_seen: set[str] = set()

    for _ in range(3):
        mock_redis = AsyncMock()
        await sem_mod.upsert(mock_redis, namespace, response_key, _make_vec(), 3600)
        keys_seen.add(mock_redis.hset.call_args.args[0])

    assert len(keys_seen) == 1


@pytest.mark.asyncio
async def test_upsert_different_response_keys_produce_different_redis_keys():
    mock_a, mock_b = AsyncMock(), AsyncMock()
    await sem_mod.upsert(mock_a, "ns", "cache:exact:aaaa", _make_vec(seed=1), 3600)
    await sem_mod.upsert(mock_b, "ns", "cache:exact:bbbb", _make_vec(seed=2), 3600)
    key_a = mock_a.hset.call_args.args[0]
    key_b = mock_b.hset.call_args.args[0]
    assert key_a != key_b


# ---------------------------------------------------------------------------
# Unit tests — ensure_index (mocked Redis)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ensure_index_creates_index_when_missing():
    mock_ft = MagicMock()
    mock_ft.info = AsyncMock(side_effect=Exception("Index not found"))
    mock_ft.create_index = AsyncMock()
    mock_redis = MagicMock()
    mock_redis.ft.return_value = mock_ft

    await sem_mod.ensure_index(mock_redis, dims=1536)

    mock_ft.create_index.assert_called_once()


@pytest.mark.asyncio
async def test_ensure_index_skips_creation_when_already_exists():
    mock_ft = MagicMock()
    mock_ft.info = AsyncMock(return_value={"index_name": sem_mod.INDEX_NAME})
    mock_ft.create_index = AsyncMock()
    mock_redis = MagicMock()
    mock_redis.ft.return_value = mock_ft

    await sem_mod.ensure_index(mock_redis, dims=1536)

    mock_ft.create_index.assert_not_called()


# ---------------------------------------------------------------------------
# Unit tests — search (mocked Redis)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_returns_empty_list_on_redis_error():
    mock_ft = MagicMock()
    mock_ft.search = AsyncMock(side_effect=Exception("search failed"))
    mock_redis = MagicMock()
    mock_redis.ft.return_value = mock_ft

    result = await sem_mod.search(mock_redis, _make_vec(), "ns1")
    assert result == []


@pytest.mark.asyncio
async def test_search_converts_distance_to_similarity():
    """COSINE distance 0.05 → similarity 0.95."""
    fake_doc = MagicMock()
    fake_doc.id = "sem:ns1:abc"
    object.__setattr__(fake_doc, "_dist", "0.05")
    fake_doc.rk = "cache:exact:abc"

    mock_result = MagicMock()
    mock_result.docs = [fake_doc]
    mock_ft = MagicMock()
    mock_ft.search = AsyncMock(return_value=mock_result)
    mock_redis = MagicMock()
    mock_redis.ft.return_value = mock_ft

    hits = await sem_mod.search(mock_redis, _make_vec(), "ns1")

    assert len(hits) == 1
    assert abs(hits[0]["score"] - 0.95) < 1e-6
    assert hits[0]["response_key"] == "cache:exact:abc"
    assert hits[0]["id"] == "sem:ns1:abc"


@pytest.mark.asyncio
async def test_search_filters_docs_without_response_key():
    bad_doc = MagicMock()
    bad_doc.id = "sem:ns1:bad"
    object.__setattr__(bad_doc, "_dist", "0.1")
    bad_doc.rk = None

    mock_result = MagicMock()
    mock_result.docs = [bad_doc]
    mock_ft = MagicMock()
    mock_ft.search = AsyncMock(return_value=mock_result)
    mock_redis = MagicMock()
    mock_redis.ft.return_value = mock_ft

    hits = await sem_mod.search(mock_redis, _make_vec(), "ns1")
    assert hits == []


# ---------------------------------------------------------------------------
# Integration fixtures
# ---------------------------------------------------------------------------

mock_upstream = FastAPI()

_COMPLETION = {
    "id": "chatcmpl-upstream",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from upstream!"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}


@mock_upstream.post("/v1/chat/completions")
async def _mock_chat(request: Request):
    body = await request.json()
    if body.get("stream"):
        _chunks = [
            b'data: {"id":"chatcmpl-sem1","object":"chat.completion.chunk","model":"gpt-4o-mini","created":1700000000,"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n',
            b'data: {"id":"chatcmpl-sem1","object":"chat.completion.chunk","model":"gpt-4o-mini","created":1700000000,"choices":[{"index":0,"delta":{"content":"Hello from upstream!"},"finish_reason":null}]}\n\n',
            b'data: {"id":"chatcmpl-sem1","object":"chat.completion.chunk","model":"gpt-4o-mini","created":1700000000,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
            b"data: [DONE]\n\n",
        ]

        async def _gen():
            for c in _chunks:
                yield c

        return StreamingResponse(_gen(), media_type="text/event-stream")
    return JSONResponse(_COMPLETION)


@pytest_asyncio.fixture
async def sem_proxy_client(monkeypatch):
    """
    Proxy client with:
    * Upstream calls redirected to ``mock_upstream``.
    * ``fakeredis`` injected as ``app.state.redis``.
    * ``semantic_enabled`` set to True.
    * ``async_embed`` monkey-patched to return a deterministic vector
      (avoids real embedding API calls).
    """
    monkeypatch.setenv("UPSTREAM_BASE_URL", "http://mock-upstream")

    transport = ASGITransport(app=mock_upstream)

    async def _mock_open_stream(base_url, path, body, headers, timeout):
        url = "http://mock-upstream" + path
        client = httpx.AsyncClient(transport=transport)
        req = client.build_request("POST", url, json=body, headers=headers)
        resp = await client.send(req, stream=True)
        return client, resp

    async def _mock_fetch(base_url, path, body, headers, timeout):
        url = "http://mock-upstream" + path
        async with httpx.AsyncClient(transport=transport) as client:
            resp = await client.post(url, json=body, headers=headers)
            _ = resp.content
            return resp

    async def _mock_proxy_request(method, url, headers, content, timeout):
        path = urlparse(url).path
        mock_url = "http://mock-upstream" + path
        async with httpx.AsyncClient(transport=transport) as client:
            resp = await client.request(method=method, url=mock_url, headers=headers, content=content)
            _ = resp.content
            return resp

    monkeypatch.setattr(main_mod, "open_stream", _mock_open_stream)
    monkeypatch.setattr(main_mod, "fetch", _mock_fetch)
    monkeypatch.setattr(main_mod, "proxy_request", _mock_proxy_request)

    # Patch async_embed so no real embedding API is called
    monkeypatch.setattr(sem_mod, "async_embed", AsyncMock(return_value=_make_vec()))

    app.state.config = load_config()
    app.state.redis = fakeredis.FakeRedis(decode_responses=False)
    app.state.semantic_enabled = True

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=True),
        base_url="http://testserver",
    ) as client:
        yield client

    await app.state.redis.aclose()
    del app.state.config
    del app.state.redis
    del app.state.semantic_enabled


_PAYLOAD = {
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
}

_SIMILAR_PAYLOAD = {
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "Tell me the capital city of France"}],
}


# ---------------------------------------------------------------------------
# Integration: semantic hit path
# ---------------------------------------------------------------------------


async def test_semantic_hit_returns_correct_header(sem_proxy_client: AsyncClient, monkeypatch):
    """After populating the cache, a semantically similar request must hit tier-2."""
    call_count = 0

    async def _mock_search(client, query_vec, namespace, top_k=5):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return []
        ns = keys.make_namespace(_PAYLOAD, auth_key="")
        rk = keys.make_exact_key(ns, _PAYLOAD)
        return [{"id": f"sem:{namespace}:abc", "response_key": rk, "score": 0.97}]

    monkeypatch.setattr(sem_mod, "search", _mock_search)

    first = await sem_proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
    assert first.status_code == 200
    assert first.headers.get("x-cache") is None

    second = await sem_proxy_client.post("/v1/chat/completions", json=_SIMILAR_PAYLOAD)
    assert second.status_code == 200
    assert second.headers.get("x-cache") == "hit-semantic"
    assert "x-cache-similarity" in second.headers
    assert float(second.headers["x-cache-similarity"]) == pytest.approx(0.97, abs=1e-4)


async def test_semantic_hit_preserves_content(sem_proxy_client: AsyncClient, monkeypatch):
    async def _mock_search(client, query_vec, namespace, top_k=5):
        ns = keys.make_namespace(_PAYLOAD, auth_key="")
        rk = keys.make_exact_key(ns, _PAYLOAD)
        blob = await exact.get(client, rk)
        if blob is None:
            return []
        return [{"id": f"sem:{namespace}:x", "response_key": rk, "score": 0.98}]

    monkeypatch.setattr(sem_mod, "search", _mock_search)

    await sem_proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
    hit = await sem_proxy_client.post("/v1/chat/completions", json=_SIMILAR_PAYLOAD)

    assert hit.json()["choices"][0]["message"]["content"] == "Hello from upstream!"


async def test_semantic_hit_rewrites_id(sem_proxy_client: AsyncClient, monkeypatch):
    async def _mock_search(client, query_vec, namespace, top_k=5):
        ns = keys.make_namespace(_PAYLOAD, auth_key="")
        rk = keys.make_exact_key(ns, _PAYLOAD)
        blob = await exact.get(client, rk)
        if blob is None:
            return []
        return [{"id": f"sem:{namespace}:x", "response_key": rk, "score": 0.96}]

    monkeypatch.setattr(sem_mod, "search", _mock_search)

    await sem_proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
    hit1 = await sem_proxy_client.post("/v1/chat/completions", json=_SIMILAR_PAYLOAD)
    hit2 = await sem_proxy_client.post("/v1/chat/completions", json=_SIMILAR_PAYLOAD)

    assert hit1.json()["id"] != "chatcmpl-upstream"
    assert hit2.json()["id"] != "chatcmpl-upstream"
    assert hit1.json()["id"] != hit2.json()["id"]


async def test_semantic_hit_streaming_replays_as_sse(sem_proxy_client: AsyncClient, monkeypatch):
    async def _mock_search(client, query_vec, namespace, top_k=5):
        ns = keys.make_namespace(_PAYLOAD, auth_key="")
        rk = keys.make_exact_key(ns, _PAYLOAD)
        blob = await exact.get(client, rk)
        if blob is None:
            return []
        return [{"id": f"sem:{namespace}:x", "response_key": rk, "score": 0.97}]

    monkeypatch.setattr(sem_mod, "search", _mock_search)

    await sem_proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
    resp = await sem_proxy_client.post(
        "/v1/chat/completions", json={**_SIMILAR_PAYLOAD, "stream": True}
    )
    assert resp.status_code == 200
    assert resp.headers.get("x-cache") == "hit-semantic"
    assert "text/event-stream" in resp.headers.get("content-type", "")
    assert b"[DONE]" in resp.content
    assert b"Hello from upstream!" in resp.content


# ---------------------------------------------------------------------------
# Integration: semantic miss path
# ---------------------------------------------------------------------------


async def test_semantic_miss_below_threshold_falls_through_to_upstream(
    sem_proxy_client: AsyncClient, monkeypatch
):
    async def _mock_search(client, query_vec, namespace, top_k=5):
        ns = keys.make_namespace(_PAYLOAD, auth_key="")
        rk = keys.make_exact_key(ns, _PAYLOAD)
        return [{"id": "sem:ns:abc", "response_key": rk, "score": 0.80}]

    monkeypatch.setattr(sem_mod, "search", _mock_search)

    await sem_proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
    resp = await sem_proxy_client.post("/v1/chat/completions", json=_SIMILAR_PAYLOAD)

    assert resp.headers.get("x-cache") != "hit-semantic"
    assert resp.headers.get("x-cache") != "hit-exact"


async def test_semantic_disabled_skips_lookup(sem_proxy_client: AsyncClient, monkeypatch):
    search_called = False

    async def _spy_search(*args, **kwargs):
        nonlocal search_called
        search_called = True
        return []

    monkeypatch.setattr(sem_mod, "search", _spy_search)
    app.state.semantic_enabled = False

    try:
        resp = await sem_proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
        assert resp.status_code == 200
        assert not search_called
    finally:
        app.state.semantic_enabled = True


# ---------------------------------------------------------------------------
# Integration: dangling vector cleanup
# ---------------------------------------------------------------------------


async def test_dangling_vector_treated_as_miss(sem_proxy_client: AsyncClient, monkeypatch):
    async def _mock_search(client, query_vec, namespace, top_k=5):
        return [{"id": "sem:ns:dangling", "response_key": "cache:exact:nonexistent", "score": 0.99}]

    monkeypatch.setattr(sem_mod, "search", _mock_search)

    resp = await sem_proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
    assert resp.status_code == 200
    assert resp.headers.get("x-cache") != "hit-semantic"


# ---------------------------------------------------------------------------
# Integration: write-back upserts to semantic index
# ---------------------------------------------------------------------------


async def test_write_back_calls_semantic_upsert(sem_proxy_client: AsyncClient, monkeypatch):
    upsert_calls: list[dict] = []
    original_upsert = sem_mod.upsert

    async def _spy_upsert(client, namespace, response_key, embedding, ttl):
        upsert_calls.append({"namespace": namespace, "response_key": response_key, "ttl": ttl})
        await original_upsert(client, namespace, response_key, embedding, ttl)

    monkeypatch.setattr(sem_mod, "upsert", _spy_upsert)
    monkeypatch.setattr(sem_mod, "search", AsyncMock(return_value=[]))

    await sem_proxy_client.post("/v1/chat/completions", json=_PAYLOAD)

    assert len(upsert_calls) == 1
    ns = keys.make_namespace(_PAYLOAD, auth_key="")
    rk = keys.make_exact_key(ns, _PAYLOAD)
    assert upsert_calls[0]["namespace"] == ns
    assert upsert_calls[0]["response_key"] == rk


async def test_write_back_streaming_calls_semantic_upsert(
    sem_proxy_client: AsyncClient, monkeypatch
):
    upsert_calls: list = []
    original_upsert = sem_mod.upsert

    async def _spy_upsert(client, namespace, response_key, embedding, ttl):
        upsert_calls.append(response_key)
        await original_upsert(client, namespace, response_key, embedding, ttl)

    monkeypatch.setattr(sem_mod, "upsert", _spy_upsert)
    monkeypatch.setattr(sem_mod, "search", AsyncMock(return_value=[]))

    await sem_proxy_client.post("/v1/chat/completions", json={**_PAYLOAD, "stream": True})

    assert len(upsert_calls) == 1


async def test_write_back_skips_upsert_when_semantic_disabled(
    sem_proxy_client: AsyncClient, monkeypatch
):
    upsert_calls: list = []

    async def _spy_upsert(*args, **kwargs):
        upsert_calls.append(True)

    monkeypatch.setattr(sem_mod, "upsert", _spy_upsert)
    monkeypatch.setattr(sem_mod, "search", AsyncMock(return_value=[]))
    app.state.semantic_enabled = False

    try:
        await sem_proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
        assert upsert_calls == []
    finally:
        app.state.semantic_enabled = True


# ---------------------------------------------------------------------------
# Integration: async_embed failure is handled gracefully
# ---------------------------------------------------------------------------


async def test_embedding_api_failure_falls_through_to_upstream(
    sem_proxy_client: AsyncClient, monkeypatch
):
    """If the embedding API call fails, the request must still reach the upstream."""
    monkeypatch.setattr(
        sem_mod,
        "async_embed",
        AsyncMock(side_effect=httpx.HTTPStatusError("401", request=MagicMock(), response=MagicMock())),
    )

    resp = await sem_proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
    assert resp.status_code == 200
    assert resp.headers.get("x-cache") != "hit-semantic"
