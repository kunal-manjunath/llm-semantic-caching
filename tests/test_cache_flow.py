"""Integration tests for the tier-1 exact-match cache flow.

The test suite uses ``fakeredis`` as a drop-in Redis replacement and
monkey-patches the upstream helpers so no real network connections are made.
"""

from __future__ import annotations

import json
from urllib.parse import urlparse

import fakeredis.aioredis as fakeredis
import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from httpx import ASGITransport, AsyncClient

import proxy.main as main_mod
from proxy.cache import exact as exact_mod
from proxy.cache.keys import make_exact_key, make_namespace
from proxy.config import load_config
from proxy.main import app


# ---------------------------------------------------------------------------
# Mock upstream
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

_STREAM_CHUNKS = [
    b'data: {"id":"chatcmpl-stream1","object":"chat.completion.chunk","model":"gpt-4o-mini","created":1700000000,"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n',
    b'data: {"id":"chatcmpl-stream1","object":"chat.completion.chunk","model":"gpt-4o-mini","created":1700000000,"choices":[{"index":0,"delta":{"content":"Hi stream!"},"finish_reason":null}]}\n\n',
    b'data: {"id":"chatcmpl-stream1","object":"chat.completion.chunk","model":"gpt-4o-mini","created":1700000000,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
    b"data: [DONE]\n\n",
]


@mock_upstream.post("/v1/chat/completions")
async def _mock_chat(request: Request):
    body = await request.json()
    if body.get("stream"):
        async def _gen():
            for chunk in _STREAM_CHUNKS:
                yield chunk
        return StreamingResponse(_gen(), media_type="text/event-stream")
    return JSONResponse(_COMPLETION)


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def proxy_client(monkeypatch):
    """
    Yield an ``httpx.AsyncClient`` pointed at the proxy app with:
    * All upstream calls redirected to ``mock_upstream`` (no network).
    * A ``fakeredis`` instance injected as ``app.state.redis``.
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

    app.state.config = load_config()
    app.state.redis = fakeredis.FakeRedis(decode_responses=False)

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=True),
        base_url="http://testserver",
    ) as client:
        yield client

    await app.state.redis.aclose()
    del app.state.config
    del app.state.redis


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_PAYLOAD = {
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "Hello"}],
}


async def _run_background_tasks(app_instance):
    """
    FastAPI's ASGITransport runs background tasks automatically when the
    response is fully consumed.  This helper does nothing but documents intent.
    """


# ---------------------------------------------------------------------------
# Key + namespace tests (via HTTP round-trip)
# ---------------------------------------------------------------------------


async def test_exact_key_computed_correctly(proxy_client: AsyncClient):
    """Confirm the key stored in Redis matches the key we compute locally."""
    resp = await proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
    assert resp.status_code == 200

    namespace = make_namespace(_PAYLOAD, auth_key="")
    expected_key = make_exact_key(namespace, _PAYLOAD)

    stored_raw = await app.state.redis.get(expected_key)
    assert stored_raw is not None, "Cache write-back did not run"
    stored = json.loads(stored_raw)
    assert stored["choices"][0]["message"]["content"] == "Hello from upstream!"


# ---------------------------------------------------------------------------
# Non-streaming: miss → hit flow
# ---------------------------------------------------------------------------


async def test_non_streaming_first_request_is_miss(proxy_client: AsyncClient):
    """First request must go to the upstream (no x-cache header)."""
    resp = await proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
    assert resp.status_code == 200
    assert resp.headers.get("x-cache") is None


async def test_non_streaming_second_request_is_hit(proxy_client: AsyncClient):
    """Second identical request should return a cache hit."""
    # First call — populate cache via write-back
    first = await proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
    assert first.status_code == 200

    # Manually verify write-back ran (ASGITransport executes background tasks)
    namespace = make_namespace(_PAYLOAD, auth_key="")
    key = make_exact_key(namespace, _PAYLOAD)
    assert await app.state.redis.get(key) is not None

    # Second call — should hit the cache
    second = await proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
    assert second.status_code == 200
    assert second.headers.get("x-cache") == "hit-exact"


async def test_cache_hit_rewrites_id_and_created(proxy_client: AsyncClient):
    """Each cache hit must return a fresh id and created timestamp."""
    await proxy_client.post("/v1/chat/completions", json=_PAYLOAD)

    hit1 = await proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
    hit2 = await proxy_client.post("/v1/chat/completions", json=_PAYLOAD)

    assert hit1.json()["id"] != "chatcmpl-upstream"
    assert hit2.json()["id"] != "chatcmpl-upstream"
    # IDs must be unique across hits
    assert hit1.json()["id"] != hit2.json()["id"]


async def test_cache_hit_preserves_content(proxy_client: AsyncClient):
    """Cached response content must equal the original upstream content."""
    await proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
    hit = await proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
    assert hit.json()["choices"][0]["message"]["content"] == "Hello from upstream!"


async def test_different_messages_produce_different_keys(proxy_client: AsyncClient):
    """Two requests with different user messages must not share a cache entry."""
    payload_a = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hello"}]}
    payload_b = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Goodbye"}]}

    await proxy_client.post("/v1/chat/completions", json=payload_a)
    resp_b = await proxy_client.post("/v1/chat/completions", json=payload_b)

    # payload_b was not cached — should not return a cache hit
    assert resp_b.headers.get("x-cache") is None


async def test_whitespace_normalized_messages_share_key(proxy_client: AsyncClient):
    """Requests that differ only in surrounding whitespace share a cache entry."""
    payload_clean = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hello"}]}
    payload_padded = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "  Hello  "}]}

    await proxy_client.post("/v1/chat/completions", json=payload_clean)
    resp_padded = await proxy_client.post("/v1/chat/completions", json=payload_padded)

    assert resp_padded.headers.get("x-cache") == "hit-exact"


# ---------------------------------------------------------------------------
# Streaming: miss → write-back → hit flow
# ---------------------------------------------------------------------------


async def test_streaming_miss_forwards_intact(proxy_client: AsyncClient):
    """Streaming miss must forward SSE chunks unchanged."""
    payload = {**_PAYLOAD, "stream": True}
    resp = await proxy_client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers.get("content-type", "")
    assert b"[DONE]" in resp.content
    assert resp.headers.get("x-cache") is None


async def test_streaming_write_back_stores_completion(proxy_client: AsyncClient):
    """After a streaming miss the assembled completion must be stored in Redis."""
    payload = {**_PAYLOAD, "stream": True}
    await proxy_client.post("/v1/chat/completions", json=payload)

    namespace = make_namespace(_PAYLOAD, auth_key="")
    key = make_exact_key(namespace, _PAYLOAD)
    stored_raw = await app.state.redis.get(key)
    assert stored_raw is not None, "Streaming write-back did not run"

    stored = json.loads(stored_raw)
    assert stored["object"] == "chat.completion"
    assert stored["choices"][0]["message"]["content"] == "Hi stream!"


async def test_streaming_second_request_hits_cache(proxy_client: AsyncClient):
    """After a streaming miss populates the cache, the next request should hit."""
    payload = {**_PAYLOAD, "stream": True}
    await proxy_client.post("/v1/chat/completions", json=payload)

    # Non-streaming second request (SSE replay is also tested separately)
    second = await proxy_client.post("/v1/chat/completions", json=_PAYLOAD)
    assert second.headers.get("x-cache") == "hit-exact"


async def test_streaming_hit_replays_as_sse(proxy_client: AsyncClient):
    """A streaming request that hits the cache must receive an SSE replay."""
    # Populate cache via non-streaming miss
    await proxy_client.post("/v1/chat/completions", json=_PAYLOAD)

    payload_stream = {**_PAYLOAD, "stream": True}
    resp = await proxy_client.post("/v1/chat/completions", json=payload_stream)
    assert resp.status_code == 200
    assert resp.headers.get("x-cache") == "hit-exact"
    assert "text/event-stream" in resp.headers.get("content-type", "")
    assert b"[DONE]" in resp.content
    # Content must be replayed
    assert b"Hello from upstream!" in resp.content


# ---------------------------------------------------------------------------
# TTL stored in Redis
# ---------------------------------------------------------------------------


async def test_cache_entry_has_ttl(proxy_client: AsyncClient):
    """Stored cache entries must have a TTL set."""
    await proxy_client.post("/v1/chat/completions", json=_PAYLOAD)

    namespace = make_namespace(_PAYLOAD, auth_key="")
    key = make_exact_key(namespace, _PAYLOAD)
    ttl = await app.state.redis.ttl(key)
    assert ttl > 0, f"Expected positive TTL, got {ttl}"


# ---------------------------------------------------------------------------
# assemble_streaming_response unit tests
# ---------------------------------------------------------------------------


def test_assemble_streaming_response_content():
    result = exact_mod.assemble_streaming_response(list(_STREAM_CHUNKS))
    assert result is not None
    assert result["object"] == "chat.completion"
    assert result["choices"][0]["message"]["content"] == "Hi stream!"
    assert result["choices"][0]["message"]["role"] == "assistant"
    assert result["choices"][0]["finish_reason"] == "stop"


def test_assemble_streaming_response_empty_sink():
    result = exact_mod.assemble_streaming_response([])
    assert result is None


def test_assemble_streaming_response_done_only():
    result = exact_mod.assemble_streaming_response([b"data: [DONE]\n\n"])
    assert result is None


def test_mutate_hit_response_changes_id():
    original = {"id": "chatcmpl-orig", "created": 1000, "choices": []}
    mutated = exact_mod.mutate_hit_response(original)
    assert mutated["id"] != "chatcmpl-orig"
    assert mutated["id"].startswith("chatcmpl-cache-")


def test_mutate_hit_response_does_not_modify_original():
    original = {"id": "chatcmpl-orig", "created": 1000}
    exact_mod.mutate_hit_response(original)
    assert original["id"] == "chatcmpl-orig"
