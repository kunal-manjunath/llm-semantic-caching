"""Integration tests for the passthrough proxy (no real API key needed).

A tiny ASGI mock upstream is defined in-process.  The three upstream-calling
functions imported into ``proxy.main`` (``open_stream``, ``fetch``,
``proxy_request``) are monkey-patched to use an ``httpx.ASGITransport`` that
routes all requests to the mock upstream, so no actual network connections are
made.
"""

from __future__ import annotations

from urllib.parse import urlparse

import httpx
import pytest_asyncio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from httpx import ASGITransport, AsyncClient

import proxy.main as main_mod
from proxy.config import load_config
from proxy.main import app


# ---------------------------------------------------------------------------
# Minimal mock upstream
# ---------------------------------------------------------------------------

mock_upstream = FastAPI()

_NON_STREAM_RESPONSE = {
    "id": "chatcmpl-mock",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from mock!"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}

_STREAM_CHUNKS = [
    b'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n',
    b'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}\n\n',
    b'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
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
    return JSONResponse(_NON_STREAM_RESPONSE)


@mock_upstream.get("/v1/models")
async def _mock_models():
    return JSONResponse({"object": "list", "data": [{"id": "gpt-4o-mini"}]})


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture
async def proxy_client(monkeypatch):
    """
    Yield an ``httpx.AsyncClient`` pointed at the proxy app.

    All upstream calls are redirected to ``mock_upstream`` via an
    ``ASGITransport``, so no real network is used.  Functions are patched on
    ``proxy.main`` (where they are imported) rather than on ``proxy.upstream``
    so the ``from … import`` binding in main is replaced.
    """
    monkeypatch.setenv("UPSTREAM_BASE_URL", "http://mock-upstream")

    transport = ASGITransport(app=mock_upstream)

    # --- patch open_stream ------------------------------------------------
    async def _mock_open_stream(base_url, path, body, headers, timeout):
        url = "http://mock-upstream" + path
        client = httpx.AsyncClient(transport=transport)
        req = client.build_request("POST", url, json=body, headers=headers)
        resp = await client.send(req, stream=True)
        return client, resp

    # --- patch fetch -------------------------------------------------------
    async def _mock_fetch(base_url, path, body, headers, timeout):
        url = "http://mock-upstream" + path
        async with httpx.AsyncClient(transport=transport) as client:
            resp = await client.post(url, json=body, headers=headers)
            _ = resp.content
            return resp

    # --- patch proxy_request -----------------------------------------------
    async def _mock_proxy_request(method, url, headers, content, timeout):
        path = urlparse(url).path
        mock_url = "http://mock-upstream" + path
        async with httpx.AsyncClient(transport=transport) as client:
            resp = await client.request(
                method=method, url=mock_url, headers=headers, content=content
            )
            _ = resp.content
            return resp

    monkeypatch.setattr(main_mod, "open_stream", _mock_open_stream)
    monkeypatch.setattr(main_mod, "fetch", _mock_fetch)
    monkeypatch.setattr(main_mod, "proxy_request", _mock_proxy_request)

    # ASGITransport does not run the lifespan, so seed the config directly.
    app.state.config = load_config()

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=True),
        base_url="http://testserver",
    ) as client:
        yield client

    del app.state.config


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

async def test_health(proxy_client: AsyncClient):
    resp = await proxy_client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_non_streaming_passthrough(proxy_client: AsyncClient):
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": False,
    }
    resp = await proxy_client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == "chatcmpl-mock"
    assert data["choices"][0]["message"]["content"] == "Hello from mock!"


async def test_streaming_passthrough(proxy_client: AsyncClient):
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": True,
    }
    resp = await proxy_client.post(
        "/v1/chat/completions",
        json=payload,
        headers={"Accept": "text/event-stream"},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers.get("content-type", "")

    raw = resp.text
    assert "chatcmpl-s1" in raw
    assert "Hello" in raw
    assert "[DONE]" in raw


async def test_streaming_chunks_are_forwarded_intact(proxy_client: AsyncClient):
    """Each SSE chunk from the upstream must arrive unchanged."""
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": True,
    }
    resp = await proxy_client.post("/v1/chat/completions", json=payload)
    body = resp.content
    for chunk in _STREAM_CHUNKS:
        assert chunk in body


async def test_generic_passthrough_models(proxy_client: AsyncClient):
    resp = await proxy_client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "list"
    assert any(m["id"] == "gpt-4o-mini" for m in data["data"])


async def test_x_cache_header_absent_on_passthrough(proxy_client: AsyncClient):
    """No x-cache header should appear — no cache layer is wired yet."""
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    resp = await proxy_client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    assert "x-cache" not in resp.headers
