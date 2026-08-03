"""httpx-based upstream forwarding: streaming and non-streaming helpers."""

from __future__ import annotations

import httpx

# Headers that must not be forwarded to the upstream — they are connection-
# scoped or managed by httpx itself.
_HOP_BY_HOP: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        # httpx sets these from the request body / URL
        "host",
        "content-length",
        # Stripping this lets httpx manage encoding negotiation with the upstream
        # independently.  When Accept-Encoding is forwarded explicitly, httpx
        # skips auto-decompression and returns raw compressed bytes, which breaks
        # json.loads in the cache write-back path.
        "accept-encoding",
    }
)


def forward_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return a copy of *headers* with hop-by-hop entries removed."""
    return {k: v for k, v in headers.items() if k.lower() not in _HOP_BY_HOP}


async def open_stream(
    base_url: str,
    path: str,
    body: dict,
    headers: dict[str, str],
    timeout: float,
) -> tuple[httpx.AsyncClient, httpx.Response]:
    """
    Open a streaming POST to *base_url + path* and return *(client, response)*.

    The caller is responsible for the full lifecycle: check ``response.status_code``,
    iterate ``response.aiter_bytes()``, then call ``response.aclose()`` and
    ``client.aclose()``.  This split ownership is intentional — FastAPI's
    ``StreamingResponse`` consumes the body lazily after the route handler returns,
    so neither object can be closed inside a context-manager that lives only in the
    handler.
    """
    url = base_url.rstrip("/") + path
    client = httpx.AsyncClient(timeout=timeout)
    try:
        req = client.build_request("POST", url, json=body, headers=headers)
        resp = await client.send(req, stream=True)
        return client, resp
    except Exception:
        await client.aclose()
        raise


async def fetch(
    base_url: str,
    path: str,
    body: dict,
    headers: dict[str, str],
    timeout: float,
) -> httpx.Response:
    """
    POST to *base_url + path*, read the full response, and return it.

    The ``httpx.AsyncClient`` is closed before returning; the caller only needs
    to inspect ``response.status_code``, ``response.content``, and
    ``response.headers``.
    """
    url = base_url.rstrip("/") + path
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(url, json=body, headers=headers)
        # Force the body to be read while the client is still open.
        _ = resp.content
        return resp


async def proxy_request(
    method: str,
    url: str,
    headers: dict[str, str],
    content: bytes | None,
    timeout: float,
) -> httpx.Response:
    """
    Forward an arbitrary HTTP request and return the full response.

    Used by the generic ``/v1/{path}`` passthrough for endpoints that are not
    ``/v1/chat/completions``.
    """
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.request(
            method=method,
            url=url,
            headers=headers,
            content=content,
        )
        _ = resp.content
        return resp
