"""FastAPI application entry point for the LLM semantic caching proxy."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

# Configure the root logger before uvicorn touches anything.
# uvicorn's dictConfig sets disable_existing_loggers=False and never
# reconfigures the root logger, so this handler survives startup.
# proxy.* loggers propagate here; uvicorn.* loggers have propagate=False
# so they won't produce duplicates.
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(name)s: %(message)s",
)

from fastapi import BackgroundTasks, FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.asyncio import Redis

from proxy import metrics as prom
from proxy import stats as stats_mod
from proxy.admin import router as admin_router
from proxy.cache import exact, keys, semantic
from proxy.cache.policy import PolicyDecision, check_policy, compile_patterns
from proxy.config import Config, load_config
from proxy.sse import replay_as_sse
from proxy.upstream import fetch, forward_headers, open_stream, proxy_request

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan — start/stop Redis + semantic-cache setup
# ---------------------------------------------------------------------------


async def _gauge_refresh_loop(redis_client: Redis, interval: int = 30) -> None:
    """Periodically refresh Prometheus gauges for cache size and Redis evictions."""
    while True:
        await asyncio.sleep(interval)
        await prom.update_cache_size_gauges(redis_client)


@asynccontextmanager
async def lifespan(application: FastAPI):
    cfg: Config = load_config()
    application.state.config = cfg
    application.state.semantic_enabled = False
    prom.set_similarity_threshold(cfg.cache.similarity_threshold)

    redis_client: Redis | None = None
    try:
        redis_client = Redis.from_url(cfg.redis.url, decode_responses=False)
        await redis_client.ping()
        application.state.redis = redis_client
        logger.info("Redis connected: %s", cfg.redis.url)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Redis unavailable (%s) — caching disabled", exc)
        application.state.redis = None

    if redis_client is not None:
        try:
            await semantic.ensure_index(redis_client, cfg.embedding.dimensions)
            application.state.semantic_enabled = True
            logger.info(
                "Semantic cache ready (embedding model=%s, dims=%d)",
                cfg.embedding.model,
                cfg.embedding.dimensions,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Semantic cache disabled: %s", exc)

    gauge_task: asyncio.Task | None = None
    if redis_client is not None:
        gauge_task = asyncio.create_task(_gauge_refresh_loop(redis_client))

    yield

    if gauge_task is not None:
        gauge_task.cancel()
        try:
            await gauge_task
        except asyncio.CancelledError:
            pass

    if redis_client is not None:
        await redis_client.aclose()


app = FastAPI(title="LLM Semantic Caching Proxy", lifespan=lifespan)
app.include_router(admin_router)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_auth_key(request: Request) -> str:
    """Return the raw Authorization header value, or an empty string."""
    return request.headers.get("authorization", "")


def _redis(request: Request) -> Redis | None:
    """Return the Redis client stored on app state, or None if unavailable."""
    return getattr(request.app.state, "redis", None)


def _semantic_enabled(request: Request) -> bool:
    return getattr(request.app.state, "semantic_enabled", False)


def _compute_dollars(cfg: Config, model: str, usage: dict) -> float:
    """Estimate the USD cost of *usage* tokens for *model*.

    Uses the same prefix-match pricing logic as ``stats.get_stats`` so versioned
    model names (e.g. ``gpt-4o-mini-2024-07-18``) resolve to the right entry.
    Returns 0.0 when the model is not in the pricing table.
    """
    pricing = cfg.pricing
    if model in pricing:
        rates = pricing[model]
    else:
        best_key = max(
            (k for k in pricing if model.startswith(k)),
            key=len,
            default=None,
        )
        rates = pricing[best_key] if best_key else {}

    input_price: float = float(rates.get("input", 0))
    output_price: float = float(rates.get("output", 0))
    prompt = int(usage.get("prompt_tokens", 0))
    completion = int(usage.get("completion_tokens", 0))
    return (prompt * input_price + completion * output_price) / 1_000_000


def _ensure_stream_usage(body: dict) -> dict:
    """Return a body copy with ``stream_options.include_usage`` set for spend tracking.

    OpenAI-compatible streaming APIs omit the usage block unless this flag is set.
    Without it, streaming misses/bypasses cannot contribute to dollars-spent.
    """
    out = dict(body)
    stream_options = dict(out.get("stream_options") or {})
    stream_options["include_usage"] = True
    out["stream_options"] = stream_options
    return out


def _record_spend_from_completion(cfg: Config, completion: dict, reason: str, model_fallback: str) -> None:
    """Record estimated upstream spend from a completed chat-completion dict."""
    usage = completion.get("usage") or {}
    if not usage:
        return
    model_name = str(completion.get("model") or model_fallback or "unknown")
    prom.record_dollars_spent(model_name, _compute_dollars(cfg, model_name, usage), reason)


def _record_spend_from_response_bytes(
    cfg: Config, content: bytes, reason: str, model_fallback: str
) -> None:
    """Parse a non-streaming upstream JSON body and record spend (sync helper)."""
    try:
        completion = json.loads(content)
    except (json.JSONDecodeError, TypeError, ValueError):
        return
    if isinstance(completion, dict):
        _record_spend_from_completion(cfg, completion, reason, model_fallback)


def _record_spend_from_stream_sink(
    cfg: Config, sink: list[bytes], reason: str, model_fallback: str
) -> None:
    """Assemble a streaming sink and record spend (sync helper for BackgroundTasks)."""
    completion = exact.assemble_streaming_response(sink)
    if completion is not None:
        _record_spend_from_completion(cfg, completion, reason, model_fallback)


# ---------------------------------------------------------------------------
# Write-back helpers (run as background tasks after the response is sent)
# ---------------------------------------------------------------------------


async def _write_back_non_streaming(
    redis_client: Redis,
    exact_key: str,
    response_bytes: bytes,
    ttl: int,
    namespace: str | None = None,
    embedding: bytes | None = None,
) -> None:
    """Parse *response_bytes* as JSON and write to the tier-1 KV cache.

    If *namespace* and *embedding* are provided, also upserts to the tier-2
    semantic index so future similar prompts can be served from cache.
    """
    try:
        completion = json.loads(response_bytes)
        await exact.set(redis_client, exact_key, completion, ttl)
        logger.debug("Exact cache write-back: %s", exact_key)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Exact cache write-back failed: %s", exc)
        return

    if namespace:
        await stats_mod.track_namespace_key(redis_client, namespace, exact_key, ttl)

    if namespace and embedding:
        try:
            await semantic.upsert(redis_client, namespace, exact_key, embedding, ttl)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Semantic upsert failed: %s", exc)


async def _write_back_streaming(
    redis_client: Redis,
    exact_key: str,
    sink: list[bytes],
    ttl: int,
    namespace: str | None = None,
    embedding: bytes | None = None,
) -> None:
    """Assemble the full completion from SSE *sink* and write to the tier-1 KV cache.

    Semantic upsert is performed when *namespace* and *embedding* are provided.
    """
    try:
        completion = exact.assemble_streaming_response(sink)
        if completion is not None:
            await exact.set(redis_client, exact_key, completion, ttl)
            logger.debug("Exact cache write-back (streaming): %s", exact_key)
        else:
            return
    except Exception as exc:  # noqa: BLE001
        logger.warning("Exact cache write-back (streaming) failed: %s", exc)
        return

    if namespace:
        await stats_mod.track_namespace_key(redis_client, namespace, exact_key, ttl)

    if namespace and embedding:
        try:
            await semantic.upsert(redis_client, namespace, exact_key, embedding, ttl)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Semantic upsert (streaming) failed: %s", exc)


async def _delete_dangling_vector(redis_client: Redis, vector_key: str) -> None:
    """Remove a semantic index entry whose tier-1 blob has already expired."""
    try:
        await redis_client.delete(vector_key)
        logger.debug("Deleted dangling vector: %s", vector_key)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to delete dangling vector %s: %s", vector_key, exc)


# ---------------------------------------------------------------------------
# /v1/chat/completions — main proxy endpoint
# ---------------------------------------------------------------------------


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/metrics", include_in_schema=False)
async def prometheus_metrics() -> Response:
    """Prometheus scrape endpoint — exposes all llm_cache_* metrics."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    background_tasks: BackgroundTasks,
) -> Response:
    """
    Proxy ``/v1/chat/completions`` with a two-tier cache in front.

    Tier-1 (exact)
    --------------
    1. Compute namespace + exact key from the normalized request body.
    2. On hit, rewrite ``id``/``created``, set ``x-cache: hit-exact``, return.

    Tier-2 (semantic)
    -----------------
    3. Embed the non-system messages and run a namespace-filtered HNSW KNN
       search.  The best hit above ``similarity_threshold`` wins.
    4. Verify the tier-1 blob is still alive (not TTL-expired).  If it is, set
       ``x-cache: hit-semantic`` + ``x-cache-similarity`` and return.
    5. Expired blobs are lazily deleted (dangling-vector cleanup).

    Miss path
    ---------
    6. Forward the request upstream (streaming or non-streaming).
    7. A background task writes the response to tier-1 KV and upserts the
       embedding to the tier-2 index.
    """
    t0 = time.monotonic()
    cfg: Config = request.app.state.config
    body: dict = await request.json()
    model: str = str(body.get("model") or "unknown")
    up_headers = forward_headers(dict(request.headers))
    streaming: bool = bool(body.get("stream", False))
    redis_client = _redis(request)
    sem_enabled = _semantic_enabled(request)

    if redis_client is not None:
        background_tasks.add_task(stats_mod.record_request, redis_client)

    # ------------------------------------------------------------------
    # Policy check — bypass rules evaluated before any cache interaction
    # ------------------------------------------------------------------
    _volatile_compiled = (
        compile_patterns(list(cfg.cache.volatile_patterns))
        if cfg.cache.volatile_patterns
        else None  # None → policy module uses its built-in defaults
    )
    policy: PolicyDecision = check_policy(
        body,
        dict(request.headers),
        max_temperature=cfg.cache.max_temperature,
        volatile_patterns=_volatile_compiled,
    )
    if not policy.cacheable:
        logger.info("Cache bypass: %s", policy.reason)
        if redis_client is not None:
            background_tasks.add_task(stats_mod.record_bypass, redis_client)
        # Jump straight to upstream; result is not stored.
        up_body = _ensure_stream_usage(body) if streaming else body
        if streaming:
            client, up_resp = await open_stream(
                cfg.upstream.base_url,
                "/v1/chat/completions",
                up_body,
                up_headers,
                cfg.upstream.timeout_seconds,
            )
            if up_resp.status_code >= 400:
                await up_resp.aread()
                error_content = up_resp.content
                error_status = up_resp.status_code
                error_ct = up_resp.headers.get("content-type", "application/json")
                await up_resp.aclose()
                await client.aclose()
                return Response(
                    content=error_content,
                    status_code=error_status,
                    media_type=error_ct,
                )

            bypass_sink: list[bytes] = []

            async def _bypass_stream_gen() -> AsyncGenerator[bytes, None]:
                try:
                    async for chunk in up_resp.aiter_bytes():
                        if chunk:
                            bypass_sink.append(chunk)
                            yield chunk
                finally:
                    await up_resp.aclose()
                    await client.aclose()

            prom.record_request(model, "bypass", time.monotonic() - t0)
            background_tasks.add_task(
                _record_spend_from_stream_sink, cfg, bypass_sink, "bypass", model
            )
            return StreamingResponse(
                _bypass_stream_gen(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "x-cache": "bypass",
                    "x-cache-bypass-reason": policy.reason or "",
                },
            )

        bypass_resp = await fetch(
            cfg.upstream.base_url,
            "/v1/chat/completions",
            body,
            up_headers,
            cfg.upstream.timeout_seconds,
        )
        prom.record_request(model, "bypass", time.monotonic() - t0)
        if bypass_resp.status_code == 200:
            background_tasks.add_task(
                _record_spend_from_response_bytes,
                cfg,
                bypass_resp.content,
                "bypass",
                model,
            )
        return Response(
            content=bypass_resp.content,
            status_code=bypass_resp.status_code,
            media_type=bypass_resp.headers.get("content-type", "application/json"),
            headers={
                "x-cache": "bypass",
                "x-cache-bypass-reason": policy.reason or "",
            },
        )

    # ------------------------------------------------------------------
    # Tier-1 exact cache lookup
    # ------------------------------------------------------------------
    namespace: str | None = None
    exact_key: str | None = None
    cached: dict | None = None

    if redis_client is not None:
        try:
            auth_key = _extract_auth_key(request)
            namespace = keys.make_namespace(body, auth_key)
            exact_key = keys.make_exact_key(namespace, body)
            cached = await exact.get(redis_client, exact_key)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Exact cache lookup error: %s", exc)

    if cached is not None:
        background_tasks.add_task(stats_mod.record_exact_hit, redis_client, cached)
        _hit_model = str(cached.get("model") or model)
        _hit_usage = cached.get("usage") or {}
        prom.record_request(_hit_model, "hit_exact", time.monotonic() - t0)
        prom.record_tokens_saved(
            _hit_model,
            int(_hit_usage.get("prompt_tokens", 0)),
            int(_hit_usage.get("completion_tokens", 0)),
        )
        prom.record_dollars_saved(_hit_model, _compute_dollars(cfg, _hit_model, _hit_usage))
        hit_response = exact.mutate_hit_response(cached)
        cache_headers = {"x-cache": "hit-exact", "x-cache-key": exact_key or ""}
        if streaming:
            return StreamingResponse(
                replay_as_sse(hit_response),
                media_type="text/event-stream",
                headers={**cache_headers, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return Response(
            content=json.dumps(hit_response).encode(),
            status_code=200,
            media_type="application/json",
            headers=cache_headers,
        )

    # ------------------------------------------------------------------
    # Tier-2 semantic cache lookup
    # ------------------------------------------------------------------
    embedding: bytes | None = None

    if redis_client is not None and sem_enabled and namespace is not None:
        try:
            query_text = semantic.messages_to_text(body.get("messages", []))
            if query_text:
                embedding = await semantic.async_embed(
                    query_text,
                    cfg.upstream.base_url,
                    cfg.embedding.model,
                    _extract_auth_key(request),
                    cfg.upstream.timeout_seconds,
                )
                hits = await semantic.search(redis_client, embedding, namespace)
                if not hits:
                    logger.info("Semantic search: no candidates found in index")
                for hit in hits:
                    if hit["score"] < cfg.cache.similarity_threshold:
                        logger.info(
                            "Semantic miss: best score=%.4f is below threshold=%.4f",
                            hit["score"],
                            cfg.cache.similarity_threshold,
                        )
                        prom.record_similarity(hit["score"], "near_miss")
                        break  # results are sorted best-first; remaining are all worse
                    blob = await exact.get(redis_client, hit["response_key"])
                    if blob is not None:
                        logger.info(
                            "Semantic hit: score=%.4f (threshold=%.4f)",
                            hit["score"],
                            cfg.cache.similarity_threshold,
                        )
                        background_tasks.add_task(stats_mod.record_semantic_hit, redis_client, blob)
                        _sem_model = str(blob.get("model") or model)
                        _sem_usage = blob.get("usage") or {}
                        prom.record_request(_sem_model, "hit_semantic", time.monotonic() - t0)
                        prom.record_similarity(hit["score"], "hit")
                        prom.record_tokens_saved(
                            _sem_model,
                            int(_sem_usage.get("prompt_tokens", 0)),
                            int(_sem_usage.get("completion_tokens", 0)),
                        )
                        prom.record_dollars_saved(
                            _sem_model, _compute_dollars(cfg, _sem_model, _sem_usage)
                        )
                        hit_response = exact.mutate_hit_response(blob)
                        cache_headers = {
                            "x-cache": "hit-semantic",
                            "x-cache-similarity": f"{hit['score']:.4f}",
                            "x-cache-key": hit["response_key"],
                        }
                        if streaming:
                            return StreamingResponse(
                                replay_as_sse(hit_response),
                                media_type="text/event-stream",
                                headers={
                                    **cache_headers,
                                    "Cache-Control": "no-cache",
                                    "X-Accel-Buffering": "no",
                                },
                            )
                        return Response(
                            content=json.dumps(hit_response).encode(),
                            status_code=200,
                            media_type="application/json",
                            headers=cache_headers,
                        )
                    # Blob has expired but the vector entry still exists — clean it up.
                    background_tasks.add_task(_delete_dangling_vector, redis_client, hit["id"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Semantic cache lookup error: %s", exc)

    # ------------------------------------------------------------------
    # Cache miss — forward to upstream
    # ------------------------------------------------------------------

    if redis_client is not None:
        background_tasks.add_task(stats_mod.record_miss, redis_client)

    if streaming:
        miss_body = _ensure_stream_usage(body)
        client, up_resp = await open_stream(
            cfg.upstream.base_url,
            "/v1/chat/completions",
            miss_body,
            up_headers,
            cfg.upstream.timeout_seconds,
        )

        if up_resp.status_code >= 400:
            await up_resp.aread()
            error_content = up_resp.content
            error_status = up_resp.status_code
            error_ct = up_resp.headers.get("content-type", "application/json")
            await up_resp.aclose()
            await client.aclose()
            return Response(
                content=error_content,
                status_code=error_status,
                media_type=error_ct,
            )

        # Record miss latency after upstream headers are received (time-to-first-byte).
        prom.record_request(model, "miss", time.monotonic() - t0)

        sink: list[bytes] = []

        async def _stream_gen() -> AsyncGenerator[bytes, None]:
            try:
                async for chunk in up_resp.aiter_bytes():
                    if chunk:
                        sink.append(chunk)
                        yield chunk
            finally:
                await up_resp.aclose()
                await client.aclose()

        background_tasks.add_task(
            _record_spend_from_stream_sink, cfg, sink, "miss", model
        )
        if redis_client is not None and exact_key is not None:
            background_tasks.add_task(
                _write_back_streaming,
                redis_client,
                exact_key,
                sink,
                cfg.cache.ttl_seconds,
                namespace,
                embedding,
            )

        return StreamingResponse(
            _stream_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ---- non-streaming miss ----
    up_resp = await fetch(
        cfg.upstream.base_url,
        "/v1/chat/completions",
        body,
        up_headers,
        cfg.upstream.timeout_seconds,
    )

    # Record miss latency after the full upstream response is received.
    prom.record_request(model, "miss", time.monotonic() - t0)

    if up_resp.status_code == 200:
        background_tasks.add_task(
            _record_spend_from_response_bytes, cfg, up_resp.content, "miss", model
        )
    if up_resp.status_code == 200 and redis_client is not None and exact_key is not None:
        background_tasks.add_task(
            _write_back_non_streaming,
            redis_client,
            exact_key,
            up_resp.content,
            cfg.cache.ttl_seconds,
            namespace,
            embedding,
        )

    return Response(
        content=up_resp.content,
        status_code=up_resp.status_code,
        media_type=up_resp.headers.get("content-type", "application/json"),
    )


# ---------------------------------------------------------------------------
# Generic /v1/* passthrough (models, embeddings, …)
# ---------------------------------------------------------------------------


@app.api_route(
    "/v1/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
)
async def passthrough(request: Request, path: str) -> Response:
    """
    Forward any ``/v1/*`` request that is not specifically handled above to the
    upstream as-is.  The body is forwarded as raw bytes so we never mangle
    non-JSON content types.
    """
    cfg: Config = request.app.state.config
    up_headers = forward_headers(dict(request.headers))
    content = await request.body() or None
    url = cfg.upstream.base_url.rstrip("/") + "/v1/" + path

    up_resp = await proxy_request(
        method=request.method,
        url=url,
        headers=up_headers,
        content=content,
        timeout=cfg.upstream.timeout_seconds,
    )
    return Response(
        content=up_resp.content,
        status_code=up_resp.status_code,
        media_type=up_resp.headers.get("content-type"),
    )
