"""Tier-2 semantic cache: upstream /v1/embeddings API + Redis Stack HNSW index.

Embeddings are produced by calling the same upstream that the proxy already
talks to (e.g. OpenAI, Groq, a local Ollama server).  No local model or ONNX
runtime is required — the caller's auth credentials are forwarded as-is.

Public API
----------
* ``messages_to_text``         — extract user/assistant text from a messages list.
* ``_normalize_floats_to_bytes`` — L2-normalise + pack as float32 bytes (pure, testable).
* ``async_embed``              — call /v1/embeddings and return a normalised vector.
* ``ensure_index``             — idempotent HNSW index creation on Redis Stack.
* ``search``                   — namespace-filtered KNN, returns scored hits.
* ``upsert``                   — store a vector entry with a TTL.
"""
from __future__ import annotations

import hashlib
import logging
import math
import struct

import httpx
from redis.asyncio import Redis
from redis.commands.search.field import TagField, VectorField
from redis.commands.search.indexDefinition import IndexDefinition, IndexType
from redis.commands.search.query import Query

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Index constants
# ---------------------------------------------------------------------------

INDEX_NAME = "sem_cache_idx"
_NS_FIELD = "ns"   # namespace TAG — scopes KNN to one (model, system-prompt, …) family
_RK_FIELD = "rk"   # response key — the tier-1 KV key that holds the cached blob
_VEC_FIELD = "vec"  # float32 embedding vector

# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------


def messages_to_text(messages: list[dict]) -> str:
    """Convert non-system messages to a single string for embedding.

    System messages are excluded — they are already captured in the namespace
    hash and must not drift the embedding away from the user's actual query.
    Multi-modal content arrays have their ``text`` blocks concatenated.
    """
    parts: list[str] = []
    for msg in messages:
        if msg.get("role") == "system":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            text = content.strip()
            if text:
                parts.append(text)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text", "").strip()
                    if text:
                        parts.append(text)
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Embedding via upstream API
# ---------------------------------------------------------------------------


def _normalize_floats_to_bytes(floats: list[float]) -> bytes:
    """L2-normalise *floats* and pack as little-endian float32 bytes.

    Normalising to unit length makes the inner product equal cosine similarity,
    which is required by Redis Stack's COSINE distance metric.
    """
    norm = math.sqrt(sum(x * x for x in floats))
    if norm > 0.0:
        floats = [x / norm for x in floats]
    return struct.pack(f"<{len(floats)}f", *floats)


async def async_embed(
    text: str,
    base_url: str,
    model: str,
    auth_header: str,
    timeout: float = 30.0,
) -> bytes:
    """Call ``POST /v1/embeddings`` on the upstream and return a normalised vector.

    The caller's ``Authorization`` header is forwarded verbatim so no separate
    API key configuration is needed.

    Raises ``httpx.HTTPStatusError`` or ``KeyError`` on failure — the
    caller in ``main.py`` catches these and treats the result as a miss.
    """
    url = base_url.rstrip("/") + "/v1/embeddings"
    headers = {
        "Authorization": auth_header,
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(url, json={"model": model, "input": text}, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    floats: list[float] = data["data"][0]["embedding"]
    return _normalize_floats_to_bytes(floats)


# ---------------------------------------------------------------------------
# Index lifecycle
# ---------------------------------------------------------------------------


async def ensure_index(client: Redis, dims: int = 1536) -> None:
    """Create the HNSW vector index on Redis Stack if it does not already exist.

    Requires the RediSearch module (present in the ``redis-stack-server`` image).
    Raises on error so the caller can disable semantic caching gracefully.
    """
    try:
        await client.ft(INDEX_NAME).info()
        logger.debug("Semantic index '%s' already exists", INDEX_NAME)
        return
    except Exception:
        pass  # index does not exist yet — create it below

    schema = (
        TagField(_NS_FIELD),
        TagField(_RK_FIELD),
        VectorField(
            _VEC_FIELD,
            "HNSW",
            {
                "TYPE": "FLOAT32",
                "DIM": dims,
                "DISTANCE_METRIC": "COSINE",
                "M": 16,
                "EF_CONSTRUCTION": 200,
            },
        ),
    )
    definition = IndexDefinition(prefix=["sem:"], index_type=IndexType.HASH)
    await client.ft(INDEX_NAME).create_index(schema, definition=definition)
    logger.info("Created RediSearch HNSW index '%s' (dims=%d)", INDEX_NAME, dims)


# ---------------------------------------------------------------------------
# KNN search
# ---------------------------------------------------------------------------


async def search(
    client: Redis,
    query_vec: bytes,
    namespace: str,
    top_k: int = 5,
) -> list[dict]:
    """Run a namespace-filtered KNN search and return scored hits.

    Results are ordered by cosine similarity, highest first.  Each hit dict:

    * ``id``           — Redis hash key of the vector entry (``sem:…``).
    * ``response_key`` — tier-1 KV key; pass to ``exact.get`` to fetch the blob.
    * ``score``        — cosine similarity in ``[0.0, 1.0]``.

    Returns an empty list on any error — callers treat this as a miss.
    """
    knn_q = (
        f"(@{_NS_FIELD}:{{{namespace}}})"
        f"=>[KNN {top_k} @{_VEC_FIELD} $vec AS _dist]"
    )
    q = (
        Query(knn_q)
        .sort_by("_dist")
        .return_fields(_RK_FIELD, "_dist")
        .dialect(2)
        .paging(0, top_k)
    )
    try:
        results = await client.ft(INDEX_NAME).search(q, query_params={"vec": query_vec})
    except Exception as exc:
        logger.warning("Semantic search error: %s", exc)
        return []

    hits: list[dict] = []
    for doc in results.docs:
        raw_dist = float(getattr(doc, "_dist", 1.0))
        # COSINE distance = 1 − cosine_similarity; invert to get similarity
        similarity = max(0.0, 1.0 - raw_dist)
        rk = getattr(doc, _RK_FIELD, None)
        if rk:
            hits.append({"id": doc.id, "response_key": rk, "score": similarity})
    return hits


# ---------------------------------------------------------------------------
# Upsert
# ---------------------------------------------------------------------------


async def upsert(
    client: Redis,
    namespace: str,
    response_key: str,
    embedding: bytes,
    ttl: int,
) -> None:
    """Store *embedding* in the HNSW index, linked to *response_key*.

    The Redis key is deterministic (derived from *response_key*) so repeated
    write-backs for the same request overwrite the existing entry rather than
    creating duplicates.
    """
    digest = hashlib.sha256(response_key.encode()).hexdigest()[:16]
    sem_key = f"sem:{namespace}:{digest}"
    await client.hset(sem_key, mapping={
        _NS_FIELD: namespace,
        _RK_FIELD: response_key,
        _VEC_FIELD: embedding,
    })
    await client.expire(sem_key, ttl)
    logger.debug("Semantic upsert: %s → %s", sem_key, response_key)
