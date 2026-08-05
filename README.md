# LLM Semantic Caching Proxy

An OpenAI-compatible reverse proxy that places a two-tier cache in front of any
OpenAI-compatible upstream (OpenAI, Groq, Azure OpenAI, Ollama, etc.).

```
Client app → FastAPI proxy → Tier 1: exact hash lookup
                           → Tier 2: semantic KNN search (HNSW)
                           → Upstream LLM API (on miss)
```

**Tier 1 — exact match.** Identical (normalised) requests return a cached
response in under 1 ms with zero upstream tokens consumed.

**Tier 2 — semantic match.** Near-duplicate or paraphrased prompts are matched
by cosine similarity of their embeddings. A hit above the configured threshold
serves the cached answer and still saves 100 % of upstream tokens.

Redis Stack serves as both the response KV store and the HNSW vector index. The
proxy is a single FastAPI process; no separate worker or message queue is needed.

---

## Table of contents

1. [Quickstart](#1-quickstart)
2. [Pointing your client at the proxy](#2-pointing-your-client-at-the-proxy)
3. [Smoke test](#3-smoke-test)
4. [Configuration reference](#4-configuration-reference)
5. [Response headers](#5-response-headers)
6. [Admin API](#6-admin-api)
7. [Observability (Prometheus & Grafana)](#7-observability-prometheus--grafana)
8. [Bypass rules (policy)](#8-bypass-rules-policy)
9. [Threshold tuning](#9-threshold-tuning)
10. [Development setup](#10-development-setup)
11. [Running tests](#11-running-tests)
12. [Architecture notes](#12-architecture-notes)

---

## 1. Quickstart

**Prerequisites:** Docker and Docker Compose v2.

```bash
git clone <repo-url> llm-caching-layer
cd llm-caching-layer

# (optional) set your upstream API key so the proxy can forward it
export OPENAI_API_KEY=sk-...

docker compose up --build
```

The proxy listens on **`http://localhost:8000`**. Redis Stack, Prometheus, and
Grafana start automatically. Redis and Prometheus data persist in Docker volumes.

| Service | URL |
|---|---|
| Proxy | http://localhost:8000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (admin / admin) |

Verify the proxy is up:

```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

Stop the stack (data is preserved in the volume):

```bash
docker compose down
```

Wipe data and start fresh:

```bash
docker compose down -v
```

### Using a different upstream

Pass `UPSTREAM_BASE_URL` to point the proxy at any OpenAI-compatible server:

```bash
# Groq
UPSTREAM_BASE_URL=https://api.groq.com docker compose up --build

# Local Ollama
UPSTREAM_BASE_URL=http://host.docker.internal:11434 docker compose up --build
```

---

## 2. Pointing your client at the proxy

Replace the `base_url` in your client with the proxy address. All standard
`/v1/*` endpoints are forwarded transparently; only `/v1/chat/completions` is
intercepted for caching.

**Python (openai SDK)**

```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-...",           # forwarded to the upstream as-is
    base_url="http://localhost:8000/v1",
)

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
print(response.choices[0].message.content)
# x-cache header will be "miss" on first call, "hit-exact" on the second
```

**curl**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'
```

---

## 3. Smoke test

Send the same prompt twice and observe the `x-cache` header:

```bash
PROMPT='{"model":"gpt-4o-mini","messages":[{"role":"user","content":"What is the capital of France?"}]}'
HEADERS='-H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json"'

# First call — cache miss, response stored
curl -si -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d "$PROMPT" | grep x-cache
# x-cache: miss  (or absent on first run)

# Second call — exact hit
curl -si -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d "$PROMPT" | grep x-cache
# x-cache: hit-exact

# Paraphrase — semantic hit (if similarity >= threshold)
curl -si -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Which city is the capital of France?"}]}' \
  | grep -E "x-cache|x-cache-similarity"
# x-cache: hit-semantic
# x-cache-similarity: 0.9812
```

Check the stats endpoint:

```bash
curl http://localhost:8000/admin/stats | python3 -m json.tool
```

---

## 4. Configuration reference

Configuration is loaded from `config.yaml` at startup. Every value can be
overridden with an environment variable without rebuilding the image.

### `upstream`

| Key | Env override | Default | Description |
|---|---|---|---|
| `base_url` | `UPSTREAM_BASE_URL` | `https://api.openai.com` | OpenAI-compatible upstream base URL. Do **not** include `/v1`. |
| `timeout_seconds` | `UPSTREAM_TIMEOUT_SECONDS` | `120` | Seconds before an upstream request is aborted. |

### `redis`

| Key | Env override | Default | Description |
|---|---|---|---|
| `url` | `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL. Must point to a Redis Stack instance (RediSearch module required for semantic caching). |

### `cache`

| Key | Env override | Default | Description |
|---|---|---|---|
| `ttl_seconds` | `CACHE_TTL_SECONDS` | `86400` | Time-to-live for cached responses (seconds). Semantic index entries share the same TTL. After expiry the entry is lazily cleaned up on the next semantic hit attempt. |
| `similarity_threshold` | `CACHE_SIMILARITY_THRESHOLD` | `0.95` | Minimum cosine similarity required for a semantic cache hit. Values in `[0.0, 1.0]`. See [Threshold tuning](#8-threshold-tuning). |
| `max_temperature` | `CACHE_MAX_TEMPERATURE` | `0.3` | Requests with `temperature` above this value bypass the cache entirely. |
| `volatile_patterns` | *(YAML only)* | `[]` | List of Python regex strings (case-insensitive) applied to user messages. A match forces a cache bypass. Leave empty to use the built-in defaults (today, yesterday, latest, ISO dates, month names, …). Provide your own list to replace — not extend — the defaults. |

### `embedding`

| Key | Env override | Default | Description |
|---|---|---|---|
| `model` | `EMBEDDING_MODEL` | `text-embedding-3-small` | Model name passed to `POST /v1/embeddings` on the upstream. Must be compatible with the configured upstream. |
| `dimensions` | *(YAML only)* | `1536` | Embedding vector dimensions. Must match the model. **Changing this requires dropping and recreating the Redis HNSW index** (`DELETE /admin/purge` or `docker compose down -v`). |

### `pricing`

A mapping of model name to per-million-token prices (USD). Used only for the
`dollars_saved` field in `/admin/stats`. Exact model names returned by the
upstream (e.g. `gpt-4o-mini-2024-07-18`) are resolved to the nearest base-name
prefix in this table automatically.

```yaml
pricing:
  gpt-4o:
    input: 2.50
    output: 10.00
  gpt-4o-mini:
    input: 0.15
    output: 0.60
```

### Example: custom `config.yaml`

```yaml
upstream:
  base_url: "https://api.groq.com"
  timeout_seconds: 30

redis:
  url: "redis://my-redis-host:6379/0"

cache:
  ttl_seconds: 3600          # 1-hour TTL
  similarity_threshold: 0.93 # slightly more permissive
  max_temperature: 0.5

embedding:
  model: "text-embedding-3-small"
  dimensions: 1536

pricing:
  llama-3.3-70b-versatile:
    input: 0.59
    output: 0.79
```

### Example: environment variable overrides (Docker Compose)

```yaml
# docker-compose.yml
services:
  proxy:
    environment:
      UPSTREAM_BASE_URL: "https://api.groq.com"
      CACHE_SIMILARITY_THRESHOLD: "0.93"
      CACHE_TTL_SECONDS: "3600"
      EMBEDDING_MODEL: "text-embedding-3-small"
```

---

## 5. Response headers

Every response from the proxy includes one of the following `x-cache` values:

| Header value | Meaning |
|---|---|
| `hit-exact` | Served from tier-1 exact-match cache. `x-cache-key` contains the Redis key. |
| `hit-semantic` | Served from tier-2 semantic cache. `x-cache-similarity` contains the cosine similarity score (0–1). `x-cache-key` contains the Redis key of the matched entry. |
| `bypass` | Request was not eligible for caching (see bypass rules). `x-cache-bypass-reason` contains the rule that triggered. |
| *(absent)* | Cache miss — response forwarded from the upstream and written to cache in the background. |

---

## 6. Admin API

The admin router is mounted at `/admin`. All endpoints require Redis to be
available; a `503` is returned otherwise.

### `GET /admin/stats`

Returns aggregated cache performance metrics.

```bash
curl http://localhost:8000/admin/stats
```

```json
{
  "total_requests": 42,
  "exact_hits": 18,
  "semantic_hits": 7,
  "total_hits": 25,
  "misses": 14,
  "bypasses": 3,
  "hit_rate": 0.6944,
  "tokens_saved": {
    "prompt": 15400,
    "completion": 8200,
    "total": 23600,
    "by_model": {
      "gpt-4o-mini": {"prompt": 15400, "completion": 8200}
    }
  },
  "dollars_saved": {
    "total": 0.007231,
    "by_model": {"gpt-4o-mini": 0.007231}
  }
}
```

`hit_rate` is computed over cacheable requests only (bypasses excluded).

### `DELETE /admin/purge`

Evict cache entries.

```bash
# Purge everything
curl -X DELETE http://localhost:8000/admin/purge

# Purge one namespace (model + system prompt + auth key family)
# The namespace hash is in the x-cache-key header of any prior response
curl -X DELETE "http://localhost:8000/admin/purge?namespace=<sha256>"
```

### `POST /admin/feedback`

Record a quality signal for a semantic hit. Useful for identifying
threshold-tuning opportunities.

```bash
curl -X POST http://localhost:8000/admin/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "cache_key": "<value of x-cache-key header>",
    "rating": -1,
    "comment": "Wrong answer — different question"
  }'
```

`rating` is `1` (correct hit), `-1` (bad hit), or `0` (neutral). The last 500
entries are stored in Redis.

### `GET /admin/feedback`

```bash
curl "http://localhost:8000/admin/feedback?limit=20"
```

---

## 7. Observability (Prometheus & Grafana)

The Compose stack scrapes the proxy’s Prometheus endpoint and ships a
provisioned Grafana dashboard.

| Piece | Detail |
|---|---|
| Scrape target | `GET http://localhost:8000/metrics` (`llm_cache_*` series) |
| Prometheus UI | http://localhost:9090 |
| Grafana | http://localhost:3000 — login `admin` / `admin` |
| Dashboard | **LLM Cache** (auto-provisioned from `grafana/dashboards/llm-cache.json`) |

Panels on the dashboard:

- **Actual spend vs actual savings** (hero) — upstream USD spent on misses/bypasses vs USD avoided on cache hits, plus would-have-spent and cost save rate
- Real-time hit rate (exact + semantic, excluding bypasses)
- Cost savings by model
- Latency comparison: cached vs uncached P50 / P95 / P99
- Cache capacity: exact/semantic entry counts and Redis expiry rate
- Similarity threshold vs hit rate over the past 7 days

Both spend and savings are **estimates** from response `usage` × the
`pricing` table in `config.yaml` (not provider invoices). Streaming upstream
calls set `stream_options.include_usage=true` so usage is present in the final
chunk.

Datasource and dashboard files live under `grafana/provisioning/` and
`grafana/dashboards/`; Grafana picks them up on startup. Change the admin
password via `GF_SECURITY_ADMIN_PASSWORD` if you expose the port beyond localhost.

---

## 8. Bypass rules (policy)

Requests are evaluated against the following rules **before** any cache
interaction. A match causes the request to be forwarded directly to the upstream
and **not stored** in the cache.

| Rule | Bypass reason header | When triggered |
|---|---|---|
| Explicit opt-out | `bypass_header` | Request includes `x-cache: bypass` header |
| Tool / function calls | `tool_call` | Request body contains `tools` or `functions` |
| Multi-turn conversation | `multi_turn` | More than one non-system message in `messages` |
| High temperature | `high_temperature` | `temperature` > `cache.max_temperature` (default 0.3) |
| Volatile content | `volatile_content` | User message matches a volatile-content pattern (today, latest, ISO dates, etc.) |

To force a bypass from your client:

```python
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "..."}],
    extra_headers={"x-cache": "bypass"},
)
```

---

## 9. Threshold tuning

The `cache.similarity_threshold` (default `0.95`) is the single most important
tuning knob. It controls the trade-off between **cache hit rate** and **answer
quality**:

- **Too high (e.g. 0.99):** only near-verbatim paraphrases hit; hit rate is
  low; essentially behaves like exact-match only.
- **Too low (e.g. 0.80):** hit rate is high but topically unrelated prompts may
  be incorrectly matched, returning wrong answers.

### How to choose a starting value

The default of `0.95` is conservative and works well for factual Q&A, code
generation, and summarisation with `text-embedding-3-small`. As a starting
point:

| Use case | Suggested range |
|---|---|
| Factual Q&A, encyclopedia-style | 0.93 – 0.96 |
| Code generation / explanation | 0.94 – 0.97 |
| Creative writing / open-ended | 0.97 – 0.99 (or disable semantic tier) |
| RAG / context-heavy prompts | 0.95 – 0.98 |

### Using the eval harness

The repository includes a labelled prompt-pair dataset
(`tests/eval/eval_pairs.json`) with `should_match` pairs (paraphrases that
ought to hit) and `must_not_match` pairs (topically different prompts that must
never hit).

```bash
# Run the eval harness against the configured threshold
pytest tests/eval/test_eval_harness.py -v
```

The hard constraint enforced by the harness is **zero false positives** on the
`must_not_match` set. If any `must_not_match` pair passes the threshold, raise
`similarity_threshold` until all fail.

The `should_match` pairs are checked as a recall metric — it is acceptable for
some to miss; the goal is to maximise matches without violating the false-
positive constraint.

### Iterative tuning workflow

1. Deploy with the default threshold (`0.95`).
2. Serve production traffic for a few hours.
3. Check `/admin/stats` for `hit_rate` and `semantic_hits`.
4. Review `/admin/feedback` for any `-1`-rated (bad) hits.
5. If bad hits appear, raise the threshold by `0.01` increments.
6. If semantic hit rate is near zero and you want more coverage, lower by
   `0.01` increments and re-run the eval harness to verify the false-positive
   constraint still holds.
7. Apply the new threshold with no restart needed:

```bash
# Reload without rebuilding the image
CACHE_SIMILARITY_THRESHOLD=0.93 docker compose up -d proxy
```

### Understanding the `x-cache-similarity` header

Every semantic hit includes an `x-cache-similarity` header with the exact score
of the matched embedding pair. Log these values and plot a histogram to see
where your traffic naturally clusters. A clean separation between paraphrase
scores (≥ 0.95) and unrelated-prompt scores (≤ 0.85) indicates a healthy
threshold choice. Scores in the 0.85–0.94 range are the grey zone where tuning
matters most.

### Embedding model choice

The default `text-embedding-3-small` (1536 dims) is a good balance of cost and
quality. If you switch models:

1. Update `embedding.model` and `embedding.dimensions` in `config.yaml`.
2. **Purge the entire cache** — old vectors are incompatible with a new model:

```bash
curl -X DELETE http://localhost:8000/admin/purge
```

or restart with a fresh volume (`docker compose down -v`). The HNSW index is
recreated automatically on next startup.

---

## 10. Development setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Start Redis Stack locally (Docker required):

```bash
docker run -d -p 6379:6379 redis/redis-stack-server:latest
```

Run the proxy with hot-reload:

```bash
uvicorn proxy.main:app --reload
```

Override config without touching `config.yaml`:

```bash
UPSTREAM_BASE_URL=https://api.groq.com \
CACHE_SIMILARITY_THRESHOLD=0.93 \
uvicorn proxy.main:app --reload
```

---

## 11. Running tests

```bash
pytest                    # all tests
pytest -v tests/          # verbose
pytest tests/test_keys.py # single module
pytest tests/eval/        # eval harness only
```

Tests use `fakeredis` — no real Redis instance is required. The eval harness
runs the embedder against the labelled prompt pairs in
`tests/eval/eval_pairs.json` and asserts zero false positives at the default
threshold.

---

## 12. Architecture notes

### Cache key design

Two keys are derived for every cacheable request:

- **Namespace** — a SHA-256 hash of `(model, system prompt, tools signature,
  auth-key fingerprint)`. Requests that share a namespace are comparable: they
  use the same model and instructions, differing only in user messages. The
  HNSW KNN search filters by namespace TAG so embeddings from different
  namespaces are never compared.

- **Exact key** — a SHA-256 hash of `(namespace, normalised non-system
  messages, sampling parameters)`. Used as the Redis KV key for tier-1
  lookup. Message content is stripped of leading/trailing whitespace before
  hashing; `stream` is excluded so streaming and non-streaming variants of the
  same prompt share a cache entry.

### Miss path (streaming)

On a cache miss the proxy never buffers the full response before forwarding.
Upstream chunks are `yield`-ed to the client immediately via
`StreamingResponse`. A FastAPI background task collects the chunks in a sink
list, assembles the full completion, writes the KV blob with TTL, and upserts
the embedding into the HNSW index — all after the client has already received
the response.

### Dangling vector cleanup

Cache blobs have a finite TTL; Redis evicts them silently. A semantic hit may
return a vector entry whose blob has already expired. The proxy detects this
(the `exact.get` call returns `None`), treats the result as a miss, and
schedules a background deletion of the stale vector entry. No offline sweep is
required.

### Auth-key isolation

The auth key (e.g. `Bearer sk-...`) is SHA-256 hashed and included in the
namespace computation. Different API keys produce different namespaces, so one
user's cache is never served to another — even if they send identical prompts.
The raw key is never stored.
# llm-semantic-caching
