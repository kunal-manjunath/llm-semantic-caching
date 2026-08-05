#!/usr/bin/env python3
"""Async load test driver for the LLM semantic caching proxy.

Sends real requests through the proxy to the OpenAI API, measures cache
hit rates, latency percentiles, and cost savings, then writes timestamped
JSON + Markdown reports under --out.

Quick start
-----------
  export OPENAI_API_KEY=sk-...
  python scripts/load_test.py \\
    --url http://localhost:8000 \\
    --requests 2500 \\
    --concurrency 10 \\
    --api-key "$OPENAI_API_KEY" \\
    --out scripts/results/

Dry-run (no real API calls, prints plan only)
  python scripts/load_test.py --dry-run --requests 2500

Spend guardrail
  --max-spend 2.00   # abort if harness-tracked actual miss/bypass spend exceeds $2
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("load_test")

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class RequestSpec:
    """A single request to be sent through the proxy."""

    phase: str  # seed | cold | exact_repeat | paraphrase | bypass
    body: dict
    family_id: str | None = None  # paraphrase family this belongs to


@dataclass
class RequestResult:
    """Outcome of a single proxy request."""

    spec: RequestSpec
    status_code: int
    x_cache: str  # hit-exact | hit-semantic | miss | bypass | error
    latency_ms: float
    usage: dict = field(default_factory=dict)  # prompt_tokens, completion_tokens
    actual_cost_usd: float = 0.0  # non-zero only for misses / bypasses
    error: str | None = None
    retries: int = 0


@dataclass
class SeriesPoint:
    """Snapshot of /admin/stats at a given request index."""

    request_index: int
    total_requests: int
    exact_hits: int
    semantic_hits: int
    misses: int
    bypasses: int
    hit_rate: float
    tokens_saved_total: int
    dollars_saved: float


@dataclass
class RequestPlan:
    seeds: list[RequestSpec]
    main_phase: list[RequestSpec]

    @property
    def total(self) -> int:
        return len(self.seeds) + len(self.main_phase)

    @property
    def n_cold(self) -> int:
        return sum(1 for r in self.main_phase if r.phase == "cold")

    @property
    def n_exact(self) -> int:
        return sum(1 for r in self.main_phase if r.phase == "exact_repeat")

    @property
    def n_para(self) -> int:
        return sum(1 for r in self.main_phase if r.phase == "paraphrase")

    @property
    def n_bypass(self) -> int:
        return sum(1 for r in self.main_phase if r.phase == "bypass")

    @property
    def n_seeds(self) -> int:
        return len(self.seeds)


# ---------------------------------------------------------------------------
# Pricing (mirrors config.yaml, used for preflight estimate only)
# ---------------------------------------------------------------------------

_PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
}


def _resolve_pricing(model: str) -> dict:
    if model in _PRICING:
        return _PRICING[model]
    best = max((k for k in _PRICING if model.startswith(k)), key=len, default=None)
    return _PRICING[best] if best else {"input": 0.0, "output": 0.0}


def _token_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    rates = _resolve_pricing(model)
    return (prompt_tokens * rates["input"] + completion_tokens * rates["output"]) / 1_000_000


# ---------------------------------------------------------------------------
# Workload builder
# ---------------------------------------------------------------------------


def load_workload(path: str) -> dict:
    with open(path) as fh:
        data = json.load(fh)
    return data


def build_plan(workload: dict, total_requests: int) -> RequestPlan:
    """Build the ordered request plan from the workload corpus.

    Phase 1 (seeds, sequential):
        One request per paraphrase family — these are cold misses that populate
        the tier-2 semantic index.  Sent sequentially so write-back completes
        before variants burst in.

    Phase 2 (main, concurrent):
        Mix of exact_repeat / paraphrase / cold / bypass drawn from the corpus
        according to the target percentages in workload["metadata"]["mix"].
    """
    meta = workload.get("metadata", {})
    mix = meta.get("mix", {})
    model = meta.get("model", "gpt-4o-mini")
    system_prompt = meta.get("system_prompt", "Answer in 1-2 sentences.")

    families = workload.get("paraphrase_families", [])
    cold_pool = workload.get("cold_prompts", [])
    bypass_specs = workload.get("bypass_specs", [])

    system_msg = {"role": "system", "content": system_prompt}

    def cacheable_body(prompt: str) -> dict:
        return {
            "model": model,
            "messages": [system_msg, {"role": "user", "content": prompt}],
            "temperature": 0,
        }

    # --- Phase 1: seeds -------------------------------------------------------
    seeds: list[RequestSpec] = [
        RequestSpec(
            phase="seed",
            body=cacheable_body(fam["seed"]),
            family_id=fam["id"],
        )
        for fam in families
    ]

    # --- Phase 2: main mix ----------------------------------------------------
    remaining = max(0, total_requests - len(seeds))

    cold_pct = float(mix.get("cold_pct", 0.25))
    exact_pct = float(mix.get("exact_repeat_pct", 0.35))
    para_pct = float(mix.get("paraphrase_pct", 0.35))
    # bypass gets the remainder
    bypass_pct = 1.0 - cold_pct - exact_pct - para_pct

    n_cold = int(remaining * cold_pct)
    n_exact = int(remaining * exact_pct)
    n_para = int(remaining * para_pct)
    n_bypass = remaining - n_cold - n_exact - n_para

    # Cold requests — drawn without replacement until pool exhausted, then cycle
    cold_requests: list[RequestSpec] = [
        RequestSpec(
            phase="cold",
            body=cacheable_body(cold_pool[i % len(cold_pool)]),
        )
        for i in range(n_cold)
    ] if cold_pool else []

    # Exact repeat requests — repeat seeds and the first cycle of cold prompts
    seeded_prompts = [fam["seed"] for fam in families]
    cold_first_cycle = cold_pool[:min(n_cold, len(cold_pool))]
    repeatable = seeded_prompts + cold_first_cycle
    exact_requests: list[RequestSpec] = [
        RequestSpec(
            phase="exact_repeat",
            body=cacheable_body(repeatable[i % len(repeatable)]),
        )
        for i in range(n_exact)
    ] if repeatable else []

    # Paraphrase requests — round-robin through all variants of all families
    all_variants: list[tuple[str, str]] = []
    for fam in families:
        for v in fam.get("variants", []):
            all_variants.append((fam["id"], v))
    para_requests: list[RequestSpec] = [
        RequestSpec(
            phase="paraphrase",
            body=cacheable_body(all_variants[i % len(all_variants)][1]),
            family_id=all_variants[i % len(all_variants)][0],
        )
        for i in range(n_para)
    ] if all_variants else []

    # Bypass requests — drawn from bypass_specs, cycling
    bypass_requests: list[RequestSpec] = [
        RequestSpec(
            phase="bypass",
            body=bypass_specs[i % len(bypass_specs)]["body"],
        )
        for i in range(n_bypass)
    ] if bypass_specs else []

    # Shuffle main phase so cold / exact / para / bypass are interleaved
    main_phase = cold_requests + exact_requests + para_requests + bypass_requests
    rng = random.Random(42)
    rng.shuffle(main_phase)

    return RequestPlan(seeds=seeds, main_phase=main_phase)


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


def print_preflight(plan: RequestPlan, args: argparse.Namespace) -> None:
    """Print a workload summary and estimated cost before the run."""
    model = args.workload_model or "gpt-4o-mini"
    rates = _resolve_pricing(model)

    # Conservative estimate: seeds + cold are misses; 20% of para are misses
    # (until semantic cache warms up); all bypasses hit OpenAI
    est_misses = plan.n_seeds + plan.n_cold + int(plan.n_para * 0.20) + plan.n_bypass
    avg_prompt = 80   # tokens — short factual prompts + system msg
    avg_completion = 60  # tokens — "Answer in 1-2 sentences."

    est_cost = _token_cost(model, est_misses * avg_prompt, est_misses * avg_completion)

    print("=" * 68)
    print("  LLM Caching Proxy — Load Test Preflight")
    print("=" * 68)
    print(f"  Proxy URL      : {args.url}")
    print(f"  Workload file  : {args.workload}")
    print(f"  Output dir     : {args.out}")
    print(f"  Model          : {model}")
    print()
    print("  Request mix:")
    print(f"    Seeds (sequential)  : {plan.n_seeds:>5}")
    print(f"    Cold (unique)       : {plan.n_cold:>5}  ({plan.n_cold/max(plan.total,1)*100:.0f}%)")
    print(f"    Exact repeats       : {plan.n_exact:>5}  ({plan.n_exact/max(plan.total,1)*100:.0f}%)")
    print(f"    Paraphrases         : {plan.n_para:>5}  ({plan.n_para/max(plan.total,1)*100:.0f}%)")
    print(f"    Policy bypasses     : {plan.n_bypass:>5}  ({plan.n_bypass/max(plan.total,1)*100:.0f}%)")
    print(f"    TOTAL               : {plan.total:>5}")
    print()
    print(f"  Concurrency    : {args.concurrency}")
    print(f"  Seed delay     : {args.seed_delay}s  (write-back buffer)")
    print(f"  Stats poll     : every {args.stats_poll_every} requests")
    if args.max_spend > 0:
        print(f"  Spend guardrail: ${args.max_spend:.2f}")
    print()
    print(f"  Estimated OpenAI misses  : ~{est_misses}")
    print(f"  Estimated token spend    : ~{est_misses * (avg_prompt + avg_completion):,} tokens")
    print(f"  Estimated USD spend      : ~${est_cost:.3f}")
    print(f"  Input rate    : ${rates['input']:.2f}/M tokens")
    print(f"  Output rate   : ${rates['output']:.2f}/M tokens")
    print("=" * 68)

    if not args.dry_run and est_cost > 1.00:
        print(f"\n  ⚠️  Estimated spend (${est_cost:.2f}) exceeds $1.00.")
        print("  Load $2–5 on the key for headroom or use --max-spend to cap.\n")


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

_RETRY_STATUSES = {429, 500, 502, 503, 504}
_MAX_RETRIES = 5


async def send_request(
    client: httpx.AsyncClient,
    spec: RequestSpec,
    args: argparse.Namespace,
) -> RequestResult:
    """Send one request through the proxy and return a structured result."""
    model = spec.body.get("model", "gpt-4o-mini")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {args.api_key}",
    }

    retries = 0
    backoff = 2.0
    last_error: str | None = None

    while retries <= _MAX_RETRIES:
        t0 = time.monotonic()
        try:
            resp = await client.post(
                f"{args.url.rstrip('/')}/v1/chat/completions",
                json=spec.body,
                headers=headers,
                timeout=args.timeout,
            )
            latency_ms = (time.monotonic() - t0) * 1000

            if resp.status_code in _RETRY_STATUSES and retries < _MAX_RETRIES:
                wait = backoff * (2 ** retries)
                logger.warning(
                    "HTTP %d on retry %d/%d, waiting %.1fs",
                    resp.status_code, retries + 1, _MAX_RETRIES, wait,
                )
                await asyncio.sleep(wait)
                retries += 1
                continue

            x_cache = resp.headers.get("x-cache", "miss" if resp.status_code == 200 else "error")
            if resp.status_code != 200:
                x_cache = "error"

            usage: dict = {}
            actual_cost = 0.0
            if resp.status_code == 200:
                try:
                    body = resp.json()
                    usage = body.get("usage") or {}
                    # Only charge for requests that went to OpenAI (misses + bypasses)
                    if x_cache not in ("hit-exact", "hit-semantic"):
                        actual_cost = _token_cost(
                            body.get("model") or model,
                            int(usage.get("prompt_tokens", 0)),
                            int(usage.get("completion_tokens", 0)),
                        )
                except Exception:
                    pass

            return RequestResult(
                spec=spec,
                status_code=resp.status_code,
                x_cache=x_cache,
                latency_ms=latency_ms,
                usage=usage,
                actual_cost_usd=actual_cost,
                retries=retries,
            )

        except Exception as exc:
            latency_ms = (time.monotonic() - t0) * 1000
            last_error = str(exc)
            if retries < _MAX_RETRIES:
                wait = backoff * (2 ** retries)
                logger.warning("Request error (retry %d/%d): %s", retries + 1, _MAX_RETRIES, exc)
                await asyncio.sleep(wait)
                retries += 1
            else:
                break

    return RequestResult(
        spec=spec,
        status_code=0,
        x_cache="error",
        latency_ms=0.0,
        error=last_error,
        retries=retries,
    )


async def poll_stats(client: httpx.AsyncClient, base_url: str, request_index: int) -> SeriesPoint | None:
    """Fetch /admin/stats and return a SeriesPoint, or None on failure."""
    try:
        resp = await client.get(
            f"{base_url.rstrip('/')}/admin/stats",
            timeout=10.0,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        return SeriesPoint(
            request_index=request_index,
            total_requests=data.get("total_requests", 0),
            exact_hits=data.get("exact_hits", 0),
            semantic_hits=data.get("semantic_hits", 0),
            misses=data.get("misses", 0),
            bypasses=data.get("bypasses", 0),
            hit_rate=data.get("hit_rate", 0.0),
            tokens_saved_total=data.get("tokens_saved", {}).get("total", 0),
            dollars_saved=data.get("dollars_saved", {}).get("total", 0.0),
        )
    except Exception as exc:
        logger.warning("poll_stats failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Clean slate
# ---------------------------------------------------------------------------


async def clean_slate(client: httpx.AsyncClient, base_url: str, redis_url: str | None) -> None:
    """Purge all cached blobs and reset stats counters before the run."""
    # 1. Purge cache via admin API
    try:
        resp = await client.delete(f"{base_url.rstrip('/')}/admin/purge", timeout=30.0)
        if resp.status_code == 200:
            data = resp.json()
            logger.info("Cache purged: %d keys deleted", data.get("purged", 0))
        else:
            logger.warning("Purge returned HTTP %d", resp.status_code)
    except Exception as exc:
        logger.warning("Cache purge failed: %s", exc)

    # 2. Reset stats counters in Redis (delete all stats:* keys)
    if redis_url:
        try:
            import redis.asyncio as aioredis  # type: ignore[import]

            rc = aioredis.from_url(redis_url, decode_responses=True)
            deleted = 0
            async for key in rc.scan_iter("stats:*", count=500):
                await rc.delete(key)
                deleted += 1
            await rc.aclose()
            logger.info("Stats counters reset: %d stats:* keys deleted", deleted)
        except Exception as exc:
            logger.warning(
                "Redis stats reset failed (%s). "
                "Stats will include any pre-existing counts.",
                exc,
            )
    else:
        logger.info(
            "No --redis-url provided; skipping stats reset. "
            "Use --redis-url to get clean baseline numbers."
        )


# ---------------------------------------------------------------------------
# Latency helpers
# ---------------------------------------------------------------------------


def percentile(data: list[float], p: float) -> float:
    """Compute p-th percentile (0–100) of a list of floats."""
    if not data:
        return 0.0
    s = sorted(data)
    n = len(s)
    k = (n - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, n - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def latency_stats(latencies: list[float]) -> dict:
    if not latencies:
        return {"count": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": len(latencies),
        "mean": round(sum(latencies) / len(latencies), 1),
        "min": round(min(latencies), 1),
        "max": round(max(latencies), 1),
        "p50": round(percentile(latencies, 50), 1),
        "p95": round(percentile(latencies, 95), 1),
        "p99": round(percentile(latencies, 99), 1),
    }


# ---------------------------------------------------------------------------
# Convergence analysis
# ---------------------------------------------------------------------------


def find_convergence(series: list[SeriesPoint], target: float = 0.50) -> dict:
    """Find when hit rate crossed target and where it plateaued."""
    crossed_at: int | None = None
    for pt in series:
        if pt.hit_rate >= target and crossed_at is None:
            crossed_at = pt.request_index

    # Plateau: last N points where std-dev of hit_rate < 2%
    plateau_rate: float = series[-1].hit_rate if series else 0.0
    plateau_at: int | None = None
    window = 5
    if len(series) >= window:
        for i in range(len(series) - window, -1, -1):
            window_rates = [s.hit_rate for s in series[i : i + window]]
            mean = sum(window_rates) / len(window_rates)
            variance = sum((r - mean) ** 2 for r in window_rates) / len(window_rates)
            if math.sqrt(variance) < 0.02:
                plateau_at = series[i].request_index
                plateau_rate = mean
                break

    return {
        "crossed_50pct_at_request": crossed_at,
        "plateau_rate": round(plateau_rate, 4),
        "plateau_at_request": plateau_at,
    }


# ---------------------------------------------------------------------------
# Result aggregation
# ---------------------------------------------------------------------------


def aggregate_results(results: list[RequestResult], series: list[SeriesPoint]) -> dict:
    """Compute all metrics from the collected results."""
    total = len(results)
    errors = [r for r in results if r.x_cache == "error"]
    bypasses_list = [r for r in results if r.x_cache == "bypass"]
    exact_hits = [r for r in results if r.x_cache == "hit-exact"]
    sem_hits = [r for r in results if r.x_cache == "hit-semantic"]
    misses = [r for r in results if r.x_cache == "miss"]

    cacheable = total - len(bypasses_list) - len(errors)
    total_hits = len(exact_hits) + len(sem_hits)
    hit_rate = total_hits / cacheable if cacheable > 0 else 0.0

    # Latencies by cache result
    def lat(lst: list[RequestResult]) -> list[float]:
        return [r.latency_ms for r in lst if r.latency_ms > 0]

    # Total actual spend (from parsed usage on misses + bypasses)
    actual_spend = sum(r.actual_cost_usd for r in results)

    # Uncached-equivalent spend estimate: every cacheable request priced at miss avg
    all_miss_lat = lat(misses)
    miss_tokens_avg_prompt = (
        sum(r.usage.get("prompt_tokens", 0) for r in misses) / len(misses)
        if misses else 80
    )
    miss_tokens_avg_compl = (
        sum(r.usage.get("completion_tokens", 0) for r in misses) / len(misses)
        if misses else 60
    )
    model = results[0].spec.body.get("model", "gpt-4o-mini") if results else "gpt-4o-mini"
    uncached_equiv = _token_cost(
        model,
        int(cacheable * miss_tokens_avg_prompt),
        int(cacheable * miss_tokens_avg_compl),
    )
    dollars_saved_est = max(0.0, uncached_equiv - actual_spend)
    savings_pct = (dollars_saved_est / uncached_equiv * 100) if uncached_equiv > 0 else 0.0

    convergence = find_convergence(series)

    return {
        "summary": {
            "total_requests": total,
            "cacheable_requests": cacheable,
            "exact_hits": len(exact_hits),
            "semantic_hits": len(sem_hits),
            "total_hits": total_hits,
            "misses": len(misses),
            "bypasses": len(bypasses_list),
            "errors": len(errors),
            "hit_rate": round(hit_rate, 4),
            "exact_hit_rate": round(len(exact_hits) / cacheable if cacheable else 0, 4),
            "semantic_hit_rate": round(len(sem_hits) / cacheable if cacheable else 0, 4),
        },
        "latency_ms": {
            "all": latency_stats(lat(results)),
            "hit_exact": latency_stats(lat(exact_hits)),
            "hit_semantic": latency_stats(lat(sem_hits)),
            "cached_combined": latency_stats(lat(exact_hits + sem_hits)),
            "miss": latency_stats(lat(misses)),
            "bypass": latency_stats(lat(bypasses_list)),
        },
        "cost": {
            "actual_spend_usd": round(actual_spend, 6),
            "uncached_equiv_usd": round(uncached_equiv, 6),
            "dollars_saved_est_usd": round(dollars_saved_est, 6),
            "savings_pct": round(savings_pct, 1),
            "avg_miss_prompt_tokens": round(miss_tokens_avg_prompt, 1),
            "avg_miss_completion_tokens": round(miss_tokens_avg_compl, 1),
        },
        "convergence": convergence,
        "errors_sample": [
            {"phase": r.spec.phase, "status": r.status_code, "error": r.error}
            for r in errors[:20]
        ],
        "retries_total": sum(r.retries for r in results),
    }


# ---------------------------------------------------------------------------
# Report writers
# ---------------------------------------------------------------------------


def write_json_report(
    agg: dict,
    series: list[SeriesPoint],
    final_stats: SeriesPoint | None,
    plan: RequestPlan,
    args: argparse.Namespace,
    ts: str,
    out_dir: Path,
) -> Path:
    """Write the full JSON result file."""
    payload = {
        "run_metadata": {
            "timestamp_utc": ts,
            "proxy_url": args.url,
            "workload_file": str(args.workload),
            "total_planned": plan.total,
            "concurrency": args.concurrency,
            "seed_delay_s": args.seed_delay,
            "similarity_threshold": args.similarity_threshold,
            "max_spend_usd": args.max_spend,
        },
        "results": agg,
        "admin_stats_final": (
            {
                "total_requests": final_stats.total_requests,
                "exact_hits": final_stats.exact_hits,
                "semantic_hits": final_stats.semantic_hits,
                "misses": final_stats.misses,
                "bypasses": final_stats.bypasses,
                "hit_rate": final_stats.hit_rate,
                "tokens_saved_total": final_stats.tokens_saved_total,
                "dollars_saved": final_stats.dollars_saved,
            }
            if final_stats
            else None
        ),
        "series": [
            {
                "request_index": pt.request_index,
                "total_requests": pt.total_requests,
                "exact_hits": pt.exact_hits,
                "semantic_hits": pt.semantic_hits,
                "misses": pt.misses,
                "bypasses": pt.bypasses,
                "hit_rate": pt.hit_rate,
                "tokens_saved_total": pt.tokens_saved_total,
                "dollars_saved": pt.dollars_saved,
            }
            for pt in series
        ],
    }

    path = out_dir / f"results_{ts}.json"
    path.write_text(json.dumps(payload, indent=2))
    return path


def write_series_json(series: list[SeriesPoint], ts: str, out_dir: Path) -> Path:
    """Write the hit-rate-over-time series as a compact JSON file."""
    data = [
        {
            "req": pt.request_index,
            "hit_rate": pt.hit_rate,
            "exact_hits": pt.exact_hits,
            "semantic_hits": pt.semantic_hits,
            "misses": pt.misses,
            "dollars_saved": pt.dollars_saved,
        }
        for pt in series
    ]
    path = out_dir / f"series_{ts}.json"
    path.write_text(json.dumps(data, indent=2))
    return path


def write_markdown_report(
    agg: dict,
    series: list[SeriesPoint],
    final_stats: SeriesPoint | None,
    plan: RequestPlan,
    args: argparse.Namespace,
    ts: str,
    out_dir: Path,
) -> Path:
    """Write the Markdown headline report."""
    s = agg["summary"]
    lat = agg["latency_ms"]
    cost = agg["cost"]
    conv = agg["convergence"]

    hit_pct = s["hit_rate"] * 100
    exact_pct = s["exact_hit_rate"] * 100
    sem_pct = s["semantic_hit_rate"] * 100

    cached_p50 = lat["cached_combined"]["p50"]
    cached_p95 = lat["cached_combined"]["p95"]
    miss_p50 = lat["miss"]["p50"]
    miss_p95 = lat["miss"]["p95"]

    dollars_saved = cost["dollars_saved_est_usd"]
    savings_pct = cost["savings_pct"]
    actual_spend = cost["actual_spend_usd"]

    # Use admin stats dollars_saved if available (more accurate)
    if final_stats and final_stats.dollars_saved > 0:
        dollars_saved = final_stats.dollars_saved
        if cost["uncached_equiv_usd"] > 0:
            savings_pct = round(dollars_saved / cost["uncached_equiv_usd"] * 100, 1)

    tokens_avoided = final_stats.tokens_saved_total if final_stats else 0

    crossed = conv.get("crossed_50pct_at_request")
    plateau_rate = conv.get("plateau_rate", 0.0)
    plateau_at = conv.get("plateau_at_request")

    crossed_str = f"request ~{crossed}" if crossed is not None else "not reached"
    plateau_str = (
        f"~{plateau_rate*100:.0f}% after request ~{plateau_at}"
        if plateau_at is not None
        else f"~{plateau_rate*100:.0f}% (final)"
    )

    lines = [
        f"# Load Test Report — {ts}",
        "",
        f"## Load test ({s['total_requests']:,} requests, real OpenAI {args.workload_model or 'gpt-4o-mini'})",
        "",
        f"- **Steady-state hit rate**: {hit_pct:.1f}% "
        f"(exact {exact_pct:.1f}% / semantic {sem_pct:.1f}%)",
        f"- **Latency**: cached P50 {cached_p50:.0f} ms / P95 {cached_p95:.0f} ms "
        f"vs miss P50 {miss_p50:.0f} ms / P95 {miss_p95:.0f} ms",
        f"- **Cost**: ${dollars_saved:.4f} saved "
        f"(~{savings_pct:.0f}% of uncached spend); "
        f"{tokens_avoided:,} tokens avoided",
        f"- **Convergence**: hit rate crossed 50% by {crossed_str}, "
        f"plateau {plateau_str}",
        "",
        "## Request breakdown",
        "",
        f"| Category       | Count  | % of total |",
        f"|----------------|--------|------------|",
        f"| Seeds (seq.)   | {plan.n_seeds:>6} | {plan.n_seeds/max(plan.total,1)*100:>10.1f}% |",
        f"| Cold (unique)  | {plan.n_cold:>6} | {plan.n_cold/max(plan.total,1)*100:>10.1f}% |",
        f"| Exact repeats  | {plan.n_exact:>6} | {plan.n_exact/max(plan.total,1)*100:>10.1f}% |",
        f"| Paraphrases    | {plan.n_para:>6} | {plan.n_para/max(plan.total,1)*100:>10.1f}% |",
        f"| Bypasses       | {plan.n_bypass:>6} | {plan.n_bypass/max(plan.total,1)*100:>10.1f}% |",
        f"| **Total**      | **{plan.total:>4}** | **100%** |",
        "",
        "## Cache results",
        "",
        f"| Result         | Count  | % of cacheable |",
        f"|----------------|--------|----------------|",
        f"| Exact hits     | {s['exact_hits']:>6} | {exact_pct:>14.1f}% |",
        f"| Semantic hits  | {s['semantic_hits']:>6} | {sem_pct:>14.1f}% |",
        f"| Misses         | {s['misses']:>6} | {(s['misses']/max(s['cacheable_requests'],1)*100):>14.1f}% |",
        f"| Bypasses       | {s['bypasses']:>6} | (excluded from rate) |",
        f"| Errors         | {s['errors']:>6} | — |",
        "",
        "## Latency percentiles (ms)",
        "",
        f"| Path           |  P50  |  P95  |  P99  |  Mean |",
        f"|----------------|-------|-------|-------|-------|",
        f"| Cached (both)  | {lat['cached_combined']['p50']:>5.0f} | {lat['cached_combined']['p95']:>5.0f} | {lat['cached_combined']['p99']:>5.0f} | {lat['cached_combined']['mean']:>5.0f} |",
        f"| Exact hit      | {lat['hit_exact']['p50']:>5.0f} | {lat['hit_exact']['p95']:>5.0f} | {lat['hit_exact']['p99']:>5.0f} | {lat['hit_exact']['mean']:>5.0f} |",
        f"| Semantic hit   | {lat['hit_semantic']['p50']:>5.0f} | {lat['hit_semantic']['p95']:>5.0f} | {lat['hit_semantic']['p99']:>5.0f} | {lat['hit_semantic']['mean']:>5.0f} |",
        f"| Miss           | {lat['miss']['p50']:>5.0f} | {lat['miss']['p95']:>5.0f} | {lat['miss']['p99']:>5.0f} | {lat['miss']['mean']:>5.0f} |",
        f"| Bypass         | {lat['bypass']['p50']:>5.0f} | {lat['bypass']['p95']:>5.0f} | {lat['bypass']['p99']:>5.0f} | {lat['bypass']['mean']:>5.0f} |",
        "",
        "## Cost",
        "",
        f"| Metric                     | Value        |",
        f"|----------------------------|--------------|",
        f"| Actual spend (misses+byp.) | ${actual_spend:.4f}      |",
        f"| Uncached-equiv. spend      | ${cost['uncached_equiv_usd']:.4f}      |",
        f"| Estimated savings          | ${dollars_saved:.4f}      |",
        f"| Savings %                  | {savings_pct:.1f}%         |",
        f"| Tokens avoided             | {tokens_avoided:,}          |",
        f"| Avg miss prompt tokens     | {cost['avg_miss_prompt_tokens']:.0f}            |",
        f"| Avg miss completion tokens | {cost['avg_miss_completion_tokens']:.0f}            |",
        "",
        "## Convergence",
        "",
        f"Hit rate crossed 50% at {crossed_str}.",
        f"Plateau: {plateau_str}.",
        "",
    ]

    if s["errors"] > 0:
        lines += [
            "## Errors (sample)",
            "",
            "```json",
            json.dumps(agg["errors_sample"], indent=2),
            "```",
            "",
        ]

    if final_stats:
        lines += [
            "## Admin /stats (final snapshot)",
            "",
            f"```json",
            json.dumps(
                {
                    "total_requests": final_stats.total_requests,
                    "exact_hits": final_stats.exact_hits,
                    "semantic_hits": final_stats.semantic_hits,
                    "misses": final_stats.misses,
                    "bypasses": final_stats.bypasses,
                    "hit_rate": final_stats.hit_rate,
                    "tokens_saved_total": final_stats.tokens_saved_total,
                    "dollars_saved": final_stats.dollars_saved,
                },
                indent=2,
            ),
            "```",
            "",
        ]

    lines += [
        "---",
        f"*Generated by `scripts/load_test.py` at {ts} UTC.*",
        f"*Proxy: {args.url} | Concurrency: {args.concurrency} | Seed delay: {args.seed_delay}s*",
    ]

    path = out_dir / f"report_{ts}.md"
    path.write_text("\n".join(lines))
    return path


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------


async def run(args: argparse.Namespace) -> None:
    workload = load_workload(args.workload)
    meta = workload.get("metadata", {})
    args.workload_model = meta.get("model", "gpt-4o-mini")

    plan = build_plan(workload, args.requests)

    print_preflight(plan, args)

    if args.dry_run:
        print("\n[dry-run] No requests will be sent. Exiting.")
        return

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # Adaptive pacing: back off if 429s appear
    _pacing_lock = asyncio.Lock()
    _extra_delay: list[float] = [0.0]

    async def adaptive_delay() -> None:
        d = _extra_delay[0]
        if d > 0:
            await asyncio.sleep(d)

    async def bump_pacing(factor: float = 1.5) -> None:
        async with _pacing_lock:
            _extra_delay[0] = min(_extra_delay[0] * factor + 0.2, 5.0)

    transport = httpx.AsyncHTTPTransport(retries=0)
    async with httpx.AsyncClient(transport=transport) as client:
        # ---- Clean slate -----------------------------------------------
        await clean_slate(client, args.url, args.redis_url)

        # Take a baseline snapshot
        baseline = await poll_stats(client, args.url, 0)
        logger.info("Baseline stats: %s", baseline)

        results: list[RequestResult] = []
        series: list[SeriesPoint] = []

        # ---- Phase 1: Seeds (sequential) -------------------------------
        print(f"\n[{ts}] Phase 1: seeding {plan.n_seeds} paraphrase families …")
        for i, spec in enumerate(plan.seeds, 1):
            result = await send_request(client, spec, args)
            results.append(result)
            status_str = f"[{result.x_cache}]" if result.x_cache != "error" else f"[error: {result.status_code}]"
            print(
                f"  seed {i:>2}/{plan.n_seeds}  {spec.family_id:<22} "
                f"{status_str:<16} {result.latency_ms:>7.0f} ms"
            )
            if result.x_cache in ("error",) or result.status_code == 429:
                await bump_pacing()
            await asyncio.sleep(args.seed_delay)

        # ---- Phase 2: Main concurrent phase ----------------------------
        print(f"\n[{ts}] Phase 2: {len(plan.main_phase)} requests at concurrency={args.concurrency} …")

        sem = asyncio.Semaphore(args.concurrency)
        lock = asyncio.Lock()
        abort = asyncio.Event()
        completed: list[int] = [0]
        spend_tracker: list[float] = [0.0]

        async def run_one(spec: RequestSpec, idx: int) -> None:
            if abort.is_set():
                return
            await adaptive_delay()
            async with sem:
                r = await send_request(client, spec, args)
                async with lock:
                    results.append(r)
                    spend_tracker[0] += r.actual_cost_usd
                    completed[0] += 1
                    n_done = completed[0]

                    if r.status_code == 429 or r.x_cache == "error":
                        await bump_pacing(1.5)

                    # Progress line every 50 requests
                    if n_done % 50 == 0 or n_done == len(plan.main_phase):
                        print(
                            f"  progress: {n_done:>4}/{len(plan.main_phase)}"
                            f"  spend=${spend_tracker[0]:.3f}"
                            f"  errors={sum(1 for rr in results if rr.x_cache=='error')}"
                        )

                    # Stats poll every N requests
                    if n_done % args.stats_poll_every == 0:
                        pt = await poll_stats(client, args.url, len(results))
                        if pt:
                            series.append(pt)
                            logger.info(
                                "stats[req=%d]: hit_rate=%.1f%% exact=%d sem=%d miss=%d",
                                len(results), pt.hit_rate * 100,
                                pt.exact_hits, pt.semantic_hits, pt.misses,
                            )

                    # Spend guardrail
                    if args.max_spend > 0 and spend_tracker[0] >= args.max_spend:
                        print(
                            f"\n  ⚠️  Actual spend ${spend_tracker[0]:.3f} reached "
                            f"--max-spend ${args.max_spend:.2f}. Aborting remaining tasks."
                        )
                        abort.set()

        tasks = [asyncio.create_task(run_one(s, i)) for i, s in enumerate(plan.main_phase)]
        await asyncio.gather(*tasks, return_exceptions=True)

        # ---- Final stats poll ------------------------------------------
        final_stats = await poll_stats(client, args.url, len(results))
        if final_stats:
            series.append(final_stats)
            logger.info(
                "Final stats: hit_rate=%.1f%% exact=%d sem=%d miss=%d dollars_saved=%.4f",
                final_stats.hit_rate * 100,
                final_stats.exact_hits,
                final_stats.semantic_hits,
                final_stats.misses,
                final_stats.dollars_saved,
            )

    # ---- Aggregate and write reports -----------------------------------
    agg = aggregate_results(results, series)

    json_path = write_json_report(agg, series, final_stats, plan, args, ts, out_dir)
    series_path = write_series_json(series, ts, out_dir)
    md_path = write_markdown_report(agg, series, final_stats, plan, args, ts, out_dir)

    # ---- Print headline summary ----------------------------------------
    s = agg["summary"]
    lat = agg["latency_ms"]
    cost = agg["cost"]
    conv = agg["convergence"]

    print("\n" + "=" * 68)
    print("  RESULTS")
    print("=" * 68)
    print(
        f"  Hit rate   : {s['hit_rate']*100:.1f}%"
        f"  (exact {s['exact_hit_rate']*100:.1f}% / semantic {s['semantic_hit_rate']*100:.1f}%)"
    )
    print(
        f"  Latency    : cached P50 {lat['cached_combined']['p50']:.0f} ms"
        f" / P95 {lat['cached_combined']['p95']:.0f} ms"
        f"  |  miss P50 {lat['miss']['p50']:.0f} ms"
        f" / P95 {lat['miss']['p95']:.0f} ms"
    )
    print(
        f"  Cost saved : ${cost['dollars_saved_est_usd']:.4f}"
        f"  (~{cost['savings_pct']:.0f}% of uncached spend)"
        f"  |  actual spend ${cost['actual_spend_usd']:.4f}"
    )
    print(
        f"  Errors     : {s['errors']}  |  retries: {agg['retries_total']}"
    )
    if conv.get("crossed_50pct_at_request"):
        print(f"  Convergence: 50% hit rate by request {conv['crossed_50pct_at_request']}")
    print()
    print(f"  Reports written to {out_dir}/")
    print(f"    {md_path.name}")
    print(f"    {json_path.name}")
    print(f"    {series_path.name}")
    print("=" * 68)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    here = Path(__file__).parent
    default_workload = str(here / "workload.json")
    default_out = str(here / "results")

    p = argparse.ArgumentParser(
        description="Async load test driver for the LLM semantic caching proxy.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--url", default="http://localhost:8000", help="Proxy base URL")
    p.add_argument(
        "--requests", type=int, default=2500,
        help="Total number of requests to send (default: 2500)",
    )
    p.add_argument(
        "--concurrency", type=int, default=10,
        help="Max concurrent requests in the main phase (default: 10)",
    )
    p.add_argument(
        "--api-key", default=os.environ.get("OPENAI_API_KEY", ""),
        help="OpenAI API key forwarded in Authorization header (default: $OPENAI_API_KEY)",
    )
    p.add_argument("--workload", default=default_workload, help="Path to workload.json")
    p.add_argument("--out", default=default_out, help="Directory for report output")
    p.add_argument(
        "--redis-url", default="redis://localhost:6379/0",
        help="Redis URL for stats reset (default: redis://localhost:6379/0)",
    )
    p.add_argument(
        "--seed-delay", type=float, default=0.5,
        help="Seconds to wait after each seed request for write-back (default: 0.5)",
    )
    p.add_argument(
        "--stats-poll-every", type=int, default=50,
        help="Poll /admin/stats every N completed main-phase requests (default: 50)",
    )
    p.add_argument(
        "--similarity-threshold", type=float, default=0.92,
        help="Similarity threshold hint for report metadata (default: 0.92). "
             "Set CACHE_SIMILARITY_THRESHOLD env var on the proxy itself.",
    )
    p.add_argument(
        "--max-spend", type=float, default=0.0,
        help="Abort if harness-tracked actual spend exceeds this USD amount (default: 0 = no limit)",
    )
    p.add_argument(
        "--timeout", type=float, default=120.0,
        help="HTTP request timeout in seconds (default: 120)",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Print workload plan and cost estimate, then exit without sending requests",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for main-phase shuffle (default: 42)",
    )
    p.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable DEBUG logging",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    if not args.dry_run and not args.api_key:
        print(
            "ERROR: --api-key is required (or set OPENAI_API_KEY).\n"
            "Use --dry-run to preview the workload without sending requests.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Seed random for reproducible shuffles
    random.seed(args.seed)

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
