"""Configuration loading: config.yaml with environment variable overrides."""

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


@dataclass(frozen=True)
class UpstreamConfig:
    base_url: str = "https://api.openai.com"
    timeout_seconds: float = 120.0


@dataclass(frozen=True)
class RedisConfig:
    url: str = "redis://localhost:6379/0"


@dataclass(frozen=True)
class CacheConfig:
    ttl_seconds: int = 86400
    similarity_threshold: float = 0.95
    max_temperature: float = 0.3
    # Additional regex patterns applied to user messages. An empty list means
    # the policy module's built-in defaults are used.
    volatile_patterns: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str = "text-embedding-3-small"
    dimensions: int = 1536


@dataclass(frozen=True)
class Config:
    upstream: UpstreamConfig = field(default_factory=UpstreamConfig)
    redis: RedisConfig = field(default_factory=RedisConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    # model name -> {"input": usd_per_1m_tokens, "output": usd_per_1m_tokens}
    pricing: dict = field(default_factory=dict)


def _env(name: str, fallback, cast):
    raw = os.environ.get(name)
    if raw is None:
        return fallback
    return cast(raw)


def load_config(path: str | Path | None = None) -> Config:
    """Load config.yaml (if present) and apply environment variable overrides."""
    config_path = Path(path) if path else Path(os.environ.get("CONFIG_PATH", DEFAULT_CONFIG_PATH))

    raw: dict = {}
    if config_path.exists():
        raw = yaml.safe_load(config_path.read_text()) or {}

    upstream_raw = raw.get("upstream", {})
    redis_raw = raw.get("redis", {})
    cache_raw = raw.get("cache", {})
    embedding_raw = raw.get("embedding", {})

    return Config(
        upstream=UpstreamConfig(
            base_url=_env("UPSTREAM_BASE_URL", upstream_raw.get("base_url", "https://api.openai.com"), str),
            timeout_seconds=_env("UPSTREAM_TIMEOUT_SECONDS", upstream_raw.get("timeout_seconds", 120.0), float),
        ),
        redis=RedisConfig(
            url=_env("REDIS_URL", redis_raw.get("url", "redis://localhost:6379/0"), str),
        ),
        cache=CacheConfig(
            ttl_seconds=_env("CACHE_TTL_SECONDS", cache_raw.get("ttl_seconds", 86400), int),
            similarity_threshold=_env(
                "CACHE_SIMILARITY_THRESHOLD", cache_raw.get("similarity_threshold", 0.95), float
            ),
            max_temperature=_env("CACHE_MAX_TEMPERATURE", cache_raw.get("max_temperature", 0.3), float),
            volatile_patterns=tuple(cache_raw.get("volatile_patterns", [])),
        ),
        embedding=EmbeddingConfig(
            model=_env(
                "EMBEDDING_MODEL",
                embedding_raw.get("model", "text-embedding-3-small"),
                str,
            ),
            dimensions=int(embedding_raw.get("dimensions", 1536)),
        ),
        pricing=raw.get("pricing", {}),
    )
