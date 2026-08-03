"""Cacheability policy — decides whether a request should bypass the cache.

Rules (evaluated in order):

1. ``x-cache: bypass`` request header — explicit client opt-out.
2. Tool / function calls present in the request body.
3. Multi-turn conversation — more than one non-system message.
4. ``temperature`` above the configured ``max_temperature`` threshold.
5. Volatile-content regex match in user messages (dates, "today", "latest", …).

Any triggered rule produces a *bypass* decision; all rules must pass for a
request to be considered *cacheable*.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class BypassReason(str, Enum):
    BYPASS_HEADER = "bypass_header"
    TOOL_CALL = "tool_call"
    MULTI_TURN = "multi_turn"
    HIGH_TEMPERATURE = "high_temperature"
    VOLATILE_CONTENT = "volatile_content"


@dataclass(frozen=True)
class PolicyDecision:
    cacheable: bool
    reason: BypassReason | None = None


# Patterns that indicate time-sensitive / volatile prompts.
# Applied case-insensitively to the concatenated user-message text.
_DEFAULT_VOLATILE_PATTERNS: list[str] = [
    r"\btoday\b",
    r"\byesterday\b",
    r"\btomorrow\b",
    r"\bright\s+now\b",
    r"\bcurrently\b",
    r"\blatest\b",
    r"\brecently\b",
    r"\bthis\s+(?:week|month|year|morning|afternoon|evening)\b",
    # ISO date: 2024-07-31
    r"\b\d{4}-\d{2}-\d{2}\b",
    # "July 31, 2024" / "Jul 31 2024"
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b",
]

_DEFAULT_COMPILED: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE) for p in _DEFAULT_VOLATILE_PATTERNS
]


def compile_patterns(patterns: list[str]) -> list[re.Pattern]:
    """Compile a list of regex strings into ``re.Pattern`` objects."""
    return [re.compile(p, re.IGNORECASE) for p in patterns]


def check_policy(
    body: dict,
    request_headers: dict,
    max_temperature: float = 0.3,
    volatile_patterns: list[re.Pattern] | None = None,
) -> PolicyDecision:
    """Return whether *body* is cacheable under the configured policy.

    Args:
        body: Deserialized ``/v1/chat/completions`` request body.
        request_headers: HTTP request headers (any case — compared
            case-insensitively).
        max_temperature: Requests whose ``temperature`` exceeds this value
            bypass the cache.
        volatile_patterns: Compiled patterns applied to user-message text.
            Defaults to :data:`_DEFAULT_COMPILED` when ``None``.

    Returns:
        A :class:`PolicyDecision` with ``cacheable=True`` when the request
        may be served from (or stored to) the cache, or ``cacheable=False``
        with the triggering :class:`BypassReason`.
    """
    # --- 1. Explicit bypass header -----------------------------------------
    for header_name, header_value in request_headers.items():
        if header_name.lower() == "x-cache" and str(header_value).lower() == "bypass":
            return PolicyDecision(cacheable=False, reason=BypassReason.BYPASS_HEADER)

    # --- 2. Tool / function calls -------------------------------------------
    if body.get("tools") or body.get("functions"):
        return PolicyDecision(cacheable=False, reason=BypassReason.TOOL_CALL)

    # --- 3. Multi-turn detection --------------------------------------------
    # "Multi-turn" = more than one non-system message in the conversation.
    # A single user turn (with an optional preceding system prompt) is fine.
    messages: list[dict] = body.get("messages", [])
    non_system = [m for m in messages if m.get("role") != "system"]
    if len(non_system) > 1:
        return PolicyDecision(cacheable=False, reason=BypassReason.MULTI_TURN)

    # --- 4. Temperature threshold -------------------------------------------
    temperature = body.get("temperature")
    if temperature is not None and float(temperature) > max_temperature:
        return PolicyDecision(cacheable=False, reason=BypassReason.HIGH_TEMPERATURE)

    # --- 5. Volatile-content regex ------------------------------------------
    patterns = _DEFAULT_COMPILED if volatile_patterns is None else volatile_patterns
    if patterns:
        user_texts = [
            m["content"]
            for m in messages
            if m.get("role") == "user" and isinstance(m.get("content"), str)
        ]
        combined = " ".join(user_texts)
        for pattern in patterns:
            if pattern.search(combined):
                return PolicyDecision(cacheable=False, reason=BypassReason.VOLATILE_CONTENT)

    return PolicyDecision(cacheable=True)
