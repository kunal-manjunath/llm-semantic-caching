"""Unit tests for proxy.cache.policy — cacheability bypass rules."""

from __future__ import annotations

import re

import pytest

from proxy.cache.policy import BypassReason, PolicyDecision, check_policy, compile_patterns


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _body(
    *,
    model: str = "gpt-4o-mini",
    messages: list[dict] | None = None,
    temperature: float | None = None,
    tools: list | None = None,
    functions: list | None = None,
) -> dict:
    b: dict = {
        "model": model,
        "messages": messages
        if messages is not None
        else [{"role": "user", "content": "Hello"}],
    }
    if temperature is not None:
        b["temperature"] = temperature
    if tools is not None:
        b["tools"] = tools
    if functions is not None:
        b["functions"] = functions
    return b


_NO_HEADERS: dict = {}

_CACHEABLE_BODY = _body()


# ---------------------------------------------------------------------------
# Baseline — everything passes → cacheable
# ---------------------------------------------------------------------------


def test_simple_request_is_cacheable():
    decision = check_policy(_CACHEABLE_BODY, _NO_HEADERS)
    assert decision.cacheable is True
    assert decision.reason is None


def test_system_plus_one_user_is_cacheable():
    body = _body(messages=[
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
    ])
    decision = check_policy(body, _NO_HEADERS)
    assert decision.cacheable is True


# ---------------------------------------------------------------------------
# Rule 1: x-cache: bypass header
# ---------------------------------------------------------------------------


def test_bypass_header_exact_case():
    decision = check_policy(_CACHEABLE_BODY, {"x-cache": "bypass"})
    assert decision.cacheable is False
    assert decision.reason == BypassReason.BYPASS_HEADER


def test_bypass_header_uppercase_key():
    decision = check_policy(_CACHEABLE_BODY, {"X-Cache": "bypass"})
    assert decision.cacheable is False
    assert decision.reason == BypassReason.BYPASS_HEADER


def test_bypass_header_uppercase_value():
    decision = check_policy(_CACHEABLE_BODY, {"x-cache": "BYPASS"})
    assert decision.cacheable is False
    assert decision.reason == BypassReason.BYPASS_HEADER


def test_bypass_header_other_value_does_not_bypass():
    """x-cache: hit-exact is set by the proxy, not by clients; must not trigger bypass."""
    decision = check_policy(_CACHEABLE_BODY, {"x-cache": "hit-exact"})
    assert decision.cacheable is True


def test_unrelated_headers_do_not_bypass():
    decision = check_policy(_CACHEABLE_BODY, {"Authorization": "Bearer sk-test", "Content-Type": "application/json"})
    assert decision.cacheable is True


# ---------------------------------------------------------------------------
# Rule 2: Tool / function calls
# ---------------------------------------------------------------------------


def test_tools_bypass():
    body = _body(tools=[{"type": "function", "function": {"name": "get_weather"}}])
    decision = check_policy(body, _NO_HEADERS)
    assert decision.cacheable is False
    assert decision.reason == BypassReason.TOOL_CALL


def test_functions_bypass():
    body = _body(functions=[{"name": "legacy_fn", "parameters": {}}])
    decision = check_policy(body, _NO_HEADERS)
    assert decision.cacheable is False
    assert decision.reason == BypassReason.TOOL_CALL


def test_empty_tools_list_is_cacheable():
    """An explicitly empty tools list should not trigger bypass."""
    body = _body(tools=[])
    decision = check_policy(body, _NO_HEADERS)
    assert decision.cacheable is True


# ---------------------------------------------------------------------------
# Rule 3: Multi-turn detection
# ---------------------------------------------------------------------------


def test_multi_turn_two_user_messages_bypasses():
    body = _body(messages=[
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
        {"role": "user", "content": "How are you?"},
    ])
    decision = check_policy(body, _NO_HEADERS)
    assert decision.cacheable is False
    assert decision.reason == BypassReason.MULTI_TURN


def test_multi_turn_user_assistant_pair_bypasses():
    body = _body(messages=[
        {"role": "user", "content": "First"},
        {"role": "assistant", "content": "Response"},
    ])
    decision = check_policy(body, _NO_HEADERS)
    assert decision.cacheable is False
    assert decision.reason == BypassReason.MULTI_TURN


def test_system_plus_single_user_is_not_multi_turn():
    body = _body(messages=[
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Single question"},
    ])
    decision = check_policy(body, _NO_HEADERS)
    assert decision.cacheable is True


def test_single_user_message_is_not_multi_turn():
    decision = check_policy(_body(messages=[{"role": "user", "content": "Hi"}]), _NO_HEADERS)
    assert decision.cacheable is True


# ---------------------------------------------------------------------------
# Rule 4: Temperature threshold
# ---------------------------------------------------------------------------


def test_temperature_above_threshold_bypasses():
    body = _body(temperature=0.9)
    decision = check_policy(body, _NO_HEADERS, max_temperature=0.3)
    assert decision.cacheable is False
    assert decision.reason == BypassReason.HIGH_TEMPERATURE


def test_temperature_at_threshold_is_cacheable():
    """Exactly at the threshold is still cacheable (strict >)."""
    body = _body(temperature=0.3)
    decision = check_policy(body, _NO_HEADERS, max_temperature=0.3)
    assert decision.cacheable is True


def test_temperature_below_threshold_is_cacheable():
    body = _body(temperature=0.1)
    decision = check_policy(body, _NO_HEADERS, max_temperature=0.3)
    assert decision.cacheable is True


def test_no_temperature_field_is_cacheable():
    """Absent temperature key must not trigger bypass."""
    decision = check_policy(_body(), _NO_HEADERS, max_temperature=0.3)
    assert decision.cacheable is True


def test_custom_max_temperature_respected():
    body = _body(temperature=0.5)
    # With a higher threshold the request should be cacheable.
    assert check_policy(body, _NO_HEADERS, max_temperature=0.7).cacheable is True
    # With a lower threshold it should bypass.
    assert check_policy(body, _NO_HEADERS, max_temperature=0.4).cacheable is False


# ---------------------------------------------------------------------------
# Rule 5: Volatile content regex
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "What is the news today?",
    "What happened yesterday?",
    "What will happen tomorrow?",
    "What is the latest update?",
    "What is currently the best model?",
    "What happened recently?",
    "What is happening right now?",
    "What should I do this week?",
    "Show me data for 2024-07-31",
    "What happened on July 31, 2024?",
    "What happened on Jul 31 2024?",
])
def test_volatile_patterns_bypass(text: str):
    body = _body(messages=[{"role": "user", "content": text}])
    decision = check_policy(body, _NO_HEADERS)
    assert decision.cacheable is False, f"Expected bypass for: {text!r}"
    assert decision.reason == BypassReason.VOLATILE_CONTENT


@pytest.mark.parametrize("text", [
    "What is the capital of France?",
    "Explain quantum entanglement.",
    "Write me a haiku about autumn.",
    "Who wrote Hamlet?",
    "How does TCP/IP work?",
])
def test_non_volatile_prompts_are_cacheable(text: str):
    body = _body(messages=[{"role": "user", "content": text}])
    decision = check_policy(body, _NO_HEADERS)
    assert decision.cacheable is True, f"Expected cacheable for: {text!r}"


def test_volatile_content_in_system_prompt_is_ignored():
    """Volatile words in system prompts must not trigger bypass — only user messages."""
    body = _body(messages=[
        {"role": "system", "content": "Today is a great day to help users."},
        {"role": "user", "content": "Explain relativity."},
    ])
    decision = check_policy(body, _NO_HEADERS)
    assert decision.cacheable is True


def test_custom_volatile_patterns_respected():
    custom_patterns = compile_patterns([r"\bsecret\b"])
    body_match = _body(messages=[{"role": "user", "content": "Tell me the secret."}])
    body_no_match = _body(messages=[{"role": "user", "content": "Tell me something."}])
    assert check_policy(body_match, _NO_HEADERS, volatile_patterns=custom_patterns).cacheable is False
    assert check_policy(body_no_match, _NO_HEADERS, volatile_patterns=custom_patterns).cacheable is True


def test_empty_volatile_patterns_list_skips_check():
    """Passing an empty list disables volatile-content checking entirely."""
    body = _body(messages=[{"role": "user", "content": "What is today's news?"}])
    decision = check_policy(body, _NO_HEADERS, volatile_patterns=[])
    # volatile check is disabled; other rules don't apply → cacheable
    assert decision.cacheable is True


# ---------------------------------------------------------------------------
# Rule ordering — bypass header and tool calls take priority
# ---------------------------------------------------------------------------


def test_bypass_header_takes_priority_over_temperature():
    body = _body(temperature=0.9)
    decision = check_policy(body, {"x-cache": "bypass"})
    assert decision.reason == BypassReason.BYPASS_HEADER


def test_tool_call_takes_priority_over_multi_turn():
    body = _body(
        messages=[
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B"},
        ],
        tools=[{"type": "function", "function": {"name": "fn"}}],
    )
    decision = check_policy(body, _NO_HEADERS)
    assert decision.reason == BypassReason.TOOL_CALL


# ---------------------------------------------------------------------------
# compile_patterns helper
# ---------------------------------------------------------------------------


def test_compile_patterns_returns_pattern_objects():
    patterns = compile_patterns([r"\bfoo\b", r"\bbar\b"])
    assert len(patterns) == 2
    assert all(isinstance(p, re.Pattern) for p in patterns)


def test_compile_patterns_case_insensitive():
    patterns = compile_patterns([r"\bfoo\b"])
    assert patterns[0].search("FOO is here")


def test_compile_patterns_empty_list():
    assert compile_patterns([]) == []
