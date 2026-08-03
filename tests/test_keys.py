"""Unit tests for proxy.cache.keys — normalization and hash key generation."""

from __future__ import annotations

import pytest

from proxy.cache.keys import make_exact_key, make_namespace, normalize_messages


# ---------------------------------------------------------------------------
# normalize_messages
# ---------------------------------------------------------------------------


def test_normalize_strips_whitespace():
    messages = [{"role": "user", "content": "  hello world  "}]
    normalized = normalize_messages(messages)
    assert normalized[0]["content"] == "hello world"


def test_normalize_preserves_role():
    messages = [{"role": "assistant", "content": "Hi"}]
    assert normalize_messages(messages)[0]["role"] == "assistant"


def test_normalize_includes_name_when_present():
    messages = [{"role": "user", "content": "Hi", "name": "alice"}]
    norm = normalize_messages(messages)
    assert norm[0]["name"] == "alice"


def test_normalize_excludes_extra_fields():
    messages = [{"role": "user", "content": "Hi", "refusal": None, "internal_id": 42}]
    norm = normalize_messages(messages)
    assert "refusal" not in norm[0]
    assert "internal_id" not in norm[0]


def test_normalize_none_content():
    messages = [{"role": "assistant", "content": None}]
    norm = normalize_messages(messages)
    assert norm[0]["content"] is None


# ---------------------------------------------------------------------------
# make_namespace
# ---------------------------------------------------------------------------


_BASE_BODY = {
    "model": "gpt-4o-mini",
    "messages": [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
    ],
}


def test_namespace_is_deterministic():
    ns1 = make_namespace(_BASE_BODY)
    ns2 = make_namespace(_BASE_BODY)
    assert ns1 == ns2


def test_namespace_is_hex_string():
    ns = make_namespace(_BASE_BODY)
    assert len(ns) == 64
    int(ns, 16)  # raises ValueError if not valid hex


def test_namespace_changes_with_model():
    body_a = {**_BASE_BODY, "model": "gpt-4o"}
    body_b = {**_BASE_BODY, "model": "gpt-4o-mini"}
    assert make_namespace(body_a) != make_namespace(body_b)


def test_namespace_changes_with_system_prompt():
    body_a = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Hi"}],
    }
    body_b = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "system", "content": "Be verbose."}, {"role": "user", "content": "Hi"}],
    }
    assert make_namespace(body_a) != make_namespace(body_b)


def test_namespace_same_regardless_of_user_message():
    """Different user messages with the same model/system prompt → same namespace."""
    body_a = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ],
    }
    body_b = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Goodbye"},
        ],
    }
    assert make_namespace(body_a) == make_namespace(body_b)


def test_namespace_changes_with_auth_key():
    ns_a = make_namespace(_BASE_BODY, auth_key="Bearer sk-alice")
    ns_b = make_namespace(_BASE_BODY, auth_key="Bearer sk-bob")
    assert ns_a != ns_b


def test_namespace_empty_auth_key_is_stable():
    assert make_namespace(_BASE_BODY, auth_key="") == make_namespace(_BASE_BODY, auth_key="")


def test_namespace_strips_system_prompt_whitespace():
    body_a = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "system", "content": "  hello  "}, {"role": "user", "content": "Hi"}],
    }
    body_b = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "system", "content": "hello"}, {"role": "user", "content": "Hi"}],
    }
    assert make_namespace(body_a) == make_namespace(body_b)


def test_namespace_changes_with_tools():
    body_no_tools = {**_BASE_BODY}
    body_with_tools = {
        **_BASE_BODY,
        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
    }
    assert make_namespace(body_no_tools) != make_namespace(body_with_tools)


# ---------------------------------------------------------------------------
# make_exact_key
# ---------------------------------------------------------------------------


def test_exact_key_format():
    ns = make_namespace(_BASE_BODY)
    key = make_exact_key(ns, _BASE_BODY)
    assert key.startswith("cache:exact:")
    assert len(key) == len("cache:exact:") + 64


def test_exact_key_is_deterministic():
    ns = make_namespace(_BASE_BODY)
    assert make_exact_key(ns, _BASE_BODY) == make_exact_key(ns, _BASE_BODY)


def test_exact_key_changes_with_different_messages():
    ns = make_namespace(_BASE_BODY)
    body_b = {
        **_BASE_BODY,
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Goodbye"},
        ],
    }
    assert make_exact_key(ns, _BASE_BODY) != make_exact_key(ns, body_b)


def test_exact_key_same_after_whitespace_normalization():
    ns = make_namespace(_BASE_BODY)
    body_padded = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "  Hello  "},
        ],
    }
    assert make_exact_key(ns, _BASE_BODY) == make_exact_key(ns, body_padded)


def test_exact_key_changes_with_temperature():
    ns = make_namespace(_BASE_BODY)
    body_hot = {**_BASE_BODY, "temperature": 0.9}
    body_cold = {**_BASE_BODY, "temperature": 0.0}
    assert make_exact_key(ns, body_hot) != make_exact_key(ns, body_cold)


def test_exact_key_excludes_system_message_from_messages():
    """System messages must not appear in the exact key (they're in namespace)."""
    ns = make_namespace(_BASE_BODY)
    body_no_system = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    # The user message is the same in both; the only difference is a system
    # message that is captured in the namespace, not the exact key.
    assert make_exact_key(ns, _BASE_BODY) == make_exact_key(ns, body_no_system)
