"""Tests for provider metering helpers: usage extraction and record dispatch."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from memos.usage import meter
from memos.usage.meter import (
    extract_llm_usage,
    record,
    record_embedding_usage,
    record_llm_usage,
    record_rerank_usage,
)


def test_extract_chat_completions_usage():
    usage = SimpleNamespace(
        prompt_tokens=120,
        completion_tokens=30,
        prompt_tokens_details=SimpleNamespace(cached_tokens=40),
    )
    assert extract_llm_usage(usage) == (120, 40, 30)


def test_extract_chat_completions_without_cache_details_defaults_zero():
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=2, prompt_tokens_details=None)
    assert extract_llm_usage(usage) == (10, 0, 2)


def test_extract_responses_usage():
    usage = SimpleNamespace(
        input_tokens=50,
        output_tokens=8,
        input_tokens_details=SimpleNamespace(cached_tokens=5),
    )
    assert extract_llm_usage(usage) == (50, 5, 8)


def test_extract_deepseek_cache_alias():
    usage = SimpleNamespace(prompt_tokens=80, completion_tokens=9, prompt_cache_hit_tokens=20)
    assert extract_llm_usage(usage) == (80, 20, 9)


def test_extract_supports_dict_payload():
    usage = {
        "prompt_tokens": 12,
        "completion_tokens": 3,
        "prompt_tokens_details": {"cached_tokens": 4},
    }
    assert extract_llm_usage(usage) == (12, 4, 3)


def test_extract_returns_none_for_missing_usage():
    assert extract_llm_usage(None) is None
    assert extract_llm_usage(SimpleNamespace()) is None
    assert extract_llm_usage(SimpleNamespace(prompt_tokens=None, completion_tokens=None)) is None


def test_extract_ignores_non_integer_tokens():
    usage = SimpleNamespace(prompt_tokens=True, completion_tokens=None)
    assert extract_llm_usage(usage) is None


def test_record_is_noop_without_session():
    with patch.object(meter.UsageSession, "current", return_value=None):
        record("llm", "m", input_tokens=1)


def test_record_swallows_session_errors():
    session = SimpleNamespace(record=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with patch.object(meter.UsageSession, "current", return_value=session):
        record("llm", "m", input_tokens=1)


class _Recorder:
    def __init__(self):
        self.calls = []

    def record(self, kind, model, **kwargs):
        self.calls.append((kind, model, kwargs))


def _with_recorder():
    rec = _Recorder()
    return rec, patch.object(meter.UsageSession, "current", return_value=rec)


def test_record_llm_usage_with_usage():
    rec, patcher = _with_recorder()
    with patcher:
        record_llm_usage(
            "m1",
            SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=4,
                prompt_tokens_details=SimpleNamespace(cached_tokens=2),
            ),
        )
    assert rec.calls == [
        (
            "llm",
            "m1",
            {"input_tokens": 10, "output_tokens": 4, "cached_tokens": 2, "estimated": False},
        )
    ]


def test_record_llm_usage_without_usage_marks_missing():
    rec, patcher = _with_recorder()
    with patcher:
        record_llm_usage("m1", None)
    assert rec.calls == [
        (
            "llm",
            "m1",
            {
                "input_tokens": None,
                "output_tokens": None,
                "cached_tokens": None,
                "estimated": False,
            },
        )
    ]


def test_record_embedding_usage_uses_reported_tokens():
    rec, patcher = _with_recorder()
    with patcher:
        record_embedding_usage("e1", SimpleNamespace(prompt_tokens=15), ["a", "b"])
    assert rec.calls == [
        (
            "embedding",
            "e1",
            {"input_tokens": 15, "output_tokens": None, "cached_tokens": None, "estimated": False},
        )
    ]


def test_record_embedding_usage_estimates_when_missing():
    rec, patcher = _with_recorder()
    with patcher, patch.object(meter, "_estimate_tokens", return_value=42):
        record_embedding_usage("e1", None, ["a", "b"])
    assert rec.calls == [
        (
            "embedding",
            "e1",
            {"input_tokens": 42, "output_tokens": None, "cached_tokens": None, "estimated": True},
        )
    ]


def test_record_rerank_usage_estimates_query_and_documents():
    rec, patcher = _with_recorder()
    with patcher, patch.object(meter, "_estimate_tokens", return_value=77) as estimate:
        record_rerank_usage("r1", None, "query", ["d1", "d2"])
    estimate.assert_called_once_with(["query", "d1", "d2"])
    assert rec.calls == [
        (
            "rerank",
            "r1",
            {"input_tokens": 77, "output_tokens": None, "cached_tokens": None, "estimated": True},
        )
    ]


def test_record_rerank_usage_uses_reported_usage():
    rec, patcher = _with_recorder()
    with patcher:
        record_rerank_usage("r1", {"input_tokens": 9}, "q", ["d"])
    assert rec.calls == [
        (
            "rerank",
            "r1",
            {"input_tokens": 9, "output_tokens": None, "cached_tokens": None, "estimated": False},
        )
    ]


def test_estimate_tokens_positive_for_nonempty_text():
    assert meter._estimate_tokens(["hello world"]) > 0
    assert meter._estimate_tokens([]) == 0


@pytest.mark.parametrize("estimated_kwarg_key", ["input_tokens"])
def test_record_llm_dict_usage(estimated_kwarg_key):
    rec, patcher = _with_recorder()
    with patcher:
        record_llm_usage("m", {"prompt_tokens": 3, "completion_tokens": 1})
    assert rec.calls[0][2]["input_tokens"] == 3
    assert rec.calls[0][2]["output_tokens"] == 1
