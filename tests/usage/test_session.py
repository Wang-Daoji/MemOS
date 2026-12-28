"""Tests for UsageSession accumulation, stage mapping and record building."""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from memos.context.context import set_request_context
from memos.usage.session import (
    SESSION_CONTEXT_KEY,
    STAGE_EMBEDDING,
    STAGE_EXTRACT,
    STAGE_RERANK,
    STAGE_SEARCH_LLM,
    TASK_TYPE_ADD,
    TASK_TYPE_SEARCH,
    UsageSession,
    build_usage_id,
)


@pytest.fixture(autouse=True)
def _clean_context(monkeypatch):
    monkeypatch.setenv("TASK_USAGE_ENABLED", "true")
    set_request_context(None)
    yield
    set_request_context(None)


def test_build_usage_id_is_deterministic_and_stage_scoped():
    a = build_usage_id("p1", "t1", STAGE_EXTRACT)
    assert a == build_usage_id("p1", "t1", STAGE_EXTRACT)
    assert a != build_usage_id("p1", "t1", STAGE_EMBEDDING)
    assert a != build_usage_id("p2", "t1", STAGE_EXTRACT)
    assert a != build_usage_id("p1", "t2", STAGE_EXTRACT)


def test_open_returns_none_without_project_id():
    assert UsageSession.open(None, "t1", TASK_TYPE_ADD) is None
    assert UsageSession.open("", "t1", TASK_TYPE_ADD) is None
    assert UsageSession.current() is None


def test_open_returns_none_when_disabled(monkeypatch):
    monkeypatch.setenv("TASK_USAGE_ENABLED", "false")
    assert UsageSession.open("proj", "t1", TASK_TYPE_ADD) is None


def test_open_generates_task_id_when_missing():
    session = UsageSession.open("proj", None, TASK_TYPE_SEARCH)
    assert session is not None
    assert session.task_id
    assert UsageSession.current() is session


def test_open_keeps_given_task_id():
    session = UsageSession.open("proj", "task-123", TASK_TYPE_ADD)
    assert session.task_id == "task-123"


def test_add_session_maps_llm_to_extract_and_embedding():
    session = UsageSession("proj", "task", TASK_TYPE_ADD)
    session.record("llm", "model-a", input_tokens=100, cached_tokens=20, output_tokens=10)
    session.record("llm", "model-a", input_tokens=50, cached_tokens=0, output_tokens=5)
    session.record("llm", "model-b", input_tokens=50, cached_tokens=5, output_tokens=5)
    session.record("embedding", "embed-a", input_tokens=30)
    # add never calls rerank; such a call is ignored
    session.record("rerank", "rerank-a", input_tokens=999, estimated=True)

    records = {r["stage"]: r for r in session.build_records()}

    assert set(records) == {STAGE_EXTRACT, STAGE_EMBEDDING}
    extract = records[STAGE_EXTRACT]
    assert extract["models"] == ["model-a", "model-b"]
    assert extract["input_tokens"] == 200
    assert extract["cached_tokens"] == 25
    assert extract["output_tokens"] == 20
    assert extract["token_accuracy"] == "exact"
    assert extract["task_type"] == TASK_TYPE_ADD
    assert extract["status"] == "success"
    assert extract["usage_id"] == build_usage_id("proj", "task", STAGE_EXTRACT)

    embedding = records[STAGE_EMBEDDING]
    assert embedding["models"] == ["embed-a"]
    assert embedding["input_tokens"] == 30
    assert embedding["cached_tokens"] is None
    assert embedding["output_tokens"] is None
    assert embedding["token_accuracy"] == "exact"


def test_llm_accuracy_partial_and_unavailable():
    session = UsageSession("proj", "task", TASK_TYPE_ADD)
    session.record("llm", "m1", input_tokens=100, cached_tokens=0, output_tokens=5)
    session.record("llm", "m1")  # no usage reported
    session.record("llm", "m2")  # no usage reported

    record = session.build_records()[0]
    assert record["token_accuracy"] == "partial"
    assert record["input_tokens"] == 100
    assert record["models"] == ["m1", "m2"]


def test_llm_all_missing_usage_is_unavailable_with_null_tokens():
    session = UsageSession("proj", "task", TASK_TYPE_SEARCH)
    session.record("llm", "m1")
    session.record("llm", "m2")

    record = session.build_records()[0]
    assert record["stage"] == STAGE_SEARCH_LLM
    assert record["input_tokens"] is None
    assert record["cached_tokens"] is None
    assert record["output_tokens"] is None
    assert record["token_accuracy"] == "unavailable"


def test_search_session_maps_all_stages():
    session = UsageSession("proj", "task", TASK_TYPE_SEARCH)
    session.record("embedding", "embed", input_tokens=10)
    session.record("llm", "llm", input_tokens=20, cached_tokens=3, output_tokens=4)
    session.record("rerank", "rerank", input_tokens=300, estimated=True)

    records = {r["stage"]: r for r in session.build_records()}
    assert set(records) == {STAGE_EMBEDDING, STAGE_SEARCH_LLM, STAGE_RERANK}
    assert records[STAGE_RERANK]["input_tokens"] == 300
    assert records[STAGE_RERANK]["cached_tokens"] is None
    assert records[STAGE_RERANK]["output_tokens"] is None
    assert records[STAGE_RERANK]["token_accuracy"] == "estimated"


@pytest.mark.parametrize(
    ("estimated_flags", "expected"),
    [
        ([False], "exact"),
        ([True], "estimated"),
        ([False, True], "estimated"),
    ],
)
def test_embedding_accuracy(estimated_flags, expected):
    session = UsageSession("proj", "task", TASK_TYPE_ADD)
    for estimated in estimated_flags:
        session.record("embedding", "e", input_tokens=5, estimated=estimated)
    record = session.build_records()[0]
    assert record["token_accuracy"] == expected
    assert record["input_tokens"] == 5 * len(estimated_flags)


def test_no_calls_produces_no_records():
    session = UsageSession("proj", "task", TASK_TYPE_SEARCH)
    assert session.build_records() == []


def test_started_at_is_time_of_first_call_per_stage():
    session = UsageSession("proj", "task", TASK_TYPE_SEARCH)
    before = datetime.now(tz=timezone.utc) - timedelta(seconds=1)
    session.record("embedding", "e", input_tokens=1)
    first_embedding = session.build_records()[0]["started_at"]
    session.record("llm", "l", input_tokens=1, cached_tokens=0, output_tokens=1)
    session.record("embedding", "e", input_tokens=1)
    records = {r["stage"]: r for r in session.build_records()}
    assert records[STAGE_EMBEDDING]["started_at"] == first_embedding
    assert records[STAGE_EMBEDDING]["started_at"] >= before


def test_duplicate_models_are_deduped():
    session = UsageSession("proj", "task", TASK_TYPE_ADD)
    session.record("embedding", "e", input_tokens=1)
    session.record("embedding", "e", input_tokens=1)
    assert session.build_records()[0]["models"] == ["e"]


def test_finish_writes_records_and_unregisters_session():
    session = UsageSession.open("proj", "task", TASK_TYPE_ADD)
    session.record("embedding", "e", input_tokens=7)
    store = MagicMock()
    with patch("memos.usage.session.get_task_usage_store", return_value=store):
        records = session.finish()
    store.upsert.assert_called_once()
    written = store.upsert.call_args.args[0]
    assert len(written) == 1
    assert written[0]["input_tokens"] == 7
    assert records == written
    assert UsageSession.current() is None


def test_finish_swallows_store_errors():
    session = UsageSession.open("proj", "task", TASK_TYPE_ADD)
    session.record("embedding", "e", input_tokens=7)
    store = MagicMock()
    store.upsert.side_effect = RuntimeError("db down")
    with patch("memos.usage.session.get_task_usage_store", return_value=store):
        records = session.finish()
    assert len(records) == 1
    assert UsageSession.current() is None


def test_finish_without_records_does_not_touch_store():
    session = UsageSession.open("proj", "task", TASK_TYPE_ADD)
    store = MagicMock()
    with patch("memos.usage.session.get_task_usage_store", return_value=store):
        assert session.finish() == []
    store.upsert.assert_not_called()
    assert UsageSession.current() is None


def test_finish_status_failed():
    session = UsageSession.open("proj", "task", TASK_TYPE_ADD)
    session.record("llm", "m", input_tokens=1, cached_tokens=0, output_tokens=1)
    store = MagicMock()
    with patch("memos.usage.session.get_task_usage_store", return_value=store):
        session.finish("failed")
    assert store.upsert.call_args.args[0][0]["status"] == "failed"


def test_mark_failed():
    session = UsageSession("proj", "task", TASK_TYPE_ADD)
    assert session.failed is False
    session.mark_failed()
    assert session.failed is True


def test_session_context_key_constant():
    assert SESSION_CONTEXT_KEY == "usage_session"
