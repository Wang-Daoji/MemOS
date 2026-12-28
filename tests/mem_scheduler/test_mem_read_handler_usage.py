"""Tests for async extract usage session wiring in MemReadMessageHandler."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from memos.context.context import set_request_context
from memos.mem_scheduler.task_schedule_modules.handlers.mem_read_handler import (
    MemReadMessageHandler,
)
from memos.usage.meter import record
from memos.usage.session import UsageSession


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("TASK_USAGE_ENABLED", "true")
    set_request_context(None)
    yield
    set_request_context(None)


@pytest.fixture
def store():
    fake = MagicMock()
    with patch("memos.usage.session.get_task_usage_store", return_value=fake):
        yield fake


def _handler():
    return MemReadMessageHandler.__new__(MemReadMessageHandler)


def _call(handler, **kwargs):
    params = {
        "mem_ids": ["m1"],
        "user_id": "u1",
        "mem_cube_id": "c1",
        "text_mem": MagicMock(),
        "user_name": "u1",
        "task_id": "task-1",
        "user_context": SimpleNamespace(project_id="proj-1"),
    }
    params.update(kwargs)
    handler._process_memories_with_reader(**params)


class TestMemReadUsageSession:
    def test_records_extract_stage_under_add_message(self, store):
        handler = _handler()

        def fake_impl(**kwargs):
            record("llm", "extract-model", input_tokens=100, cached_tokens=10, output_tokens=20)

        with patch.object(handler, "_process_memories_with_reader_impl", side_effect=fake_impl):
            _call(handler)

        records = store.upsert.call_args.args[0]
        assert len(records) == 1
        record_ = records[0]
        assert record_["task_type"] == "add_message"
        assert record_["stage"] == "extract"
        assert record_["project_id"] == "proj-1"
        assert record_["task_id"] == "task-1"
        assert record_["input_tokens"] == 100
        assert record_["status"] == "success"
        assert UsageSession.current() is None

    def test_impl_marks_failed_sets_status_failed(self, store):
        handler = _handler()

        def fake_impl(**kwargs):
            record("llm", "extract-model")
            UsageSession.current().mark_failed()

        with patch.object(handler, "_process_memories_with_reader_impl", side_effect=fake_impl):
            _call(handler)

        record_ = store.upsert.call_args.args[0][0]
        assert record_["status"] == "failed"
        assert record_["token_accuracy"] == "unavailable"
        assert record_["input_tokens"] is None

    def test_impl_raises_sets_status_failed(self, store):
        handler = _handler()

        def fake_impl(**kwargs):
            record("llm", "extract-model", input_tokens=1, cached_tokens=0, output_tokens=1)
            raise RuntimeError("boom")

        with (
            patch.object(handler, "_process_memories_with_reader_impl", side_effect=fake_impl),
            pytest.raises(RuntimeError),
        ):
            _call(handler)

        assert store.upsert.call_args.args[0][0]["status"] == "failed"

    def test_no_project_id_means_no_session(self, store):
        handler = _handler()
        seen = {}

        def fake_impl(**kwargs):
            seen["session"] = UsageSession.current()

        with patch.object(handler, "_process_memories_with_reader_impl", side_effect=fake_impl):
            _call(handler, user_context=None)
        assert seen["session"] is None
        store.upsert.assert_not_called()

    def test_missing_task_id_generates_one(self, store):
        handler = _handler()

        def fake_impl(**kwargs):
            record("llm", "extract-model", input_tokens=1, cached_tokens=0, output_tokens=1)

        with patch.object(handler, "_process_memories_with_reader_impl", side_effect=fake_impl):
            _call(handler, task_id=None)
        assert store.upsert.call_args.args[0][0]["task_id"]
