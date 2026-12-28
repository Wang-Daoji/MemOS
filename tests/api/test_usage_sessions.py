"""Tests for UsageSession wiring in AddHandler and SearchHandler."""

from unittest.mock import MagicMock, patch

import pytest

from memos.api.handlers.add_handler import AddHandler
from memos.api.handlers.base_handler import HandlerDependencies
from memos.api.handlers.search_handler import SearchHandler
from memos.api.product_models import APIADDRequest, APISearchRequest, MemoryResponse, SearchResponse
from memos.context.context import set_request_context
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


def _add_handler():
    deps = HandlerDependencies(
        naive_mem_cube=MagicMock(),
        mem_reader=MagicMock(),
        mem_scheduler=MagicMock(),
        feedback_server=MagicMock(),
    )
    return AddHandler(deps)


def _search_handler():
    deps = HandlerDependencies(
        naive_mem_cube=MagicMock(),
        mem_scheduler=MagicMock(),
        searcher=MagicMock(),
        deepsearch_agent=MagicMock(),
    )
    return SearchHandler(deps)


def _add_req(**overrides):
    payload = {"user_id": "u1", "messages": [{"role": "user", "content": "hi"}]}
    payload.update(overrides)
    return APIADDRequest(**payload)


def _search_req(**overrides):
    payload = {"user_id": "u1", "query": "hello"}
    payload.update(overrides)
    return APISearchRequest(**payload)


class TestSearchRequestFields:
    def test_project_and_task_id_are_accepted(self):
        req = _search_req(project_id="proj", task_id="task")
        assert req.project_id == "proj"
        assert req.task_id == "task"

    def test_fields_are_optional(self):
        req = _search_req()
        assert req.project_id is None
        assert req.task_id is None


class TestAddHandlerSession:
    def test_opens_session_and_flushes_embedding_on_success(self, store):
        handler = _add_handler()

        def fake_add(req):
            session = UsageSession.current()
            assert session is not None
            record("embedding", "embed-1", input_tokens=12)
            return MemoryResponse(message="ok", data=[])

        with patch.object(handler, "_handle_add_memories", side_effect=fake_add):
            resp = handler.handle_add_memories(_add_req(project_id="proj", task_id="task"))

        assert resp.message == "ok"
        store.upsert.assert_called_once()
        records = store.upsert.call_args.args[0]
        assert len(records) == 1
        assert records[0]["stage"] == "embedding"
        assert records[0]["task_type"] == "add_message"
        assert records[0]["task_id"] == "task"
        assert records[0]["input_tokens"] == 12
        assert records[0]["status"] == "success"
        assert UsageSession.current() is None

    def test_marks_failed_on_exception(self, store):
        handler = _add_handler()
        with (
            patch.object(handler, "_handle_add_memories", side_effect=RuntimeError("boom")),
            pytest.raises(RuntimeError),
        ):
            handler.handle_add_memories(_add_req(project_id="proj", task_id="task"))
        store.upsert.assert_not_called()

    def test_marks_failed_when_usage_recorded_then_raises(self, store):
        handler = _add_handler()

        def fake_add(req):
            record("embedding", "embed-1", input_tokens=5)
            raise RuntimeError("boom")

        with (
            patch.object(handler, "_handle_add_memories", side_effect=fake_add),
            pytest.raises(RuntimeError),
        ):
            handler.handle_add_memories(_add_req(project_id="proj", task_id="task"))
        records = store.upsert.call_args.args[0]
        assert records[0]["status"] == "failed"
        assert UsageSession.current() is None

    def test_no_project_id_means_no_session(self, store):
        handler = _add_handler()
        seen = {}

        def fake_add(req):
            seen["session"] = UsageSession.current()
            return MemoryResponse(message="ok", data=[])

        with patch.object(handler, "_handle_add_memories", side_effect=fake_add):
            handler.handle_add_memories(_add_req())
        assert seen["session"] is None
        store.upsert.assert_not_called()


class TestSearchHandlerSession:
    def test_opens_session_and_maps_search_stages(self, store):
        handler = _search_handler()

        def fake_search(req):
            assert UsageSession.current() is not None
            record("embedding", "embed-1", input_tokens=8)
            record("rerank", "rerank-1", input_tokens=20, estimated=True)
            record("llm", "llm-1", input_tokens=30, cached_tokens=4, output_tokens=6)
            return SearchResponse(message="ok", data={})

        with patch.object(handler, "_handle_search_memories", side_effect=fake_search):
            resp = handler.handle_search_memories(_search_req(project_id="proj", task_id="task"))

        assert resp.message == "ok"
        records = {r["stage"]: r for r in store.upsert.call_args.args[0]}
        assert set(records) == {"embedding", "rerank", "search_llm"}
        assert records["search_llm"]["cached_tokens"] == 4
        assert records["rerank"]["token_accuracy"] == "estimated"
        assert all(r["task_type"] == "search_memory" for r in records.values())
        assert all(r["status"] == "success" for r in records.values())
        assert UsageSession.current() is None

    def test_generates_task_id_when_missing(self, store):
        handler = _search_handler()

        def fake_search(req):
            record("embedding", "embed-1", input_tokens=1)
            return SearchResponse(message="ok", data={})

        with patch.object(handler, "_handle_search_memories", side_effect=fake_search):
            handler.handle_search_memories(_search_req(project_id="proj"))

        records = store.upsert.call_args.args[0]
        assert records[0]["task_id"]

    def test_marks_failed_on_exception(self, store):
        handler = _search_handler()

        def fake_search(req):
            record("embedding", "embed-1", input_tokens=1)
            raise RuntimeError("search failed")

        with (
            patch.object(handler, "_handle_search_memories", side_effect=fake_search),
            pytest.raises(RuntimeError),
        ):
            handler.handle_search_memories(_search_req(project_id="proj", task_id="t"))
        assert store.upsert.call_args.args[0][0]["status"] == "failed"

    def test_no_project_id_means_no_session(self, store):
        handler = _search_handler()
        seen = {}

        def fake_search(req):
            seen["session"] = UsageSession.current()
            return SearchResponse(message="ok", data={})

        with patch.object(handler, "_handle_search_memories", side_effect=fake_search):
            handler.handle_search_memories(_search_req())
        assert seen["session"] is None
        store.upsert.assert_not_called()
