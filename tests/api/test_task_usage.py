"""Tests for the POST /product/list/task_usage endpoint and its models."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from fastapi.testclient import TestClient

from memos.api.handlers.task_usage_handler import handle_list_task_usage
from memos.api.product_models import TaskUsageItem, TaskUsageListRequest


@pytest.fixture(scope="module")
def app():
    mock_components = {
        "graph_db": MagicMock(),
        "mem_reader": MagicMock(),
        "llm": MagicMock(),
        "embedder": MagicMock(),
        "reranker": MagicMock(),
        "internet_retriever": MagicMock(),
        "memory_manager": MagicMock(),
        "default_cube_config": MagicMock(),
        "mos_server": MagicMock(),
        "mem_scheduler": MagicMock(),
        "feedback_server": MagicMock(),
        "naive_mem_cube": MagicMock(),
        "searcher": MagicMock(),
        "api_module": MagicMock(),
        "vector_db": None,
        "pref_extractor": None,
        "pref_adder": None,
        "pref_retriever": None,
        "pref_mem": None,
        "online_bot": None,
        "chat_llms": MagicMock(),
        "redis_client": MagicMock(),
        "deepsearch_agent": MagicMock(),
    }
    with patch("memos.api.handlers.init_server", return_value=mock_components):
        from memos.api import server_api

        yield server_api.app


@pytest.fixture
def client(app):
    return TestClient(app)


def _item(stage, **overrides):
    item = {
        "usage_id": "uid-1",
        "task_id": "task-1",
        "task_type": "add_message",
        "stage": stage,
        "started_at": "2026-12-24T16:32:00+08:00",
        "status": "success",
        "models": ["m1"],
        "input_tokens": 100,
        "cached_tokens": 0,
        "output_tokens": 10,
        "token_accuracy": "exact",
    }
    item.update(overrides)
    return item


class TestTaskUsageListRequestValidation:
    def test_minimal_valid(self):
        req = TaskUsageListRequest(project_id="proj")
        assert req.page == 1
        assert req.size == 10
        assert req.task_type is None

    @pytest.mark.parametrize("size", [0, 51])
    def test_size_bounds(self, size):
        with pytest.raises(ValueError):
            TaskUsageListRequest(project_id="proj", size=size)

    def test_page_bounds(self):
        with pytest.raises(ValueError):
            TaskUsageListRequest(project_id="proj", page=0)

    def test_missing_project_id(self):
        with pytest.raises(ValueError):
            TaskUsageListRequest()

    @pytest.mark.parametrize("field", ["task_type", "status"])
    def test_enum_validation(self, field):
        with pytest.raises(ValueError):
            TaskUsageListRequest(project_id="proj", **{field: "bogus"})

    def test_timezone_required(self):
        with pytest.raises(ValueError):
            TaskUsageListRequest(project_id="proj", start_time="2026-12-01T00:00:00")
        with pytest.raises(ValueError):
            TaskUsageListRequest(project_id="proj", end_time="2026-12-01T00:00:00")

    def test_start_after_end_rejected(self):
        with pytest.raises(ValueError):
            TaskUsageListRequest(
                project_id="proj",
                start_time="2026-12-02T00:00:00+08:00",
                end_time="2026-12-01T00:00:00+08:00",
            )

    def test_equal_start_and_end_allowed(self):
        req = TaskUsageListRequest(
            project_id="proj",
            start_time="2026-12-01T00:00:00+08:00",
            end_time="2026-12-01T00:00:00+08:00",
        )
        assert req.start_time == req.end_time

    def test_timezone_parsed(self):
        req = TaskUsageListRequest(project_id="proj", start_time="2026-12-01T00:00:00+08:00")
        assert req.start_time.utcoffset() is not None


class TestTaskUsageItemSerialization:
    @pytest.mark.parametrize("stage", ["extract", "search_llm"])
    def test_llm_stage_keeps_cached_and_output_even_when_null(self, stage):
        item = TaskUsageItem(**_item(stage, cached_tokens=None, output_tokens=None))
        data = item.model_dump()
        assert "cached_tokens" in data and data["cached_tokens"] is None
        assert "output_tokens" in data and data["output_tokens"] is None

    @pytest.mark.parametrize("stage", ["embedding", "rerank"])
    def test_non_llm_stage_drops_cached_and_output(self, stage):
        item = TaskUsageItem(**_item(stage))
        data = item.model_dump()
        assert "cached_tokens" not in data
        assert "output_tokens" not in data
        assert data["input_tokens"] == 100


class TestHandleListTaskUsage:
    def test_builds_response_and_pages(self):
        store = MagicMock()
        store.query.return_value = (
            [_item("rerank", task_type="search_memory", token_accuracy="estimated")],
            5,
        )
        with patch(
            "memos.api.handlers.task_usage_handler.get_task_usage_store", return_value=store
        ):
            resp = handle_list_task_usage(TaskUsageListRequest(project_id="proj", page=2, size=4))
        store.query.assert_called_once()
        filters = store.query.call_args.args[0]
        assert filters["project_id"] == "proj"
        assert filters["task_type"] is None
        assert store.query.call_args.kwargs == {"page": 2, "size": 4}
        assert resp.code == 200
        assert resp.data.current == 2
        assert resp.data.size == 4
        assert resp.data.total == 5
        assert resp.data.pages == 2
        assert len(resp.data.items) == 1

    def test_empty_result_has_zero_pages(self):
        store = MagicMock()
        store.query.return_value = ([], 0)
        with patch(
            "memos.api.handlers.task_usage_handler.get_task_usage_store", return_value=store
        ):
            resp = handle_list_task_usage(TaskUsageListRequest(project_id="proj"))
        assert resp.data.total == 0
        assert resp.data.pages == 0
        assert resp.data.items == []


class TestTaskUsageEndpoint:
    @pytest.fixture
    def mock_store(self):
        store = MagicMock()
        with patch(
            "memos.api.handlers.task_usage_handler.get_task_usage_store", return_value=store
        ):
            yield store

    def test_success_response_shape(self, client, mock_store):
        mock_store.query.return_value = (
            [
                _item("rerank", task_type="search_memory", token_accuracy="estimated"),
                _item("extract", cached_tokens=1200, output_tokens=360),
            ],
            5,
        )
        resp = client.post(
            "/product/list/task_usage",
            json={"project_id": "proj", "page": 1, "size": 4},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["code"] == 200
        assert body["data"]["current"] == 1
        assert body["data"]["size"] == 4
        assert body["data"]["total"] == 5
        assert body["data"]["pages"] == 2
        rerank, extract = body["data"]["items"]
        assert "cached_tokens" not in rerank
        assert "output_tokens" not in rerank
        assert rerank["input_tokens"] == 100
        assert extract["cached_tokens"] == 1200
        assert extract["output_tokens"] == 360

    def test_validation_error_returns_422(self, client, mock_store):
        resp = client.post(
            "/product/list/task_usage",
            json={
                "project_id": "proj",
                "start_time": "2026-12-02T00:00:00+08:00",
                "end_time": "2026-12-01T00:00:00+08:00",
            },
        )
        assert resp.status_code == 422
        body = resp.json()
        assert body["code"] == 422
        assert body["data"] is None
        mock_store.query.assert_not_called()

    def test_size_over_limit_returns_422(self, client, mock_store):
        resp = client.post("/product/list/task_usage", json={"project_id": "proj", "size": 51})
        assert resp.status_code == 422
        assert resp.json()["code"] == 422

    def test_naive_time_returns_422(self, client, mock_store):
        resp = client.post(
            "/product/list/task_usage",
            json={"project_id": "proj", "start_time": "2026-12-01T00:00:00"},
        )
        assert resp.status_code == 422

    def test_store_error_returns_500(self, app, mock_store):
        mock_store.query.side_effect = RuntimeError("db down")
        client = TestClient(app, raise_server_exceptions=False)
        resp = client.post("/product/list/task_usage", json={"project_id": "proj"})
        assert resp.status_code == 500
        assert resp.json()["code"] == 500


def test_list_task_usage_request_dumped_filters():
    req = TaskUsageListRequest(
        project_id="proj",
        start_time="2026-12-01T00:00:00+08:00",
        end_time="2027-01-01T00:00:00+08:00",
        model="m1",
    )
    assert req.start_time.tzinfo is not None
    assert req.end_time.astimezone(timezone.utc) == datetime(
        2026, 12, 31, 16, 0, tzinfo=timezone.utc
    )
