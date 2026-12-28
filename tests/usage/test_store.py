"""Tests for the MySQL usage store: SQL building, row mapping and gating."""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from memos.usage import store as store_module
from memos.usage.store import TaskUsageStore, get_task_usage_store, is_usage_enabled


MYSQL_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "username": "root",
    "password": "secret",
    "database": "memos_users",
    "charset": "utf8mb4",
}


def _record(**overrides):
    record = {
        "usage_id": "uid-1",
        "project_id": "proj-1",
        "task_id": "task-1",
        "task_type": "search_memory",
        "stage": "rerank",
        "started_at": datetime(2026, 12, 24, 8, 40, 1, tzinfo=timezone.utc),
        "status": "success",
        "models": ["rerank-model-v1"],
        "input_tokens": 960,
        "cached_tokens": None,
        "output_tokens": None,
        "token_accuracy": "estimated",
    }
    record.update(overrides)
    return record


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, False),
        ("false", False),
        ("0", False),
        ("true", True),
        ("TRUE", True),
        ("1", True),
        ("yes", True),
        ("on", True),
    ],
)
def test_is_usage_enabled(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("TASK_USAGE_ENABLED", raising=False)
    else:
        monkeypatch.setenv("TASK_USAGE_ENABLED", value)
    assert is_usage_enabled() is expected


def test_table_name_validation():
    with pytest.raises(ValueError):
        TaskUsageStore(MYSQL_CONFIG, table="bad name; drop", enabled=True)
    store = TaskUsageStore(MYSQL_CONFIG, table="custom_usage", enabled=True)
    assert store.table == "custom_usage"


def test_table_name_from_env(monkeypatch):
    monkeypatch.setenv("TASK_USAGE_MYSQL_TABLE", "env_table")
    store = TaskUsageStore(MYSQL_CONFIG, enabled=True)
    assert store.table == "env_table"


def test_build_upsert_statement_single_and_multi_row():
    store = TaskUsageStore(MYSQL_CONFIG, enabled=True)
    sql, params = store.build_upsert_statement([_record(), _record(usage_id="uid-2")])

    assert "INSERT INTO `task_token_usage`" in sql
    assert "ON DUPLICATE KEY UPDATE" in sql
    assert "JSON_CONTAINS" in sql and "JSON_MERGE_PRESERVE" in sql
    assert "LEAST(started_at, VALUES(started_at))" in sql
    assert "status     = VALUES(status)" in sql
    assert "VALUES (:r0_usage_id, :r0_project_id" in sql
    assert "(:r1_usage_id, :r1_project_id" in sql
    assert params["r0_usage_id"] == "uid-1"
    assert params["r0_models"] == '["rerank-model-v1"]'
    assert params["r0_started_at"] == datetime(2026, 12, 24, 8, 40, 1)
    assert params["r1_usage_id"] == "uid-2"


def test_build_upsert_statement_converts_started_at_to_utc_naive():
    store = TaskUsageStore(MYSQL_CONFIG, enabled=True)
    cst = timezone(timedelta(hours=8))
    _, params = store.build_upsert_statement(
        [_record(started_at=datetime(2026, 12, 24, 16, 40, 1, tzinfo=cst))]
    )
    assert params["r0_started_at"] == datetime(2026, 12, 24, 8, 40, 1)


def test_build_query_statements_filters_and_paging():
    store = TaskUsageStore(MYSQL_CONFIG, enabled=True)
    cst = timezone(timedelta(hours=8))
    start = datetime(2026, 12, 1, 0, 0, tzinfo=cst)
    end = datetime(2027, 1, 1, 0, 0, tzinfo=cst)
    count_sql, select_sql, params = store.build_query_statements(
        {
            "project_id": "proj-1",
            "task_type": "add_message",
            "status": "success",
            "start_time": start,
            "end_time": end,
            "model": "extract-model-v1",
        },
        page=3,
        size=20,
    )

    for clause in (
        "project_id = :project_id",
        "task_type = :task_type",
        "status = :status",
        "started_at >= :start_time",
        "started_at < :end_time",
        "JSON_CONTAINS(models, JSON_QUOTE(:model))",
    ):
        assert clause in select_sql
        assert clause in count_sql
    assert select_sql.endswith(
        "ORDER BY started_at DESC, usage_id DESC LIMIT :limit OFFSET :offset"
    )
    assert "COUNT(*)" in count_sql
    assert "LIMIT" not in count_sql
    assert params["project_id"] == "proj-1"
    assert params["model"] == "extract-model-v1"
    assert params["start_time"] == datetime(2026, 11, 30, 16, 0)
    assert params["end_time"] == datetime(2026, 12, 31, 16, 0)


def test_build_query_statements_requires_only_project_id():
    store = TaskUsageStore(MYSQL_CONFIG, enabled=True)
    count_sql, select_sql, params = store.build_query_statements(
        {"project_id": "proj-1"}, page=1, size=10
    )
    assert params == {"project_id": "proj-1"}
    assert "task_type = :task_type" not in select_sql


def test_row_to_item_parses_models_and_formats_time():
    row = {
        "usage_id": "uid",
        "task_id": "task",
        "task_type": "search_memory",
        "stage": "embedding",
        "started_at": datetime(2026, 12, 24, 8, 40, 1),
        "status": "success",
        "models": '["e1", "e1", "e2"]',
        "input_tokens": 10,
        "cached_tokens": None,
        "output_tokens": None,
        "token_accuracy": "estimated",
    }
    item = TaskUsageStore._row_to_item(row)
    assert item["models"] == ["e1", "e2"]
    assert item["started_at"] == "2026-12-24T16:40:01+08:00"


def test_row_to_item_handles_aware_datetime_and_bad_json():
    row = {
        "usage_id": "uid",
        "task_id": "task",
        "task_type": "add_message",
        "stage": "extract",
        "started_at": datetime(2026, 12, 24, 8, 40, 1, tzinfo=timezone.utc),
        "status": "success",
        "models": "not-json",
        "input_tokens": None,
        "cached_tokens": None,
        "output_tokens": None,
        "token_accuracy": "unavailable",
    }
    item = TaskUsageStore._row_to_item(row)
    assert item["models"] == []
    assert item["started_at"] == "2026-12-24T16:40:01+08:00"


def test_disabled_store_is_noop(monkeypatch):
    monkeypatch.setenv("TASK_USAGE_ENABLED", "false")
    store = TaskUsageStore(MYSQL_CONFIG)
    assert store.enabled is False
    assert store.engine is None
    store.upsert([_record()])
    assert store.query({"project_id": "proj-1"}) == ([], 0)


def test_upsert_swallows_errors():
    store = TaskUsageStore(MYSQL_CONFIG, enabled=True)
    with patch.object(store, "_upsert", side_effect=RuntimeError("db down")):
        store.upsert([_record()])


def test_query_executes_count_and_rows():
    store = TaskUsageStore(MYSQL_CONFIG, enabled=True)
    engine = MagicMock()
    conn = engine.connect.return_value.__enter__.return_value
    row = {
        "usage_id": "uid",
        "task_id": "task",
        "task_type": "add_message",
        "stage": "extract",
        "started_at": datetime(2026, 12, 24, 8, 40, 1),
        "status": "success",
        "models": '["m"]',
        "input_tokens": 1,
        "cached_tokens": 0,
        "output_tokens": 2,
        "token_accuracy": "exact",
    }
    conn.execute.side_effect = [
        MagicMock(scalar_one=lambda: 1),
        MagicMock(mappings=lambda: MagicMock(all=lambda: [row])),
    ]
    with patch.object(TaskUsageStore, "engine", new_callable=lambda: property(lambda self: engine)):
        items, total = store.query({"project_id": "proj"}, page=2, size=5)

    assert total == 1
    assert items[0]["usage_id"] == "uid"
    first_params = conn.execute.call_args_list[0].args[1]
    second_params = conn.execute.call_args_list[1].args[1]
    assert "limit" not in first_params
    assert second_params["limit"] == 5
    assert second_params["offset"] == 5


def test_get_task_usage_store_is_singleton(monkeypatch):
    monkeypatch.setattr(store_module, "_store", None)
    with patch("memos.api.config.APIConfig.get_mysql_config", return_value=MYSQL_CONFIG):
        first = get_task_usage_store()
        second = get_task_usage_store()
    assert first is second
    monkeypatch.setattr(store_module, "_store", None)
