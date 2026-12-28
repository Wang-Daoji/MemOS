"""MySQL storage for task token usage records.

The ``task_token_usage`` table is created and maintained by engineering; MemOS only
reads and writes it with hand-written SQL (see the design doc section 3.3 / 3.4).
"""

from __future__ import annotations

import json
import os
import re
import threading

from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from memos.log import get_logger


logger = get_logger(__name__)

DEFAULT_TABLE_NAME = "task_token_usage"
TABLE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")
QUERY_TIMEOUT_SECONDS = 2

_OUTPUT_TZ = timezone(timedelta(hours=8))

_COLUMNS = (
    "usage_id",
    "project_id",
    "task_id",
    "task_type",
    "stage",
    "started_at",
    "status",
    "models",
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "token_accuracy",
)

_UPSERT_SQL_TEMPLATE = """
INSERT INTO `{table}` ({columns})
VALUES {values}
ON DUPLICATE KEY UPDATE
    token_accuracy = CASE
        WHEN token_accuracy = VALUES(token_accuracy) THEN token_accuracy
        WHEN stage IN ('embedding', 'rerank') THEN 'estimated'
        ELSE 'partial'
    END,
    input_tokens  = IF(input_tokens IS NULL AND VALUES(input_tokens) IS NULL, NULL,
                       COALESCE(input_tokens, 0) + COALESCE(VALUES(input_tokens), 0)),
    cached_tokens = IF(cached_tokens IS NULL AND VALUES(cached_tokens) IS NULL, NULL,
                       COALESCE(cached_tokens, 0) + COALESCE(VALUES(cached_tokens), 0)),
    output_tokens = IF(output_tokens IS NULL AND VALUES(output_tokens) IS NULL, NULL,
                       COALESCE(output_tokens, 0) + COALESCE(VALUES(output_tokens), 0)),
    models     = IF(JSON_CONTAINS(models, VALUES(models)), models,
                    JSON_MERGE_PRESERVE(models, VALUES(models))),
    started_at = LEAST(started_at, VALUES(started_at)),
    status     = VALUES(status)
"""

_SELECT_COLUMNS = (
    "usage_id, task_id, task_type, stage, started_at, status, models, "
    "input_tokens, cached_tokens, output_tokens, token_accuracy"
)


def is_usage_enabled() -> bool:
    """Whether task usage accounting is enabled (``TASK_USAGE_ENABLED``, default false)."""
    return os.getenv("TASK_USAGE_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}


def _to_utc_naive(value: datetime) -> datetime:
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


class TaskUsageStore:
    """Reads / writes the ``task_token_usage`` table."""

    def __init__(
        self,
        mysql_config: dict[str, Any],
        table: str | None = None,
        enabled: bool | None = None,
    ):
        self._mysql_config = dict(mysql_config)
        self.table = table or os.getenv("TASK_USAGE_MYSQL_TABLE", DEFAULT_TABLE_NAME)
        if not TABLE_NAME_PATTERN.match(self.table):
            raise ValueError(f"Invalid task usage table name: {self.table!r}")
        self.enabled = is_usage_enabled() if enabled is None else enabled
        self._engine = None
        self._engine_lock = threading.Lock()

    @property
    def engine(self):
        if not self.enabled:
            return None
        if self._engine is None:
            with self._engine_lock:
                if self._engine is None:
                    self._engine = self._create_engine()
        return self._engine

    def _create_engine(self):
        config = self._mysql_config
        url = URL.create(
            "mysql+pymysql",
            username=config.get("username", "root"),
            password=config.get("password", ""),
            host=config.get("host", "localhost"),
            port=int(config.get("port", 3306)),
            database=config.get("database", "memos_users"),
            query={"charset": config.get("charset", "utf8mb4")},
        )
        return create_engine(
            url,
            pool_pre_ping=True,
            pool_recycle=3600,
            connect_args={
                "connect_timeout": QUERY_TIMEOUT_SECONDS,
                "read_timeout": QUERY_TIMEOUT_SECONDS,
                "write_timeout": QUERY_TIMEOUT_SECONDS,
            },
        )

    # ------------------------------------------------------------------ write
    def upsert(self, records: list[dict[str, Any]]) -> None:
        """Insert records, merging into an existing row with the same ``usage_id``."""
        if not self.enabled or not records:
            return
        try:
            self._upsert(records)
        except Exception:
            logger.warning(
                "[task-usage] failed to write %d usage record(s)", len(records), exc_info=True
            )

    def build_upsert_statement(self, records: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        """Build the multi-row upsert SQL and bind parameters (no I/O)."""
        params: dict[str, Any] = {}
        row_placeholders = []
        for index, record in enumerate(records):
            prefix = f"r{index}_"
            row_placeholders.append(
                "(" + ", ".join(f":{prefix}{column}" for column in _COLUMNS) + ")"
            )
            models = record.get("models") or []
            params.update(
                {
                    f"{prefix}usage_id": record["usage_id"],
                    f"{prefix}project_id": record["project_id"],
                    f"{prefix}task_id": record["task_id"],
                    f"{prefix}task_type": record["task_type"],
                    f"{prefix}stage": record["stage"],
                    f"{prefix}started_at": _to_utc_naive(record["started_at"]),
                    f"{prefix}status": record["status"],
                    f"{prefix}models": json.dumps(list(models), ensure_ascii=False),
                    f"{prefix}input_tokens": record.get("input_tokens"),
                    f"{prefix}cached_tokens": record.get("cached_tokens"),
                    f"{prefix}output_tokens": record.get("output_tokens"),
                    f"{prefix}token_accuracy": record["token_accuracy"],
                }
            )
        sql = _UPSERT_SQL_TEMPLATE.format(
            table=self.table,
            columns=", ".join(f"`{column}`" for column in _COLUMNS),
            values=", ".join(row_placeholders),
        )
        return sql, params

    def _upsert(self, records: list[dict[str, Any]]) -> None:
        sql, params = self.build_upsert_statement(records)
        with self.engine.begin() as conn:
            conn.execute(text(sql), params)

    # ------------------------------------------------------------------ read
    def build_query_statements(
        self, filters: dict[str, Any], page: int, size: int
    ) -> tuple[str, str, dict[str, Any]]:
        """Build the page query and count SQL with bind parameters (no I/O)."""
        clauses = ["project_id = :project_id"]
        params: dict[str, Any] = {"project_id": filters["project_id"]}

        if filters.get("task_type"):
            clauses.append("task_type = :task_type")
            params["task_type"] = filters["task_type"]
        if filters.get("status"):
            clauses.append("status = :status")
            params["status"] = filters["status"]
        if filters.get("start_time") is not None:
            clauses.append("started_at >= :start_time")
            params["start_time"] = _to_utc_naive(filters["start_time"])
        if filters.get("end_time") is not None:
            clauses.append("started_at < :end_time")
            params["end_time"] = _to_utc_naive(filters["end_time"])
        if filters.get("model"):
            clauses.append("JSON_CONTAINS(models, JSON_QUOTE(:model))")
            params["model"] = filters["model"]

        where = " AND ".join(clauses)
        count_sql = f"SELECT COUNT(*) FROM `{self.table}` WHERE {where}"
        select_sql = (
            f"SELECT {_SELECT_COLUMNS} FROM `{self.table}` WHERE {where} "
            "ORDER BY started_at DESC, usage_id DESC LIMIT :limit OFFSET :offset"
        )
        return count_sql, select_sql, params

    def query(
        self, filters: dict[str, Any], page: int = 1, size: int = 10
    ) -> tuple[list[dict[str, Any]], int]:
        """Return ``(items, total)`` for the given filters."""
        if not self.enabled:
            return [], 0
        count_sql, select_sql, params = self.build_query_statements(filters, page, size)
        select_params = {**params, "limit": size, "offset": (page - 1) * size}
        with self.engine.connect() as conn:
            total = conn.execute(text(count_sql), params).scalar_one()
            rows = conn.execute(text(select_sql), select_params).mappings().all()
        return [self._row_to_item(row) for row in rows], int(total or 0)

    @staticmethod
    def _row_to_item(row: Any) -> dict[str, Any]:
        models = row["models"]
        if isinstance(models, str):
            try:
                models = json.loads(models)
            except ValueError:
                models = []
        deduped_models = list(dict.fromkeys(models or []))

        started_at = row["started_at"]
        if isinstance(started_at, datetime):
            if started_at.tzinfo is None:
                started_at = started_at.replace(tzinfo=timezone.utc)
            started_at = started_at.astimezone(_OUTPUT_TZ).isoformat(timespec="seconds")
        return {
            "usage_id": row["usage_id"],
            "task_id": row["task_id"],
            "task_type": row["task_type"],
            "stage": row["stage"],
            "started_at": started_at,
            "status": row["status"],
            "models": deduped_models,
            "input_tokens": row["input_tokens"],
            "cached_tokens": row["cached_tokens"],
            "output_tokens": row["output_tokens"],
            "token_accuracy": row["token_accuracy"],
        }


_store: TaskUsageStore | None = None
_store_lock = threading.Lock()


def get_task_usage_store() -> TaskUsageStore:
    """Process-wide store singleton, created lazily from environment config."""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                from memos.api.config import APIConfig

                _store = TaskUsageStore(APIConfig.get_mysql_config())
    return _store
