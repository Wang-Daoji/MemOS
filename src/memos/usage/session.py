"""Request-scoped usage session: accumulates per-stage model usage and flushes to storage.

A ``UsageSession`` is opened by the add / search handlers (and by the async extract
handler in the scheduler). Model call sites report usage through
``memos.usage.meter.record``; the session maps each call to a stage by ``task_type``,
accumulates it in memory, and writes one record per ``(task_id, stage)`` on ``finish()``.

The session object lives in ``RequestContext._data`` so that ``ContextThread`` /
``ContextThreadPoolExecutor`` child threads (which copy ``_data``) share the same
object for the duration of one request.
"""

from __future__ import annotations

import threading
import uuid

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from memos.context.context import get_context_data, pop_context_data, set_context_data
from memos.log import get_logger
from memos.usage.store import get_task_usage_store, is_usage_enabled


logger = get_logger(__name__)

SESSION_CONTEXT_KEY = "usage_session"

TASK_TYPE_ADD = "add_message"
TASK_TYPE_SEARCH = "search_memory"

STAGE_EXTRACT = "extract"
STAGE_EMBEDDING = "embedding"
STAGE_RERANK = "rerank"
STAGE_SEARCH_LLM = "search_llm"

LLM_STAGES = frozenset({STAGE_EXTRACT, STAGE_SEARCH_LLM})

_USAGE_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "memos:task-usage")


def build_usage_id(project_id: str, task_id: str, stage: str) -> str:
    """Deterministic usage id for one ``(project_id, task_id, stage)`` record."""
    return str(uuid.uuid5(_USAGE_NAMESPACE, f"{project_id}:{task_id}:{stage}"))


@dataclass
class _StageUsage:
    """Accumulator for one stage within a session."""

    started_at: datetime
    models: list[str] = field(default_factory=list)
    input_tokens: int | None = None
    cached_tokens: int | None = None
    output_tokens: int | None = None
    seen_exact: bool = False
    seen_inexact: bool = False


class UsageSession:
    """Accumulates model usage for one add / search task."""

    def __init__(self, project_id: str, task_id: str | None, task_type: str):
        self.project_id = project_id
        self.task_id = task_id or str(uuid.uuid4())
        self.task_type = task_type
        self._lock = threading.Lock()
        self._stages: dict[str, _StageUsage] = {}
        self._failed = False

    # ------------------------------------------------------------------ lifecycle
    @classmethod
    def open(
        cls, project_id: str | None, task_id: str | None, task_type: str
    ) -> UsageSession | None:
        """Create a session and register it in the current request context.

        Returns ``None`` when usage accounting is disabled or the request carries no
        ``project_id`` (no record is produced for such requests).
        """
        if not project_id or not is_usage_enabled():
            return None
        session = cls(project_id=project_id, task_id=task_id, task_type=task_type)
        set_context_data(SESSION_CONTEXT_KEY, session)
        return session

    @classmethod
    def current(cls) -> UsageSession | None:
        """Return the session registered in the current request context, if any."""
        session = get_context_data(SESSION_CONTEXT_KEY)
        return session if isinstance(session, UsageSession) else None

    @property
    def failed(self) -> bool:
        return self._failed

    def mark_failed(self) -> None:
        """Mark the whole task segment as failed (used by scheduling/extract paths)."""
        self._failed = True

    def finish(self, status: str = "success") -> list[dict[str, Any]]:
        """Build one record per used stage, write them, and unregister the session."""
        records = self.build_records(status)
        try:
            if records:
                get_task_usage_store().upsert(records)
        except Exception:
            logger.warning(
                "[task-usage] failed to write %d usage record(s)", len(records), exc_info=True
            )
        finally:
            if UsageSession.current() is self:
                pop_context_data(SESSION_CONTEXT_KEY)
        return records

    def build_records(self, status: str = "success") -> list[dict[str, Any]]:
        """Snapshot the accumulators as storage records (no I/O)."""
        with self._lock:
            stages = list(self._stages.items())
        records: list[dict[str, Any]] = []
        for stage, acc in stages:
            is_llm = stage in LLM_STAGES
            records.append(
                {
                    "usage_id": build_usage_id(self.project_id, self.task_id, stage),
                    "project_id": self.project_id,
                    "task_id": self.task_id,
                    "task_type": self.task_type,
                    "stage": stage,
                    "started_at": acc.started_at,
                    "status": status,
                    "models": list(acc.models),
                    "input_tokens": acc.input_tokens,
                    "cached_tokens": acc.cached_tokens if is_llm else None,
                    "output_tokens": acc.output_tokens if is_llm else None,
                    "token_accuracy": self._accuracy(stage, acc),
                }
            )
        return records

    # ------------------------------------------------------------------ recording
    def record(
        self,
        kind: str,
        model: str | None,
        *,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cached_tokens: int | None = None,
        estimated: bool = False,
    ) -> None:
        """Add one model call to the accumulator of its stage."""
        stage = self._stage_for(kind)
        if stage is None:
            return
        with self._lock:
            acc = self._stages.get(stage)
            if acc is None:
                acc = _StageUsage(started_at=datetime.now(tz=timezone.utc))
                self._stages[stage] = acc
            if model and model not in acc.models:
                acc.models.append(model)

            if kind == "llm":
                if input_tokens is None and output_tokens is None and cached_tokens is None:
                    # Provider returned no usage for this call: count nothing, mark inexact.
                    acc.seen_inexact = True
                    return
                acc.input_tokens = (acc.input_tokens or 0) + int(input_tokens or 0)
                acc.cached_tokens = (acc.cached_tokens or 0) + int(cached_tokens or 0)
                acc.output_tokens = (acc.output_tokens or 0) + int(output_tokens or 0)
                acc.seen_exact = True
            else:
                acc.input_tokens = (acc.input_tokens or 0) + int(input_tokens or 0)
                if estimated:
                    acc.seen_inexact = True
                else:
                    acc.seen_exact = True

    def _stage_for(self, kind: str) -> str | None:
        if self.task_type == TASK_TYPE_ADD:
            return {"llm": STAGE_EXTRACT, "embedding": STAGE_EMBEDDING}.get(kind)
        if self.task_type == TASK_TYPE_SEARCH:
            return {
                "llm": STAGE_SEARCH_LLM,
                "embedding": STAGE_EMBEDDING,
                "rerank": STAGE_RERANK,
            }.get(kind)
        return None

    @staticmethod
    def _accuracy(stage: str, acc: _StageUsage) -> str:
        if stage in LLM_STAGES:
            if acc.seen_inexact and not acc.seen_exact:
                return "unavailable"
            if acc.seen_exact and acc.seen_inexact:
                return "partial"
            return "exact"
        return "estimated" if acc.seen_inexact else "exact"
