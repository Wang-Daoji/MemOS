"""Opt-in local evaluation events. Keep model output out of ordinary service logs.

One buffer per queue claim / Formation pass. The workers already propagate ContextVars
to extraction and merge threads. Publish the buffer only after the transaction exits.
"""

from __future__ import annotations

import json
import logging
import os
import re

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from concurrent_log_handler import ConcurrentRotatingFileHandler

from memos.log import get_logger

from .experience import redact


if TYPE_CHECKING:
    from collections.abc import Iterator

    from memos.project_dbs.item import AddJob

    from .add_store import PostgresAddStore

logger = get_logger(__name__)


@dataclass
class _Trace:
    store: PostgresAddStore | None
    space_id: str
    route: str
    job: AddJob | None
    events: list[dict] = field(default_factory=list)
    failed: set[str] = field(default_factory=set)
    aborted: bool = False


_trace: ContextVar[_Trace | None] = ContextVar("add_eval_trace", default=None)
_fields: ContextVar[dict | None] = ContextVar("add_eval_fields", default=None)


def active() -> bool:
    return _trace.get() is not None


@contextmanager
def scope(**fields: Any) -> Iterator[None]:
    """Keep per-window and per-draft identifiers local to the calling thread."""
    if not active():
        yield
        return
    token = _fields.set({**(_fields.get() or {}), **fields})
    try:
        yield
    finally:
        _fields.reset(token)


def _warn(exc: Exception) -> None:
    logger.warning("Incomplete Project Add evaluation trace (%s)", type(exc).__name__)


def _scrub(value: Any) -> Any:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        return [_scrub(item) for item in value]
    if isinstance(value, dict):
        return {
            k: _scrub(v)
            for k, v in value.items()
            if k
            not in {"embedding", "turn_embedding", "vector", "api_key", "password", "lease_token"}
        }
    return value


def record(stage: str, event: str, **data: Any) -> None:
    trace = _trace.get()
    if not trace:
        return
    try:
        # Freeze mutable snapshots before later drafts or retries change them.
        payload = _scrub(
            json.loads(json.dumps(data, ensure_ascii=False, default=str, allow_nan=False))
        )
        trace.events.append(
            dict(
                at=datetime.now(timezone.utc).isoformat(),
                stage=stage,
                event=event,
                **{**(_fields.get() or {}), **payload},
            )
        )
    except Exception as exc:
        _warn(exc)
        trace.events.append({"stage": stage, "event": "incomplete", "missing": event})


def failed_entries(failures: list[dict]) -> None:
    trace = _trace.get()
    if trace and failures:
        trace.failed.update(eid for f in failures for eid in f.get("entry_ids") or [])
        record(
            "S4",
            "entry_failures",
            failures=[{"ids": f.get("entry_ids"), "reason": f.get("reason")} for f in failures],
        )


def inventory() -> dict[str, int]:
    """Include cards that retrieval missed. Never select messages or vectors."""
    t = _trace.get()
    if t is None or t.store is None:
        return {}
    try:
        with t.store.transaction(readonly=True) as cur:
            cur.execute(
                """SELECT id, extra->>'item_version' AS version FROM project_entries
                        WHERE space_id=%s AND status=0 AND entry_type='experience'""",
                (t.space_id,),
            )
            return {r["id"]: int(r["version"] or 1) for r in cur.fetchall()}
    except Exception as exc:
        _warn(exc)
        record("S4", "incomplete", missing="inventory")
        return {}


def topics(episode: dict, available: list[dict], candidates: list[dict], phase: str) -> None:
    if active():
        record(
            "S3",
            "topics",
            episode_id=episode["id"],
            phase=phase,
            topics=[
                {k: t.get(k) for k in ("id", "topic_name", "topic_summary")} for t in available
            ],
            candidates=[
                {"id": t["id"], "rank": i, "recall": t.get("recall")}
                for i, t in enumerate(candidates, 1)
            ],
        )


def _receipts(t: _Trace, ids: set[str]) -> dict[str, dict]:
    """Read final IDs after binding, including earlier Episodes moved by Formation."""
    if not ids or t.store is None:
        return {}
    with t.store.transaction(readonly=True) as cur:
        cur.execute(
            """SELECT j.episode_id,j.task_ids,e.topic_ids,j.organize_result->'staged' AS staged
          FROM add_jobs j JOIN episodes e ON e.id=j.episode_id
          WHERE j.space_id=%s AND j.episode_id=ANY(%s)""",
            (t.space_id, list(ids)),
        )
        return {r["episode_id"]: dict(r) for r in cur.fetchall()}


class _File(ConcurrentRotatingFileHandler):
    def handleError(self, record: logging.LogRecord) -> None:  # noqa: N802
        # Logging's default error handler can print the complete record to stderr.
        raise OSError("Could not write evaluation log")


def _publish(t: _Trace, outcome: str) -> None:
    if not t.events:
        return
    run = os.environ["PROJECT_MEMORY_EVAL_RUN_ID"]
    root = Path(os.environ["PROJECT_MEMORY_EVAL_LOG_DIR"])
    if not root.is_absolute() or not re.fullmatch(r"[\w-]+(?:/[\w-]+)?", run):
        raise ValueError("Invalid evaluation path")
    folder = root / run
    if not folder.resolve().is_relative_to(root.resolve()):
        raise ValueError("Invalid evaluation path")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    base = {
        "run_id": run,
        "model_name": os.getenv("PROJECT_MEMORY_LLM_MODEL") or os.getenv("MOS_CHAT_MODEL"),
        "space_id": t.space_id,
        "attempt": getattr(t.job, "attempt", 0),
        "route": t.route,
        "operation_id": uuid4().hex,
        "outcome": outcome,
    }
    owner = getattr(t.job, "episode_id", None)
    ids = {
        r.get("episode_id", owner)
        for r in t.events
        if r["stage"] == "S3" or r.get("episode_id", owner) != owner
    }
    receipts = {}
    try:
        receipts = _receipts(t, ids - {None})
    except Exception as exc:
        _warn(exc)
        t.events.append({"event": "incomplete", "stage": "S3", "missing": "receipts"})
    lines = []
    for event in t.events:
        eid = event.get("episode_id", owner)
        receipt = receipts.get(eid, {})
        tasks = receipt.get("task_ids") or (getattr(t.job, "task_ids", []) if owner == eid else [])
        if event["event"] == "topics":
            event["receipt"] = receipt
        for change in event.get("changes", []):
            change["committed"] = (
                event.get("outcome", outcome) == "committed" and change["id"] not in t.failed
            )
        for action in event.get("actions", []):
            action["committed"] = (
                event.get("outcome", outcome) == "committed" and action["entry_id"] not in t.failed
            )
        row = {
            **base,
            "episode_id": eid,
            "task_ids": tasks,
            "task_id": event.get("origin_task_id") or (tasks[0] if tasks else None),
            **event,
        }
        lines.append(json.dumps(row, ensure_ascii=False, default=str))
    handler = _File(folder / "project_memory_eval.jsonl", encoding="utf-8", chmod=0o600)
    try:
        handler.handle(
            logging.LogRecord(__name__, logging.INFO, __file__, 0, "\n".join(lines), (), None)
        )
    finally:
        handler.close()


@contextmanager
def capture(
    store: PostgresAddStore | None, space_id: str, route: str, job: AddJob | None = None
) -> Iterator[_Trace | None]:
    if os.getenv("PROJECT_MEMORY_EVAL_ENABLED", "").lower() != "true":
        yield None
        return
    trace = _Trace(store, space_id, route, job)
    token = _trace.set(trace)
    outcome = "rolled_back"
    try:
        yield trace
        outcome = "failed" if trace.aborted else "committed"
    finally:
        _trace.reset(token)
        try:
            _publish(trace, outcome)
        except Exception as exc:
            _warn(exc)


def item(index: int) -> None:
    """The enclosing verification scope resets this index when the model call ends."""
    _fields.set({**(_fields.get() or {}), "item_index": index})


def filter_reason(reason: str) -> None:
    if "item_index" in (_fields.get() or {}):
        record("S2", "filter", reason=reason)


def candidate_refs(cards: list) -> list[dict]:
    return [{"id": c.id, "version": c.version} for c in cards]


def changes(rows: dict, updated: dict) -> list[dict]:
    def snapshot(row: dict) -> dict | None:
        if not row:
            return None
        return {k: row.get(k) for k in ("version", "exp_status", "signal", "confidence", "card")}

    return [
        {"id": k, "before": snapshot(rows.get(k, {})), "after": snapshot(row)}
        for k, row in updated.items()
    ]


def merge_conflict() -> None:
    t = _trace.get()
    if t:
        for event in t.events:
            if event["stage"] == "S4":
                event["outcome"] = "rolled_back"


def unfiled_ids(cards: list[dict], entries: list, written: list[str]) -> None:
    """The unfiled writer returns storage IDs in parent-entry order, excluding children."""
    t = _trace.get()
    if not t or not cards:
        return
    try:
        ids = [
            eid
            for entry, eid in zip(entries, written, strict=True)
            if entry.entry_type == "experience"
        ]
        mapping = {card["id"]: eid for card, eid in zip(cards, ids, strict=True)}
        for event in t.events:
            for change in event.get("changes", []):
                change["stored_id"] = mapping.get(change["id"], change["id"])
            for action in event.get("actions", []):
                action["stored_id"] = mapping.get(action["entry_id"], action["entry_id"])
    except Exception as exc:
        _warn(exc)
        record("S4", "incomplete", missing="unfiled_ids")
