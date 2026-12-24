"""Opt-in Add evaluation must not change the queue or merge results."""

import json

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from memos.project_memory import add_eval_log as log
from memos.project_memory.add_extraction import extract_episode
from memos.project_memory.add_merge import prepare_merge
from memos.project_memory.judge import LLMBackend
from tests.project_memory.test_add_experience_note import MESSAGES, Writer, _experience
from tests.project_memory.test_experience_batches import Hub, action, plan_with


@pytest.fixture
def output(tmp_path, monkeypatch):
    monkeypatch.setenv("PROJECT_MEMORY_EVAL_ENABLED", "true")
    monkeypatch.setenv("PROJECT_MEMORY_EVAL_RUN_ID", "test/current")
    monkeypatch.setenv("PROJECT_MEMORY_EVAL_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("PROJECT_MEMORY_LLM_MODEL", "test-model")
    return tmp_path / "test/current/project_memory_eval.jsonl"


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def capture(idx="ep"):
    job = SimpleNamespace(episode_id=idx, task_ids=[f"task-{idx}"], attempt=1)
    return log.capture(None, "space", "queue", job)


def test_disabled_and_invalid_paths_do_not_write(output, monkeypatch):
    monkeypatch.delenv("PROJECT_MEMORY_EVAL_ENABLED")
    with capture():
        log.record("S2", "test")
    assert not output.exists()
    monkeypatch.setenv("PROJECT_MEMORY_EVAL_ENABLED", "true")
    monkeypatch.setenv("PROJECT_MEMORY_EVAL_RUN_ID", "../escape")
    with capture():
        log.record("S2", "test")
    assert not output.exists() and not (output.parents[2] / "escape").exists()


def test_io_failure_does_not_mask_add_error(output):
    output.parent.mkdir(parents=True)
    output.mkdir()
    with capture():
        log.record("S2", "test")
    with pytest.raises(ValueError, match="original"), capture():
        log.record("S2", "test")
        raise ValueError("original")


def test_parallel_events_are_isolated_and_rollbacks_marked(output):
    def write(i):
        with capture(str(i)):
            log.record("S2", "test", index=i)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(write, range(20)))
    with pytest.raises(ValueError), capture():
        log.record("S4", "test")
        raise ValueError
    rows = records(output)
    assert len(rows) == 21 and rows[-1]["outcome"] == "rolled_back"
    for r in rows[:-1]:
        assert r["task_id"] == f"task-{r['index']}"
        assert r["episode_id"] == str(r["index"])
        assert r["run_id"] == "test/current" and r["attempt"] == 1
        assert r["model_name"] == "test-model" and r["outcome"] == "committed"


def test_raw_reply_before_parser_and_snapshot(output):
    replies = iter(["bad-json", '{"drafts":[]}'])
    backend = LLMBackend(SimpleNamespace(generate=lambda _: next(replies)), retries=1)
    with capture():
        assert backend.generate("episode.extract.experience", "ignored", None) == {"drafts": []}
        result = extract_episode(
            Writer([_experience(), {"kind": "experience"}]), {"id": "ep"}, MESSAGES
        )
    rows = records(output)
    assert [r["raw"] for r in rows if r["event"] == "raw"] == ["bad-json", '{"drafts":[]}']
    assert any(r.get("reason") == "invalid_draft_structure" and r["item_index"] == 1 for r in rows)
    assert next(r["drafts"] for r in rows if r["event"] == "drafts") == result["drafts"]


def test_review_rejection_links_validated_draft_to_empty_snapshot(output):
    from tests.project_memory.test_experience_review import ReviewHub, _draft, _messages

    def reject(reviews):
        reviews[0]["step_checks"][0]["status"] = "unsupported"

    hub = ReviewHub([_draft("a", "检查响应头。", "检查响应头")], reject)
    with capture():
        result = extract_episode(hub, {"id": "ep"}, _messages(), entry_types=["experience"])
    rows = records(output)
    validated = next(r for r in rows if r["event"] == "validated")
    rejected = next(r for r in rows if r["event"] == "filter")
    assert rejected["draft_id"] == validated["draft_id"] == result["draft_notes"][0]["draft_id"]
    assert rejected["reason"] == "experience_review_unsupported"
    assert rejected["step"] == 1
    assert next(r["drafts"] for r in rows if r["event"] == "drafts") == result["drafts"] == []


def test_candidate_batches_and_committed_actions(output):
    hub = Hub(lambda ids: [action(i) for i in ids])
    with capture():
        changes = prepare_merge(hub, plan_with("X", "excluded"))
    assert changes["draft_entries"]["draft"]["entries"] == ["X"]
    rows = records(output)
    assert next(r["candidate_ids"] for r in rows if r["event"] == "batch") == ["X"]
    e = next(r for r in rows if r["event"] == "merge")
    assert [c["id"] for c in e["before_filter"]] == ["X", "excluded"]
    assert [c["id"] for c in e["after_filter"]] == ["X"]
    assert e["actions"][0]["action"] == "confirm"
    assert e["changes"][0]["before"]["version"] == e["changes"][0]["after"]["version"]


def test_empty_and_partial_writes(output):
    with capture():
        extract_episode(Writer([]), {"id": "ep"}, [])
        log.record("S4", "merge", changes=[{"id": "saved"}, {"id": "failed"}])
        log.failed_entries([{"entry_ids": ["failed"], "reason": "conflict"}])
    rows = records(output)
    assert rows[0]["drafts"] == []
    assert [d["committed"] for d in rows[1]["changes"]] == [True, False]


def test_staged_drafts_also_reach_merge(output):
    plan = plan_with()
    plan["staging_episode"] = plan["assignments"][0]["episodes"][0]
    plan["assignments"] = []
    with capture():
        prepare_merge(Hub(lambda _: pytest.fail("no candidates")), plan)
    event = next(r for r in records(output) if r["event"] == "merge")
    assert event["skip_reason"] == "no_candidates" and event["actions"][0]["action"] == "add"
    assert event["changes"][0]["before"] is None


def test_detached_formation_reports_original_episode(output):
    from memos.project_memory.add_algorithm import organize_staged
    from tests.project_memory.test_add_assignment import NOW, episode
    from tests.project_memory.test_add_assignment import Writer as TopicWriter

    with log.capture(None, "space", "flush"):
        organize_staged(
            TopicWriter([{"clusters": []}]),
            [episode("source", staged_at=NOW)],
            {"id": "space"},
            [],
            now=NOW,
            count_attempt=False,
        )
    rows = records(output)
    assert rows[0]["episode_id"] == "source" and rows[0]["phase"] == "formation"


def test_snapshot_is_frozen_and_excludes_sensitive_fields(output):
    data = {"steps": ["start"], "vector": [], "password": "placeholder"}
    with capture():
        log.record("S2", "raw", raw=data)
        data["steps"].append("later")
    assert records(output)[0]["raw"] == {"steps": ["start"]}


def test_unfiled_write_links_temporary_and_storage_ids(output):
    with capture():
        log.record(
            "S4", "merge", changes=[{"id": "draft-based"}], actions=[{"entry_id": "draft-based"}]
        )
        log.unfiled_ids(
            [{"id": "draft-based"}],
            [SimpleNamespace(entry_type="decision"), SimpleNamespace(entry_type="experience")],
            ["decision_db", "experience_db"],
        )
    event = records(output)[0]
    assert event["changes"][0]["stored_id"] == "experience_db"
    assert event["actions"][0]["stored_id"] == "experience_db"
    assert event["changes"][0]["id"] == "draft-based"


def test_formation_snapshot_includes_recent_topic_fallback(output):
    from memos.project_memory.add_algorithm import RecallIndex, recall_formation_candidates
    from tests.project_memory.test_add_assignment import episode, topic

    index = RecallIndex("space", [topic("pool", "project")])
    with capture():
        candidates = recall_formation_candidates(episode("ep", episode_summary="另一种描述"), index)
    (snapshot,) = records(output)
    assert candidates[0]["recall"]["channels"] == ["recent"]
    assert snapshot["phase"] == "formation"
    assert [c["id"] for c in snapshot["candidates"]] == ["pool"]
