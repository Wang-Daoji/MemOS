"""Language selection for the two experience writers, independent of quoted evidence."""

import json

from unittest.mock import patch

import pytest

from memos.mem_reader.read_multi_modal import detect_lang
from memos.project_memory import prompts
from memos.project_memory._experience_language import card_language
from memos.project_memory.extract import experience, summary
from memos.project_memory.extract.episode import extract_episode
from memos.project_memory.judge import split_prompt
from memos.project_memory.merge_experience import _merge_replies
from memos.project_memory.types import ExperienceCard
from tests.project_memory.test_add_extraction import Writer, row


def _extraction_prompts(hub):
    return [
        prompt
        for (scope, _), prompt in zip(hub.calls, hub.prompts, strict=True)
        if scope == experience.SCOPE
    ]


@pytest.mark.parametrize(
    ("role", "body", "fallback", "language"),
    [
        ("user", "Please fix the export.", "已经修复了导出问题。" * 20, "en"),
        (
            "member",
            "请修复导出\nTypeError: cannot read properties of undefined\n"
            "  at exportOrders (/srv/service/export.js:12)\n[ERROR] failed to export orders\n"
            "src/services/export_orders.py export_orders_by_date",
            "Run the checks",
            "zh",
        ),
        ("user", "~~~python\nprint('hello')\n~~~\nhttps://example.org", "请调整读取批次", "zh"),
        ("user", "请检查 `load_all_orders` 的问题", "", "zh"),
        (
            "user",
            "请修复这个问题：ValueError: expected exactly one matching row in the input",
            "",
            "zh",
        ),
        ("user", "", "", "en"),
    ],
    ids=["english", "mixed", "fallback", "identifier", "inline-error", "empty"],
)
def test_extraction_uses_only_current_prose(role, body, fallback, language):
    noise = "大量无关的中文材料" * 100 if language == "en" else "unrelated English text " * 100
    messages = [
        row("s", "system", noise),
        row("m", role, body, attachments=[{"status": "done", "text": noise}]),
        row("a", "agent", fallback, tool_calls=[{"function": {"name": noise}}]),
        row("t", "tool", noise),
    ]
    hub = Writer({"drafts": [], "episode_summary": ""})
    extract_episode(
        hub,
        {"previous": {"episode_summary": noise}},
        messages,
        [row("p", "user", noise)],
        entry_types={"experience"},
    )
    (prompt,) = _extraction_prompts(hub)
    assert prompt.startswith("[system]" if language == "en" else "[系统]")
    assert hub.inputs(experience.SCOPE)[0]["episode"][0]["content"] == body


def test_one_language_before_windows_and_retries():
    messages = [
        row(
            str(i),
            "user",
            "Please investigate the failing checks. " * 30 if i == 6 else "继续",
            turn_id=str(i),
        )
        for i in range(7)
    ]
    hub = Writer({"episode_summary": ""}, {"episode_summary": "", "drafts": []})
    with patch("memos.mem_reader.read_multi_modal.detect_lang", wraps=detect_lang) as detect:
        result = extract_episode(hub, {}, messages, input_budget=300, entry_types={"experience"})
    calls = _extraction_prompts(hub)
    assert len(calls) > result["windows_done"] > 1
    assert len(set(calls)) == 1 and calls[0].startswith("[system]")
    detect.assert_called_once()


def test_experience_template_contract():
    for lang in ("en", "zh"):
        prompt = experience.prompt({"experience_limit": "123"}, lang)
        system, user = split_prompt(prompt)
        assert user.strip() == "{inputs}"
        assert "123" in system and "{experience_limit}" not in system
        start = system.index('{"drafts": [{')
        example, _ = json.JSONDecoder().raw_decode(system[start:])
        draft = example["drafts"][0]
        assert draft["card"]["validation"] in draft["quote"]
        assert draft["card"]["signal"] == "test" and draft["card"]["status"] == "verified"
        assert ("出现次数" if lang == "zh" else "occurrences") in draft["card"]["apply_steps"]
        assert ("第③项" if lang == "zh" else "criterion 3") in system
        assert "…[省略]…" in system
        assert ("in English" if lang == "en" else "用中文") in system


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_merge_reuses_new_card_language_for_all_batches_and_retry(lang):
    body = "修复导出时内存耗尽" if lang == "zh" else "Fix export memory usage"
    evidence = ("passed the entire export test" if lang == "zh" else "导出测试通过") * 50
    card = ExperienceCard(task=body, validation=evidence)
    old = [ExperienceCard(id=str(i), task=body if i == 0 else evidence) for i in range(11)]
    calls = []
    retries = iter([True, False])

    class Hub:
        def write(self, scope, prompt, inputs, placeholders):
            assert json.loads(placeholders["{{new_card}}"])["validation"] == evidence
            calls.append(prompt)
            if len(json.loads(placeholders["{{candidates}}"])) == 1 and next(retries):
                return []
            return [{"action": "add", "target_id": None, "card": None, "reason": "independent"}]

    with patch("memos.mem_reader.read_multi_modal.detect_lang", wraps=detect_lang) as detect:
        assert _merge_replies(Hub(), card, []) == [{"action": "add"}]
        detect.assert_not_called()
        _merge_replies(Hub(), card, old)
    detect.assert_called_once()
    assert len(calls) == 3
    assert set(calls) == {prompts.EXP_MERGE_EN if lang == "en" else prompts.EXP_MERGE}
    assert ("each target" if lang == "en" else "逐卡") in calls[0]
    for key in ("{{new_card}}", "{{candidates}}"):
        assert calls[0].count(key) == 1


@pytest.mark.parametrize(
    "field", ["task", "problem", "apply_conditions", "apply_steps", "why", "failed_attempt"]
)
def test_each_new_card_field_can_supply_the_language(field):
    card = ExperienceCard(validation="The check passed", signal="test")
    assert card_language(card) == "en"
    setattr(card, field, "检查数据是否越界")
    assert card_language(card) == "zh"


def test_no_language_detection_for_other_memory_types():
    hub = Writer({"episode_summary": "", "drafts": []})
    with patch("memos.mem_reader.read_multi_modal.detect_lang") as detect:
        extract_episode(
            hub, {}, [row("m", "user", "Check the export.")], entry_types={"timeline", "decision"}
        )
    detect.assert_not_called()


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_experience_prompts_focus_on_execution_and_feedback(lang):
    prompt = experience.prompt({"experience_limit": "123"}, lang)
    merge = prompts.EXP_MERGE if lang == "zh" else prompts.EXP_MERGE_EN
    assert ("① Agent 执行与试错" if lang == "zh" else "1. Agent execution") in prompt
    assert ("② 人类反馈" if lang == "zh" else "2. Human feedback") in prompt
    for text in (prompt, merge):
        for term in (
            "项目知识",
            "项目事实",
            "项目约束",
            "project knowledge",
            "project fact",
            "project constraint",
        ):
            assert term not in text.lower()
    assert "new_card.quote" in merge
    assert ("操作细节" if lang == "zh" else "operational detail") in merge


@pytest.mark.parametrize("quote", ["检查路由表。", "不存在的方案。"])
def test_adoption_uses_the_original_proposal_across_windows(quote):
    messages = [
        row("m1", "user", "请定位接口。", turn_id="a"),
        row("m2", "tool", "x" * 280, turn_id="a"),
        row("m3", "assistant", "第一种，检查路由表。第二种，查看配置文件。", turn_id="a"),
        row("m4", "user", "按第一个办。", turn_id="b"),
        row("m5", "assistant", "收到。" + "y" * 240, turn_id="b"),
    ]
    carry = "第一种 assistant id=m3 检查路由表。第二种 assistant id=m3 查看配置文件。"
    draft = {
        "kind": "experience",
        "origin": "adopted",
        "message_id": "m4",
        "quote": "按第一个办。",
        "context": [{"message_id": "m3", "quote": quote}],
        "content": "检查路由表。",
        "card": {"task": "定位接口", "problem": "查找入口", "apply_steps": "1. 检查路由表。"},
    }
    hub = Writer(
        {"episode_summary": "定位接口。", "carry": carry, "drafts": []},
        {"episode_summary": "定位接口。", "drafts": [draft]},
    )
    result = extract_episode(
        hub, {"id": "ep"}, messages, input_budget=300, entry_types={"experience"}
    )
    assert result["windows_done"] == 2
    carry_prompt = " ".join(summary.prompt({}).split())
    assert "short, contiguous verbatim quote" in carry_prompt
    assert "original message ID" in carry_prompt
    assert "原消息 ID" in _extraction_prompts(hub)[1]
    second = hub.inputs(experience.SCOPE)[1]
    assert second["window"]["carry"] == carry
    assert "m3" not in {msg["id"] for msg in second["episode"]}
    if quote == "检查路由表。":
        assert result["drafts"][0]["context_refs"][0]["message_id"] == "m3"
    else:
        assert not result["drafts"]


@pytest.mark.parametrize(
    ("lang", "extract_rules", "merge_rules"),
    [
        ("zh", ("识别对象和选择做法", "执行计划"), ("已有的验收标准", "回退方法")),
        (
            "en",
            ("identifying the object", "execution plan"),
            ("existing acceptance criteria", "fallback procedures"),
        ),
    ],
)
def test_experience_rules_cover_branch_specific_evidence_and_merges(
    lang, extract_rules, merge_rules
):
    extraction = experience.prompt({"experience_limit": "123"}, lang)
    merge = prompts.EXP_MERGE_EN if lang == "en" else prompts.EXP_MERGE
    assert all(rule in extraction for rule in extract_rules)
    assert all(rule in merge for rule in merge_rules)


@pytest.mark.parametrize(
    ("lang", "required", "cost", "quality", "estimate", "fragment", "checks", "discard"),
    [
        (
            "zh",
            "必须至少满足以下一项",
            ("超过 8 次", "超过 2,000 Token"),
            "不易察觉的关键错误",
            "无法判断时，该项不算满足",
            "仅当可核实的部分仍满足准入条件时",
            "## 输出前核验",
            "找不到依据支持其中任何一项，就删除该草稿",
        ),
        (
            "en",
            "must meet at least one",
            ("more than 8 interactions", "more than 2,000 tokens"),
            "a critical mistake that is easy to miss",
            "If you cannot tell, that criterion is not met",
            "only if the verifiable part still meets",
            "## Checks before output",
            "Discard the draft if the source supports none of these criteria",
        ),
    ],
    ids=["zh", "en"],
)
def test_experience_requires_and_rechecks_significant_benefit(
    lang, required, cost, quality, estimate, fragment, checks, discard
):
    system, _ = split_prompt(experience.prompt({"experience_limit": "400"}, lang))
    instructions, _, review = system.partition(checks)
    for rule in (required, *cost, quality, estimate, fragment):
        assert rule in instructions
    for rule in (*cost, discard, '{"drafts":[]}'):
        assert rule in review


@pytest.mark.parametrize(
    ("lang", "decision", "timeline", "boundary", "feedback", "exclusion", "checks", "discard"),
    [
        (
            "zh",
            "包括适用范围、例外以及后续变更、撤销或恢复",
            "成员或 Agent 明确报告、可以核对的项目进展",
            "先判断信息属于哪类记忆，再判断其复用价值",
            "② 人类反馈",
            "团队决策（decision）或任务进展（timeline）的，一律不得抽取为经验",
            "## 输出前核验",
            "复述团队决策（decision）或任务进展（timeline），就删除该草稿",
        ),
        (
            "en",
            "scope, exceptions and subsequent changes, withdrawals or reinstatements",
            "verifiable project progress explicitly reported by a member or the Agent",
            "Identify the memory type before assessing reuse value",
            "2. Human feedback",
            "never extract a team decision (decision) or task progress (timeline) as an experience",
            "## Checks before output",
            "Discard it if it merely restates a team decision (decision) or task progress (timeline)",
        ),
    ],
    ids=["zh", "en"],
)
def test_experience_prompt_distinguishes_team_rules_and_progress(
    lang, decision, timeline, boundary, feedback, exclusion, checks, discard
):
    system, _ = split_prompt(experience.prompt({"experience_limit": "400"}, lang))
    assert decision in system
    assert timeline in system
    assert system.index("- experience") < system.index(boundary) < system.index(feedback)
    assert system.index(feedback) < system.index(exclusion) < system.index(checks)
    assert discard in system.split(checks)[1]
