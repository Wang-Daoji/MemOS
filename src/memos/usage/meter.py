"""Low-level metering helpers called from model providers (LLM / embedder / reranker).

Every call site reports what it actually used; when there is no active usage session
(usage accounting disabled, library use, background tasks without a task) all helpers
are no-ops. Provider responses are the only source of real token counts, so parsing
lives here as well.
"""

from __future__ import annotations

from typing import Any

from memos.log import get_logger
from memos.usage.session import UsageSession


logger = get_logger(__name__)


def _get_field(obj: Any, *names: str) -> Any:
    for name in names:
        value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if value is not None:
            return value
    return None


def _get_token_count(obj: Any, *names: str) -> int | None:
    value = _get_field(obj, *names)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def extract_llm_usage(usage: Any) -> tuple[int, int, int] | None:
    """Parse an LLM usage object into ``(input_tokens, cached_tokens, output_tokens)``.

    Supports both Chat Completions (``prompt_tokens`` / ``completion_tokens``) and
    Responses API (``input_tokens`` / ``output_tokens``) field names. ``cached_tokens``
    is the subset of the input that hit the provider prompt cache (``0`` when the
    provider reported usage but no cache details). Returns ``None`` when the response
    carries no usable usage.
    """
    if usage is None:
        return None

    input_tokens = _get_token_count(usage, "prompt_tokens", "input_tokens")
    output_tokens = _get_token_count(usage, "completion_tokens", "output_tokens")
    if input_tokens is None and output_tokens is None:
        return None

    cached_tokens = None
    for details_name in ("prompt_tokens_details", "input_tokens_details"):
        details = _get_field(usage, details_name)
        if details is None:
            continue
        cached_tokens = _get_token_count(details, "cached_tokens")
        if cached_tokens is not None:
            break
    if cached_tokens is None:
        # Provider-specific alias (e.g. DeepSeek reports prompt_cache_hit_tokens).
        cached_tokens = _get_token_count(usage, "prompt_cache_hit_tokens")

    return int(input_tokens or 0), int(cached_tokens or 0), int(output_tokens or 0)


def record(
    kind: str,
    model: str | None,
    *,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cached_tokens: int | None = None,
    estimated: bool = False,
) -> None:
    """Report one model call to the active usage session (no-op without a session)."""
    session = UsageSession.current()
    if session is None:
        return
    try:
        session.record(
            kind,
            model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            estimated=estimated,
        )
    except Exception:
        logger.warning("[task-usage] failed to record %s usage", kind, exc_info=True)


def record_llm_usage(model: str | None, usage: Any) -> None:
    """Report one LLM call; ``usage`` missing or unusable counts as a call without usage."""
    try:
        parsed = extract_llm_usage(usage)
    except Exception:
        logger.warning("[task-usage] failed to parse LLM usage", exc_info=True)
        parsed = None
    if parsed is None:
        record("llm", model)
        return
    input_tokens, cached_tokens, output_tokens = parsed
    record(
        "llm",
        model,
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
    )


def _estimate_tokens(texts: list[str]) -> int:
    try:
        from memos.embedders.base import _count_tokens_for_embedding

        return sum(_count_tokens_for_embedding(text) for text in texts)
    except Exception:
        return sum(max(1, len(text) // 4) for text in texts if text)


def _usage_input_tokens(usage: Any) -> int | None:
    if usage is None:
        return None
    return _get_token_count(usage, "prompt_tokens", "input_tokens", "total_tokens")


def record_embedding_usage(model: str | None, usage: Any, texts: list[str]) -> None:
    """Report one embedding call; falls back to tiktoken estimation when usage is absent."""
    tokens = _usage_input_tokens(usage)
    if tokens is None:
        record("embedding", model, input_tokens=_estimate_tokens(texts), estimated=True)
    else:
        record("embedding", model, input_tokens=tokens)


def record_rerank_usage(model: str | None, usage: Any, query: str, documents: list[str]) -> None:
    """Report one rerank call; falls back to tiktoken estimation when usage is absent."""
    tokens = _usage_input_tokens(usage)
    if tokens is None:
        record(
            "rerank",
            model,
            input_tokens=_estimate_tokens([query, *documents]),
            estimated=True,
        )
    else:
        record("rerank", model, input_tokens=tokens)
