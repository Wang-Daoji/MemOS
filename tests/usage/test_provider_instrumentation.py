"""Tests for provider-level usage metering (LLM, embedding, rerank)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from memos.configs.embedder import UniversalAPIEmbedderConfig
from memos.configs.llm import AzureLLMConfig, OpenAILLMConfig, OpenAIResponsesLLMConfig
from memos.embedders.universal_api import UniversalAPIEmbedder
from memos.llms.openai import AzureLLM, OpenAILLM
from memos.llms.openai_new import AzureResponsesLLM, OpenAIResponsesLLM
from memos.reranker.http_bge import HTTPBGEReranker
from memos.usage import meter


class _Recorder:
    def __init__(self):
        self.calls = []

    def record(self, kind, model, **kwargs):
        self.calls.append((kind, model, kwargs))


@pytest.fixture
def recorder():
    rec = _Recorder()
    with patch.object(meter.UsageSession, "current", return_value=rec):
        yield rec


def _chat_response(content="hi", usage=None):
    message = SimpleNamespace(content=content, tool_calls=None, reasoning_content=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=usage,
        model_dump_json=lambda: "{}",
    )


def _usage(prompt=10, completion=4, cached=2):
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


def _openai_llm(**config_overrides):
    llm = OpenAILLM.__new__(OpenAILLM)
    values = {"api_key": "k", "model_name_or_path": "gpt-test", **config_overrides}
    llm.config = OpenAILLMConfig(**values)
    llm.client = MagicMock()
    llm.backup_client = MagicMock()
    llm.use_backup_client = False
    return llm


def _chunk(content=None, usage=None):
    choice = SimpleNamespace(delta=SimpleNamespace(content=content, reasoning_content=None))
    return SimpleNamespace(choices=[choice], usage=usage)


class TestOpenAILLM:
    def test_generate_records_usage(self, recorder):
        llm = _openai_llm()
        llm.client.chat.completions.create.return_value = _chat_response(usage=_usage())
        assert llm.generate([{"role": "user", "content": "hi"}]) == "hi"
        assert recorder.calls == [
            (
                "llm",
                "gpt-test",
                {"input_tokens": 10, "output_tokens": 4, "cached_tokens": 2, "estimated": False},
            )
        ]

    def test_generate_without_usage_records_missing(self, recorder):
        llm = _openai_llm()
        llm.client.chat.completions.create.return_value = _chat_response(usage=None)
        llm.generate([{"role": "user", "content": "hi"}])
        assert recorder.calls == [
            (
                "llm",
                "gpt-test",
                {
                    "input_tokens": None,
                    "output_tokens": None,
                    "cached_tokens": None,
                    "estimated": False,
                },
            )
        ]

    def test_generate_backup_records_backup_model(self, recorder):
        llm = _openai_llm(backup_model_name_or_path="backup-model")
        llm.use_backup_client = True
        llm.client.chat.completions.create.side_effect = RuntimeError("primary down")
        llm.backup_client.chat.completions.create.return_value = _chat_response(
            usage=_usage(5, 1, 0)
        )
        assert llm.generate([{"role": "user", "content": "hi"}]) == "hi"
        assert recorder.calls == [
            (
                "llm",
                "backup-model",
                {"input_tokens": 5, "output_tokens": 1, "cached_tokens": 0, "estimated": False},
            )
        ]

    def test_generate_stream_requests_usage_and_records(self, recorder):
        llm = _openai_llm()
        usage = _usage(20, 6, 3)
        llm.client.chat.completions.create.return_value = iter(
            [_chunk(content="he"), _chunk(content="llo"), SimpleNamespace(choices=[], usage=usage)]
        )
        text = "".join(llm.generate_stream([{"role": "user", "content": "hi"}]))
        assert text == "hello"
        kwargs = llm.client.chat.completions.create.call_args.kwargs
        assert kwargs["stream"] is True
        assert kwargs["stream_options"] == {"include_usage": True}
        assert recorder.calls == [
            (
                "llm",
                "gpt-test",
                {"input_tokens": 20, "output_tokens": 6, "cached_tokens": 3, "estimated": False},
            )
        ]

    def test_generate_stream_without_usage_records_missing(self, recorder):
        llm = _openai_llm()
        llm.client.chat.completions.create.return_value = iter([_chunk(content="hi")])
        assert "".join(llm.generate_stream([{"role": "user", "content": "hi"}])) == "hi"
        assert recorder.calls[0][2]["input_tokens"] is None


class TestAzureLLM:
    def _llm(self):
        llm = AzureLLM.__new__(AzureLLM)
        llm.config = AzureLLMConfig(api_key="k", model_name_or_path="azure-model")
        llm.client = MagicMock()
        return llm

    def test_generate_records_usage(self, recorder):
        llm = self._llm()
        llm.client.chat.completions.create.return_value = _chat_response(usage=_usage())
        llm.generate([{"role": "user", "content": "hi"}])
        assert recorder.calls == [
            (
                "llm",
                "azure-model",
                {"input_tokens": 10, "output_tokens": 4, "cached_tokens": 2, "estimated": False},
            )
        ]

    def test_generate_stream_requests_usage_and_records(self, recorder):
        llm = self._llm()
        usage = _usage(30, 7, 0)
        llm.client.chat.completions.create.return_value = iter(
            [_chunk(content="hi"), SimpleNamespace(choices=[], usage=usage)]
        )
        assert "".join(llm.generate_stream([{"role": "user", "content": "hi"}])) == "hi"
        assert llm.client.chat.completions.create.call_args.kwargs["stream_options"] == {
            "include_usage": True
        }
        assert recorder.calls == [
            (
                "llm",
                "azure-model",
                {"input_tokens": 30, "output_tokens": 7, "cached_tokens": 0, "estimated": False},
            )
        ]


def _responses_usage(inp=40, out=5, cached=8):
    return SimpleNamespace(
        input_tokens=inp,
        output_tokens=out,
        input_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


def _responses_llm(cls):
    llm = cls.__new__(cls)
    if cls is OpenAIResponsesLLM:
        llm.config = OpenAIResponsesLLMConfig(api_key="k", model_name_or_path="gpt-test")
    else:
        llm.config = AzureLLMConfig(api_key="k", model_name_or_path="gpt-test")
    llm.client = MagicMock()
    return llm


class TestResponsesLLM:
    @pytest.mark.parametrize("cls", [OpenAIResponsesLLM, AzureResponsesLLM])
    def test_generate_records_usage(self, recorder, cls):
        llm = _responses_llm(cls)
        llm.client.responses.create.return_value = SimpleNamespace(
            output=[], output_text="answer", usage=_responses_usage()
        )
        llm.generate([{"role": "user", "content": "hi"}])
        assert recorder.calls == [
            (
                "llm",
                "gpt-test",
                {"input_tokens": 40, "output_tokens": 5, "cached_tokens": 8, "estimated": False},
            )
        ]

    @pytest.mark.parametrize("cls", [OpenAIResponsesLLM, AzureResponsesLLM])
    def test_generate_stream_records_usage_from_completed_event(self, recorder, cls):
        llm = _responses_llm(cls)
        events = [
            SimpleNamespace(type="response.output_text.delta", delta="hi"),
            SimpleNamespace(
                type="response.completed", response=SimpleNamespace(usage=_responses_usage())
            ),
        ]
        llm.client.responses.create.return_value = iter(events)
        assert "".join(llm.generate_stream([{"role": "user", "content": "hi"}])) == "hi"
        assert recorder.calls == [
            (
                "llm",
                "gpt-test",
                {"input_tokens": 40, "output_tokens": 5, "cached_tokens": 8, "estimated": False},
            )
        ]


class TestUniversalAPIEmbedderMetering:
    def _embedder(self, **overrides):
        config = UniversalAPIEmbedderConfig(
            provider="openai",
            api_key="k",
            model_name_or_path="embed-model",
            embedding_dims=None,
            **overrides,
        )
        embedder = UniversalAPIEmbedder.__new__(UniversalAPIEmbedder)
        embedder.config = config
        embedder.provider = config.provider
        embedder.client = MagicMock()
        embedder.use_backup_client = getattr(config, "backup_client", False)
        if embedder.use_backup_client:
            embedder.backup_client = MagicMock()
        return embedder

    def test_records_reported_prompt_tokens(self, recorder):
        embedder = self._embedder()
        response = SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1])],
            usage=SimpleNamespace(prompt_tokens=13),
        )
        embedder.client.embeddings.create.return_value = response
        assert embedder.embed(["hello"]) == [[0.1]]
        assert recorder.calls == [
            (
                "embedding",
                "embed-model",
                {
                    "input_tokens": 13,
                    "output_tokens": None,
                    "cached_tokens": None,
                    "estimated": False,
                },
            )
        ]

    def test_estimates_when_usage_missing(self, recorder):
        embedder = self._embedder()
        response = SimpleNamespace(data=[SimpleNamespace(embedding=[0.1])], usage=None)
        embedder.client.embeddings.create.return_value = response
        embedder.embed(["hello world"])
        kind, model, kwargs = recorder.calls[0]
        assert (kind, model) == ("embedding", "embed-model")
        assert kwargs["estimated"] is True
        assert kwargs["input_tokens"] > 0

    def test_backup_client_records_backup_model(self, recorder):
        embedder = self._embedder(
            backup_client=True,
            backup_api_key="k2",
            backup_base_url="https://backup.example.com/v1",
            backup_model_name_or_path="backup-embed",
        )
        embedder.client.embeddings.create.side_effect = RuntimeError("primary down")
        embedder.backup_client.embeddings.create.return_value = SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1])],
            usage=SimpleNamespace(prompt_tokens=21),
        )
        embedder.embed(["hello"])
        assert recorder.calls == [
            (
                "embedding",
                "backup-embed",
                {
                    "input_tokens": 21,
                    "output_tokens": None,
                    "cached_tokens": None,
                    "estimated": False,
                },
            )
        ]


class TestArkEmbedderMetering:
    def _embedder(self, chunk_size=10):
        embedder = __import__("memos.embedders.ark", fromlist=["ArkEmbedder"]).ArkEmbedder.__new__(
            __import__("memos.embedders.ark", fromlist=["ArkEmbedder"]).ArkEmbedder
        )
        embedder.config = SimpleNamespace(model_name_or_path="ark-embed", chunk_size=chunk_size)
        embedder.client = MagicMock()
        return embedder

    def test_records_per_chunk_usage(self, recorder):
        embedder = self._embedder(chunk_size=2)
        embedder.client.embeddings.create.side_effect = [
            SimpleNamespace(
                data=[SimpleNamespace(embedding=[0.1]), SimpleNamespace(embedding=[0.2])],
                usage=SimpleNamespace(prompt_tokens=5),
            ),
            SimpleNamespace(
                data=[SimpleNamespace(embedding=[0.3])],
                usage=SimpleNamespace(prompt_tokens=7),
            ),
        ]
        result = embedder.text_embedding(["a", "b", "c"], chunk_size=2)
        assert len(result) == 3
        assert recorder.calls == [
            (
                "embedding",
                "ark-embed",
                {
                    "input_tokens": 5,
                    "output_tokens": None,
                    "cached_tokens": None,
                    "estimated": False,
                },
            ),
            (
                "embedding",
                "ark-embed",
                {
                    "input_tokens": 7,
                    "output_tokens": None,
                    "cached_tokens": None,
                    "estimated": False,
                },
            ),
        ]

    def test_estimates_when_usage_missing(self, recorder):
        embedder = self._embedder(chunk_size=10)
        embedder.client.embeddings.create.return_value = SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1])], usage=None
        )
        embedder.text_embedding(["hello world"], chunk_size=10)
        kind, model, kwargs = recorder.calls[0]
        assert (kind, model) == ("embedding", "ark-embed")
        assert kwargs["estimated"] is True


class TestHTTPBGERerankerMetering:
    def _rerank(self, response_json):
        reranker = HTTPBGEReranker(reranker_url="http://rerank.local/rerank", model="rerank-model")
        response = MagicMock()
        response.json.return_value = response_json
        items = [SimpleNamespace(memory="doc one"), SimpleNamespace(memory="doc two")]
        with patch("memos.reranker.http_bge.requests.post", return_value=response):
            reranker.rerank("the query", items, top_k=2)
        return reranker

    def test_records_reported_usage(self, recorder):
        self._rerank(
            {"results": [{"index": 0, "relevance_score": 0.9}], "usage": {"input_tokens": 55}}
        )
        assert recorder.calls == [
            (
                "rerank",
                "rerank-model",
                {
                    "input_tokens": 55,
                    "output_tokens": None,
                    "cached_tokens": None,
                    "estimated": False,
                },
            )
        ]

    def test_estimates_when_usage_missing(self, recorder):
        self._rerank({"results": [{"index": 0, "relevance_score": 0.9}]})
        kind, model, kwargs = recorder.calls[0]
        assert (kind, model) == ("rerank", "rerank-model")
        assert kwargs["estimated"] is True
        assert kwargs["input_tokens"] > 0
