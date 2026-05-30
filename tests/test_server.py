"""Smoke tests for together-mcp."""

import json
import os
from unittest.mock import patch

import pytest

from together_mcp.schemas import (
    ChatCompletionInput,
    ChatMessage,
    CreateEmbeddingInput,
    CreateFinetuneInput,
    ListModelsInput,
    TextCompletionInput,
)
from together_mcp.server import (
    _build_chat_body,
    _build_finetune_body,
    _build_text_body,
    _check_finetune_enabled,
    _filter_model_type,
    list_tools,
)


@pytest.mark.asyncio
async def test_list_tools_registers_five_tools():
    tools = await list_tools()
    names = {t.name for t in tools}
    assert names == {
        "chat_completion",
        "text_completion",
        "create_embedding",
        "list_models",
        "create_finetune",
    }


def test_chat_completion_schema_validates():
    inp = ChatCompletionInput(
        model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
        messages=[ChatMessage(role="user", content="Hello")],
        max_tokens=100,
        temperature=0.7,
    )
    assert inp.model == "meta-llama/Llama-3.3-70B-Instruct-Turbo"
    assert len(inp.messages) == 1
    body = _build_chat_body(inp)
    assert body["model"] == "meta-llama/Llama-3.3-70B-Instruct-Turbo"
    assert body["messages"][0]["role"] == "user"
    assert body["max_tokens"] == 100


def test_chat_completion_omits_none_fields():
    inp = ChatCompletionInput(
        model="qwen/Qwen3-72B-Instruct",
        messages=[ChatMessage(role="user", content="Hi")],
    )
    body = _build_chat_body(inp)
    assert "max_tokens" not in body
    assert "temperature" not in body
    assert "top_p" not in body
    assert "stop" not in body


def test_text_completion_schema_validates():
    inp = TextCompletionInput(
        model="codellama/CodeLlama-34b-Instruct-hf",
        prompt="def fibonacci(n):",
        max_tokens=200,
    )
    body = _build_text_body(inp)
    assert body["prompt"] == "def fibonacci(n):"
    assert body["max_tokens"] == 200


def test_create_embedding_schema_accepts_string():
    inp = CreateEmbeddingInput(model="BAAI/bge-large-en-v1.5", input="hello world")
    assert inp.input == "hello world"


def test_create_embedding_schema_accepts_list():
    inp = CreateEmbeddingInput(
        model="BAAI/bge-large-en-v1.5",
        input=["doc1", "doc2", "doc3"],
    )
    assert isinstance(inp.input, list)
    assert len(inp.input) == 3


def test_list_models_schema_optional_filter():
    no_filter = ListModelsInput()
    assert no_filter.type_filter is None
    with_filter = ListModelsInput(type_filter="chat")
    assert with_filter.type_filter == "chat"


def test_filter_model_type_passes_when_no_filter():
    response = {"data": [{"id": "a", "type": "chat"}, {"id": "b", "type": "embedding"}]}
    result = _filter_model_type(response, None)
    assert result == response


def test_filter_model_type_filters_correctly():
    response = {
        "data": [
            {"id": "llama-3.3-70b", "type": "chat"},
            {"id": "bge-large", "type": "embedding"},
            {"id": "qwen-coder", "type": "code"},
        ]
    }
    result = _filter_model_type(response, "embedding")
    assert len(result["data"]) == 1
    assert result["data"][0]["id"] == "bge-large"


def test_create_finetune_schema_validates():
    inp = CreateFinetuneInput(
        model="meta-llama/Meta-Llama-3.1-8B-Instruct-Reference",
        training_file="file-abc123",
        n_epochs=3,
        learning_rate=1e-5,
        suffix="my-tune",
    )
    body = _build_finetune_body(inp)
    assert body["model"] == "meta-llama/Meta-Llama-3.1-8B-Instruct-Reference"
    assert body["training_file"] == "file-abc123"
    assert body["n_epochs"] == 3
    assert body["learning_rate"] == 1e-5
    assert body["suffix"] == "my-tune"


def test_create_finetune_omits_none_fields():
    inp = CreateFinetuneInput(
        model="meta-llama/Meta-Llama-3.1-8B-Instruct-Reference",
        training_file="file-abc123",
    )
    body = _build_finetune_body(inp)
    assert "n_epochs" not in body
    assert "learning_rate" not in body
    assert "n_checkpoints" not in body
    assert "suffix" not in body


def test_finetune_gate_disabled_by_default():
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("TOGETHER_ALLOW_FINETUNE", None)
        enabled, err = _check_finetune_enabled()
        assert enabled is False
        assert err == "finetune_disabled"


def test_finetune_gate_can_be_enabled():
    with patch.dict(os.environ, {"TOGETHER_ALLOW_FINETUNE": "true"}, clear=False):
        enabled, err = _check_finetune_enabled()
        assert enabled is True
        assert err is None
