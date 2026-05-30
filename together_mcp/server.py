"""Together AI MCP Server."""

import os
import json
import asyncio
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from .client import TogetherClient, TogetherAPIError
from .schemas import (
    ChatCompletionInput,
    TextCompletionInput,
    CreateEmbeddingInput,
    ListModelsInput,
    CreateFinetuneInput,
)


APP_NAME = "together-mcp"
server = Server(APP_NAME)


def _check_finetune_enabled() -> tuple[bool, str | None]:
    """Check if fine-tune job creation is enabled via env var. Fine-tunes COST MONEY."""
    enabled = os.environ.get("TOGETHER_ALLOW_FINETUNE", "false")
    if enabled.lower() != "true":
        return False, "finetune_disabled"
    return True, None


@server.list_tools()
async def list_tools() -> list[Tool]:
    """Register all available MCP tools."""
    return [
        Tool(
            name="chat_completion",
            description="Run a chat-style completion on any of Together AI's 200+ open models (Llama 3.3, Qwen 3, DeepSeek, Mixtral, etc.). OpenAI-compatible request shape. Returns the model's reply plus token usage.",
            inputSchema={
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "Together AI model id, e.g. 'meta-llama/Llama-3.3-70B-Instruct-Turbo'"},
                    "messages": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "role": {"type": "string", "enum": ["system", "user", "assistant", "tool"]},
                                "content": {"type": "string"}
                            },
                            "required": ["role", "content"]
                        }
                    },
                    "max_tokens": {"type": "integer", "minimum": 1, "maximum": 32768},
                    "temperature": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                    "top_p": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "stop": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["model", "messages"]
            }
        ),
        Tool(
            name="text_completion",
            description="Run a legacy text completion on a base model. Useful for code completion, raw-prompt-style use cases, and models that do not have a chat template.",
            inputSchema={
                "type": "object",
                "properties": {
                    "model": {"type": "string"},
                    "prompt": {"type": "string"},
                    "max_tokens": {"type": "integer", "minimum": 1, "maximum": 32768},
                    "temperature": {"type": "number", "minimum": 0.0, "maximum": 2.0},
                    "top_p": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "stop": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["model", "prompt"]
            }
        ),
        Tool(
            name="create_embedding",
            description="Generate an embedding vector for a single string or batch of strings using Together AI's hosted embedding models (BGE, UAE, M2-BERT retrieval). Used to build vector search, RAG, and clustering pipelines on top of Together.",
            inputSchema={
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "Embedding model id, e.g. 'BAAI/bge-large-en-v1.5'"},
                    "input": {
                        "oneOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "string"}}
                        ],
                        "description": "Text or list of texts to embed"
                    }
                },
                "required": ["model", "input"]
            }
        ),
        Tool(
            name="list_models",
            description="List all models currently available on Together AI inference. Optional type_filter scopes the result to a single model type (chat, language, embedding, image, moderation, code, rerank).",
            inputSchema={
                "type": "object",
                "properties": {
                    "type_filter": {
                        "type": "string",
                        "enum": ["chat", "language", "embedding", "image", "moderation", "code", "rerank"]
                    }
                },
                "required": []
            }
        ),
        Tool(
            name="create_finetune",
            description="Kick off a fine-tuning job on a Together AI base model with an already-uploaded training file. Gated by TOGETHER_ALLOW_FINETUNE=true since fine-tunes incur real spend on the operator's Together AI account.",
            inputSchema={
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "Base model id, e.g. 'meta-llama/Meta-Llama-3.1-8B-Instruct-Reference'"},
                    "training_file": {"type": "string", "description": "Together AI file id of the uploaded training dataset"},
                    "n_epochs": {"type": "integer", "minimum": 1, "maximum": 20},
                    "learning_rate": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                    "n_checkpoints": {"type": "integer", "minimum": 1, "maximum": 20},
                    "suffix": {"type": "string", "maxLength": 40}
                },
                "required": ["model", "training_file"]
            }
        ),
    ]


def _filter_model_type(models_response: dict[str, Any], type_filter: str | None) -> dict[str, Any]:
    """Filter the /models response by the 'type' field if a filter is provided."""
    if type_filter is None:
        return models_response
    data = models_response.get("data") or models_response
    if isinstance(data, list):
        filtered = [m for m in data if (m.get("type") or m.get("display_type") or "").lower() == type_filter.lower()]
        if isinstance(models_response, dict) and "data" in models_response:
            return {**models_response, "data": filtered}
        return {"data": filtered}
    return models_response


def _build_chat_body(validated: ChatCompletionInput) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": validated.model,
        "messages": [m.model_dump() for m in validated.messages],
    }
    if validated.max_tokens is not None:
        body["max_tokens"] = validated.max_tokens
    if validated.temperature is not None:
        body["temperature"] = validated.temperature
    if validated.top_p is not None:
        body["top_p"] = validated.top_p
    if validated.stop is not None:
        body["stop"] = validated.stop
    return body


def _build_text_body(validated: TextCompletionInput) -> dict[str, Any]:
    body: dict[str, Any] = {"model": validated.model, "prompt": validated.prompt}
    if validated.max_tokens is not None:
        body["max_tokens"] = validated.max_tokens
    if validated.temperature is not None:
        body["temperature"] = validated.temperature
    if validated.top_p is not None:
        body["top_p"] = validated.top_p
    if validated.stop is not None:
        body["stop"] = validated.stop
    return body


def _build_finetune_body(validated: CreateFinetuneInput) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": validated.model,
        "training_file": validated.training_file,
    }
    if validated.n_epochs is not None:
        body["n_epochs"] = validated.n_epochs
    if validated.learning_rate is not None:
        body["learning_rate"] = validated.learning_rate
    if validated.n_checkpoints is not None:
        body["n_checkpoints"] = validated.n_checkpoints
    if validated.suffix is not None:
        body["suffix"] = validated.suffix
    return body


@server.call_tool()
async def call_tool(name: str, arguments: Any) -> list[TextContent]:
    """Dispatch tool calls to their handlers."""
    client = TogetherClient()
    try:
        if name == "chat_completion":
            validated = ChatCompletionInput(**arguments)
            body = _build_chat_body(validated)
            result = await client.post("/chat/completions", body)
            return [TextContent(type="text", text=json.dumps(result))]

        elif name == "text_completion":
            validated = TextCompletionInput(**arguments)
            body = _build_text_body(validated)
            result = await client.post("/completions", body)
            return [TextContent(type="text", text=json.dumps(result))]

        elif name == "create_embedding":
            validated = CreateEmbeddingInput(**arguments)
            body = {"model": validated.model, "input": validated.input}
            result = await client.post("/embeddings", body)
            return [TextContent(type="text", text=json.dumps(result))]

        elif name == "list_models":
            validated = ListModelsInput(**arguments)
            result = await client.get("/models")
            filtered = _filter_model_type(result, validated.type_filter)
            return [TextContent(type="text", text=json.dumps(filtered))]

        elif name == "create_finetune":
            enabled, error = _check_finetune_enabled()
            if not enabled:
                return [TextContent(
                    type="text",
                    text=json.dumps({
                        "error": error,
                        "message": "TOGETHER_ALLOW_FINETUNE must be set to 'true' to enable fine-tune job creation. Fine-tunes incur real spend on your Together AI account.",
                    }),
                )]
            validated = CreateFinetuneInput(**arguments)
            body = _build_finetune_body(validated)
            result = await client.post("/fine-tunes", body)
            return [TextContent(type="text", text=json.dumps(result))]

        else:
            return [TextContent(
                type="text",
                text=json.dumps({"error": "unknown_tool", "name": name}),
            )]
    except TogetherAPIError as e:
        return [TextContent(
            type="text",
            text=json.dumps({
                "error": "together_api_error",
                "status_code": e.status_code,
                "message": e.message,
                "response_body": e.response_body,
            }),
        )]
    except Exception as e:
        return [TextContent(
            type="text",
            text=json.dumps({"error": "internal_error", "message": str(e)}),
        )]
    finally:
        await client.close()


async def main() -> None:
    """Main entry point for the MCP server."""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


def main_sync() -> None:
    """Synchronous wrapper for console script entry point."""
    asyncio.run(main())


if __name__ == "__main__":
    main_sync()
