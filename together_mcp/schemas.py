"""Pydantic v2 schemas for Together AI MCP server."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """A single message in a chat conversation."""

    role: Annotated[Literal["system", "user", "assistant", "tool"], Field(description="Message author role")]
    content: Annotated[str, Field(description="Message text content")]

    model_config = {"extra": "forbid"}


class ChatCompletionInput(BaseModel):
    """Input schema for chat_completion tool."""

    model: Annotated[str, Field(description="Together AI model identifier, e.g. 'meta-llama/Llama-3.3-70B-Instruct-Turbo'")]
    messages: Annotated[list[ChatMessage], Field(description="Ordered list of chat messages")]
    max_tokens: Annotated[int | None, Field(default=None, ge=1, le=32768, description="Max tokens to generate")]
    temperature: Annotated[float | None, Field(default=None, ge=0.0, le=2.0, description="Sampling temperature 0-2")]
    top_p: Annotated[float | None, Field(default=None, ge=0.0, le=1.0, description="Top-p nucleus sampling")]
    stop: Annotated[list[str] | None, Field(default=None, description="Optional stop sequences")]

    model_config = {"extra": "forbid"}


class TextCompletionInput(BaseModel):
    """Input schema for text_completion tool."""

    model: Annotated[str, Field(description="Together AI model identifier")]
    prompt: Annotated[str, Field(description="Raw text prompt to complete")]
    max_tokens: Annotated[int | None, Field(default=None, ge=1, le=32768, description="Max tokens to generate")]
    temperature: Annotated[float | None, Field(default=None, ge=0.0, le=2.0, description="Sampling temperature")]
    top_p: Annotated[float | None, Field(default=None, ge=0.0, le=1.0, description="Top-p nucleus sampling")]
    stop: Annotated[list[str] | None, Field(default=None, description="Optional stop sequences")]

    model_config = {"extra": "forbid"}


class CreateEmbeddingInput(BaseModel):
    """Input schema for create_embedding tool."""

    model: Annotated[str, Field(description="Embedding model identifier, e.g. 'BAAI/bge-large-en-v1.5' or 'togethercomputer/m2-bert-80M-8k-retrieval'")]
    input: Annotated[str | list[str], Field(description="Text or list of texts to embed")]

    model_config = {"extra": "forbid"}


class ListModelsInput(BaseModel):
    """Input schema for list_models tool."""

    type_filter: Annotated[
        Literal["chat", "language", "embedding", "image", "moderation", "code", "rerank"] | None,
        Field(default=None, description="Optional filter by model type"),
    ]

    model_config = {"extra": "forbid"}


class CreateFinetuneInput(BaseModel):
    """Input schema for create_finetune tool."""

    model: Annotated[str, Field(description="Base model to fine-tune, e.g. 'meta-llama/Meta-Llama-3.1-8B-Instruct-Reference'")]
    training_file: Annotated[str, Field(description="Together AI file ID of the uploaded training dataset")]
    n_epochs: Annotated[int | None, Field(default=None, ge=1, le=20, description="Number of training epochs")]
    learning_rate: Annotated[float | None, Field(default=None, gt=0.0, le=1.0, description="Learning rate (e.g. 1e-5)")]
    n_checkpoints: Annotated[int | None, Field(default=None, ge=1, le=20, description="Number of checkpoints to keep")]
    suffix: Annotated[str | None, Field(default=None, max_length=40, description="Optional suffix for the fine-tuned model name")]

    model_config = {"extra": "forbid"}
