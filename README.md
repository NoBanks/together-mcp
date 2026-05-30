# together-mcp

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![MCP](https://img.shields.io/badge/MCP-compatible-green.svg)](https://modelcontextprotocol.io)

MCP server for [Together AI](https://www.together.ai/), the open-source inference + fine-tuning platform serving 200+ open models (Llama 3.3, Qwen 3, DeepSeek, Mixtral, FLUX, BGE, M2-BERT, and more). 5 tools for AI agents to run chat completions, text completions, embeddings, list available models, and create fine-tune jobs (env-gated).

As of May 2026 Together AI does not ship an official MCP server. The only public Together-related MCP in the ecosystem (Asan Stefanski's `togetherai-image`) covers ONLY image generation. This is the first install-ready Python MCP for Together AI's inference + embeddings + fine-tuning surface.

## The 5 tools

| Tool | Purpose | Operation |
|---|---|---|
| `chat_completion` | Run a chat-style completion on any Together AI chat model. OpenAI-compatible shape. | Read (billable on operator's Together account) |
| `text_completion` | Run a legacy text completion on a base model. Useful for code or raw-prompt use cases. | Read (billable) |
| `create_embedding` | Generate embedding vectors for a single string or batch. BGE, UAE, M2-BERT retrieval models. | Read (billable) |
| `list_models` | Enumerate every model currently available on Together AI inference. Optional `type_filter`. | Read |
| `create_finetune` | Kick off a fine-tuning job on a Together AI base model. | Write (env-gated, incurs real spend) |

The `create_finetune` tool is gated behind `TOGETHER_ALLOW_FINETUNE=true` because a single fine-tune job can run hundreds to thousands of dollars on the operator's Together account. The four read-style tools are billable per Together's standard usage-based pricing but are not behind an extra gate since they are the everyday inference path the MCP exists to expose.

## Install

```bash
pip install together-mcp
```

## Configure

```bash
export TOGETHER_API_KEY="your-together-ai-api-key"
export TOGETHER_API_BASE="https://api.together.ai/v1"   # optional, default shown
export TOGETHER_ALLOW_FINETUNE="false"   # set to "true" to enable create_finetune
```

Get an API key from the Together AI dashboard at https://api.together.ai/settings/api-keys. The key is sent as `Authorization: Bearer <key>` on every request. This MCP does NOT mint keys, the operator provisions one and passes it via env var.

## Run

```bash
together-mcp
```

The server speaks MCP over stdio. Wire it into Claude Desktop, Cursor, Cline, Goose, Continue, Hermes, or any MCP-compatible client by adding the binary to the client's MCP server config:

```json
{
  "mcpServers": {
    "together": {
      "command": "together-mcp",
      "env": {
        "TOGETHER_API_KEY": "your-key-here",
        "TOGETHER_ALLOW_FINETUNE": "false"
      }
    }
  }
}
```

## Example queries

Once wired, ask the agent things like:

- "Use Together to run Llama-3.3-70B-Instruct-Turbo and summarize this article in three sentences."
- "Generate embeddings for these 50 product descriptions using BAAI/bge-large-en-v1.5."
- "List every chat model available on Together AI right now."
- "Run a code completion with Qwen-2.5-Coder-32B-Instruct using this prompt as the seed."
- "Start a LoRA fine-tune of Meta-Llama-3.1-8B-Instruct-Reference on training file `file-abc123`." (only works with `TOGETHER_ALLOW_FINETUNE=true`)

## API surface mapped

| Tool | Together AI endpoint | Docs |
|---|---|---|
| `chat_completion` | `POST /v1/chat/completions` | https://docs.together.ai/reference/chat-completions-1 |
| `text_completion` | `POST /v1/completions` | https://docs.together.ai/reference/completions-1 |
| `create_embedding` | `POST /v1/embeddings` | https://docs.together.ai/reference/embeddings-2 |
| `list_models` | `GET /v1/models` | https://docs.together.ai/reference/models-1 |
| `create_finetune` | `POST /v1/fine-tunes` | https://docs.together.ai/docs/fine-tuning-overview |

## Why this matters

Together AI hosts the largest curated catalog of open-source models in production inference (200+ at last count, including the just-released Llama 3.3 70B Turbo, DeepSeek V3, Qwen 3 family, FLUX image models). Agents that need to dynamically pick the right open model for a task, or run cost-optimized inference at scale, hit Together directly rather than a single closed-model provider. This MCP makes that path one tool call away.

Fine-tuning is the higher-leverage half of the API: Together is one of the most economical hosted fine-tune surfaces available, and exposing it through MCP means an agent can take a labeled dataset, kick off a LoRA adapter, and serve the resulting model all from one conversation.

## Build, test, ship

```bash
# Install deps
pip install -e ".[dev]"

# Run tests
pytest

# Build wheel
python -m build

# Publish (when ready)
python -m twine upload dist/*
```

## License

MIT. See `LICENSE`.

## Author

Built by Ryan Hammer ([NoBanks Nearby](https://github.com/NoBanks)). One of 20 production MCP servers shipped to github.com/NoBanks in 75 hours covering field service, commerce, communications, healthcare, dispatching, and now AI inference.

Other Lane B MCPs in the same factory pass: `cartcom-mcp`, `workwave-mcp`, `jobber-mcp`, `mindbody-mcp`, `housecallpro-mcp`, `servicetitan-mcp`, `sendbird-mcp`, `nylas-mcp`, `gorgias-mcp`, `outrank-mcp`, `postscript-mcp`, `mux-mcp`, `daily-mcp`, `toast-mcp`.
