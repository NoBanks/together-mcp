# together-mcp example usage

Once `together-mcp` is wired into your MCP client (Claude Desktop, Cursor, Cline, Goose, Continue, Hermes, etc.) the agent can call Together AI directly.

## Claude Desktop config (`~/Library/Application Support/Claude/claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "together": {
      "command": "together-mcp",
      "env": {
        "TOGETHER_API_KEY": "your-key-here"
      }
    }
  }
}
```

## Hermes agent config snippet

```yaml
tools:
  mcp_servers:
    - name: together
      command: together-mcp
      env:
        TOGETHER_API_KEY: "${TOGETHER_API_KEY}"
        TOGETHER_ALLOW_FINETUNE: "false"
```

## Five example calls

### 1. Chat completion on Llama 3.3 70B Turbo

```
chat_completion(
  model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
  messages=[
    {"role": "system", "content": "You write tight founder-facing emails."},
    {"role": "user", "content": "Cold email to a Series B engineering lead, 4 sentences, no preamble."}
  ],
  max_tokens=400,
  temperature=0.7
)
```

### 2. Code completion on Qwen 2.5 Coder

```
text_completion(
  model="Qwen/Qwen2.5-Coder-32B-Instruct",
  prompt="def parse_csv_streaming(file_path: str) -> Iterator[dict]:\n    ",
  max_tokens=300,
  stop=["\n\n\n"]
)
```

### 3. Batch embedding 50 product descriptions

```
create_embedding(
  model="BAAI/bge-large-en-v1.5",
  input=[
    "Wireless noise-canceling over-ear headphones with 30-hour battery.",
    "Stainless steel French press, 34 oz, double-walled insulation.",
    ...
  ]
)
```

### 4. List every chat model

```
list_models(type_filter="chat")
```

### 5. Fire a LoRA fine-tune (only with `TOGETHER_ALLOW_FINETUNE=true`)

```
create_finetune(
  model="meta-llama/Meta-Llama-3.1-8B-Instruct-Reference",
  training_file="file-abc123",
  n_epochs=3,
  learning_rate=1e-5,
  suffix="customer-support-tone"
)
```

## Read-only by default

Out of the box, `together-mcp` lets agents query, infer, and embed (all standard usage-based billable operations on the Together AI side). Only `create_finetune` is gated, because a single fine-tune job can run into the hundreds or low thousands of dollars and should never fire from a casual agent prompt.

Set `TOGETHER_ALLOW_FINETUNE=true` only when the operator has reviewed the dataset and confirmed the budget.
