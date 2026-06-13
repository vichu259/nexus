# nexus-harness

An open-source, provider-agnostic harness for building LLM agents in Python.

The goal is a minimal but complete foundation: a reason → act → observe loop that works with any model backend, with tool registration, schema validation, and error recovery built in. No framework lock-in, no mandatory dependencies beyond Python 3.10.

## Why

Most agent frameworks are opinionated about orchestration, memory, and persistence. Nexus is not. It handles exactly one thing well — running the tool-use loop — and gets out of the way. Swap providers, add tools, and wire in your own logic around it.

## Install

```bash
uv pip install -e ".[all]"        # everything
uv pip install -e ".[anthropic]"  # Claude only
uv pip install -e ".[openai]"     # OpenAI / Ollama / any OpenAI-compatible API
uv pip install -e ".[server]"     # REST server + CLI
```

Core has zero dependencies. Provider extras pull in the relevant SDK.

## Quick start

```python
from nexus import Agent, ToolRegistry
from nexus.providers import AnthropicProvider  # or OpenAIProvider

tools = ToolRegistry()

@tools.register(
    "add",
    "Add two integers.",
    {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    },
)
def add(a: int, b: int) -> str:
    return str(a + b)

agent = Agent(
    provider=AnthropicProvider("claude-sonnet-4-6"),
    tools=tools,
    system_prompt="You are a helpful assistant.",
)

result = agent.run("What is 2 + 40?")
print(result.output)   # "The answer is 42."
```

## REST server

Nexus ships with a REST server so any HTTP client can open a conversation and chat with the agent.

**Start the server:**

```bash
uv pip install -e ".[server]"
nexus serve                        # defaults to Ollama on localhost:11434
nexus serve --port 3000            # custom port
nexus serve --host 0.0.0.0         # expose to the network
nexus serve --reload               # auto-reload on code changes
```

**Provider selection via environment variables:**

| Variable | Default | Description |
|---|---|---|
| `NEXUS_PROVIDER` | `ollama` | `ollama` / `anthropic` / `openai` |
| `NEXUS_MODEL` | provider default | Model name override |
| `NEXUS_SYSTEM_PROMPT` | `You are a helpful assistant.` | Agent system prompt |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Ollama server URL |

```bash
NEXUS_PROVIDER=anthropic ANTHROPIC_API_KEY=sk-... nexus serve
NEXUS_PROVIDER=openai    OPENAI_API_KEY=sk-...    nexus serve
NEXUS_PROVIDER=ollama    NEXUS_MODEL=llama3.1     nexus serve
```

**Endpoints:**

| Method | Path | Description |
|---|---|---|
| `POST` | `/conversations` | Create a new conversation |
| `POST` | `/conversations/{id}/chat` | Send a message, get the agent's reply |
| `GET` | `/conversations/{id}` | Fetch the full message history |
| `DELETE` | `/conversations/{id}` | Delete a conversation |

Interactive API docs available at `http://localhost:8000/docs`.

**Example:**

```bash
# open a conversation
curl -X POST http://localhost:8000/conversations
# → {"id": "abc-123"}

# chat
curl -X POST http://localhost:8000/conversations/abc-123/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is 2 + 40?"}'
# → {"reply": "The answer is 42.", "steps": 2, "stopped_reason": "completed"}
```

## Supported providers

| Provider | Class | Notes |
|---|---|---|
| Ollama (local) | `OpenAIProvider` | No API key needed, runs fully local |
| Anthropic | `AnthropicProvider` | Requires `ANTHROPIC_API_KEY` |
| OpenAI | `OpenAIProvider` | Requires `OPENAI_API_KEY` |
| Any OpenAI-compatible | `OpenAIProvider` | vLLM, LM Studio, together.ai, etc. |

Adding a new backend means implementing one method — `complete(messages, tools, max_tokens) -> Completion`.

## Examples

```bash
# No API key needed — runs the loop against a scripted fake model
python examples/offline_demo.py

# Against a real model (edit build_provider() to pick the backend)
python examples/live_demo.py
```

## Telemetry

Every agent run is recorded to a local SQLite database (`nexus.db` by default). The server wires this up automatically — nothing to configure.

**What is stored:**

- Every agent step: stop reason, input/output tokens, tool calls made
- Final message history (user + assistant turns) per conversation
- Conversation creation timestamps

**Dashboard** — open `http://localhost:8000/dashboard` in your browser:

- Summary cards: total conversations, messages, tokens
- Token usage over time (input vs output)
- Conversations per day
- Tool call breakdown
- Recent conversations table

Auto-refreshes every 10 seconds.

**Raw metrics JSON** at `http://localhost:8000/metrics`.

**Use telemetry outside the server** (e.g. in a script):

```python
from nexus.telemetry import Telemetry

tel = Telemetry("my_runs.db")
tel.record_conversation("run-1")

agent = Agent(
    provider=...,
    on_step=tel.make_on_step("run-1"),
)
result = agent.run("do something")
tel.record_messages("run-1", result.messages)
```

Change the database path via the `NEXUS_DB` env var when using the server:

```bash
NEXUS_DB=/data/nexus.db nexus serve
```

## Project layout

```
nexus/
  agent.py          # the reason → act → observe loop
  types.py          # Message, Completion, ToolCall, ToolResult
  telemetry.py      # SQLite telemetry + dashboard data
  cli.py            # nexus CLI (nexus serve)
  server.py         # FastAPI REST server + /dashboard
  providers/
    base.py         # LLMProvider ABC
    anthropic.py    # Claude
    openai.py       # OpenAI + Ollama + compatible
  tools/
    base.py         # ToolSpec, Tool, ToolRegistry
    builtin.py      # shell, python exec, file I/O built-ins
examples/
  offline_demo.py   # scripted provider, no network
  live_demo.py      # real model
```

## Contributing

PRs welcome. Keep the core dependency-free. New providers go in `nexus/providers/`; new built-in tools go in `nexus/tools/builtin.py`.

## License

MIT
