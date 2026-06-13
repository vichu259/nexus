# nexus-harness

An open-source, provider-agnostic harness for building LLM agents in Python.

The goal is a minimal but complete foundation: a reason → act → observe loop that works with any model backend, with tool registration, schema validation, and error recovery built in. No framework lock-in, no mandatory dependencies beyond Python 3.10.

## Why

Most agent frameworks are opinionated about orchestration, memory, and persistence. Nexus is not. It handles exactly one thing well — running the tool-use loop — and gets out of the way. Swap providers, add tools, and wire in your own logic around it.

## Install

```bash
pip install -e ".[all]"        # OpenAI + Anthropic + jsonschema validation
pip install -e ".[anthropic]"  # Claude only
pip install -e ".[openai]"     # OpenAI / Ollama / any OpenAI-compatible API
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

## Supported providers

| Provider | Class | Notes |
|---|---|---|
| Anthropic | `AnthropicProvider` | Requires `ANTHROPIC_API_KEY` |
| OpenAI | `OpenAIProvider` | Requires `OPENAI_API_KEY` |
| Ollama / local | `OpenAIProvider` | Point `base_url` at the local server, `api_key="ollama"` |
| Any OpenAI-compatible | `OpenAIProvider` | vLLM, LM Studio, together.ai, etc. |

Adding a new backend means implementing one method — `complete(messages, tools, max_tokens) -> Completion`.

## Examples

```bash
# No API key needed — runs the loop against a scripted fake model
python examples/offline_demo.py

# Against a real model (edit build_provider() to pick the backend)
python examples/live_demo.py
```

## Project layout

```
nexus/
  agent.py          # the reason → act → observe loop
  types.py          # Message, Completion, ToolCall, ToolResult
  providers/
    base.py         # LLMProvider ABC
    anthropic.py    # Claude
    openai.py       # OpenAI + compatible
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
