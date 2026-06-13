"""Run the harness against a real model.

Swap the provider block to change backends — the agent code is identical.

    export ANTHROPIC_API_KEY=sk-...
    python examples/live_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nexus import Agent, ToolRegistry, register_builtins


def build_provider():
    # --- Local Ollama / Gemma 4 (no API key, fully local): ---
    from nexus.providers import OpenAIProvider

    return OpenAIProvider(model="gemma4",
                          base_url="http://localhost:11434/v1",
                          api_key="ollama")

    # --- Anthropic: ---
    # from nexus.providers import AnthropicProvider
    # return AnthropicProvider(model="claude-sonnet-4-6")

    # --- OpenAI: ---
    # from nexus.providers import OpenAIProvider
    # return OpenAIProvider(model="gpt-4o")


def main() -> None:
    tools = register_builtins(ToolRegistry(), enable_code_exec=True)

    agent = Agent(
        provider=build_provider(),
        tools=tools,
        system_prompt=(
            "You are a careful engineering assistant with access to tools. "
            "Always use the available tools when they can help answer the request. "
            "Do not guess or make up answers — use a tool to get accurate results."
        ),
        on_step=lambda i, c: print(f"[step {i}] {c.stop_reason} "
                                   f"{[t.name for t in c.message.tool_calls]}"),
    )

    result = agent.run(
        "Use the python tool to compute the 20th Fibonacci number, then tell me the value."
    )
    print("\n--- final ---")
    print(result.output)


if __name__ == "__main__":
    main()
