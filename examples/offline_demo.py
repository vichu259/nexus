"""Run the harness end-to-end with NO API key and NO network.

A `ScriptedProvider` stands in for a real LLM: it returns a pre-baked sequence
of completions (first a tool call, then a final answer). This proves the loop,
tool validation, and execution all work before you wire in a real model.

    python examples/offline_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nexus import Agent, Message, ToolRegistry
from nexus.providers.base import LLMProvider
from nexus.types import Completion, ToolCall


class ScriptedProvider(LLMProvider):
    """Returns canned completions in order — a fake model for testing."""

    def __init__(self, script: list[Completion]):
        super().__init__("scripted")
        self._script = script
        self._i = 0

    def complete(self, messages, tools=None, max_tokens=4096) -> Completion:
        c = self._script[self._i]
        self._i += 1
        return c


def main() -> None:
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

    script = [
        Completion(
            message=Message.assistant(
                "I'll add them.",
                [ToolCall(id="call_1", name="add", arguments={"a": 2, "b": 40})],
            ),
            stop_reason="tool_use",
        ),
        Completion(
            message=Message.assistant("The answer is 42."),
            stop_reason="end_turn",
        ),
    ]

    agent = Agent(
        provider=ScriptedProvider(script),
        tools=tools,
        on_step=lambda i, c: print(f"  [step {i}] stop={c.stop_reason}, "
                                   f"tool_calls={[t.name for t in c.message.tool_calls]}"),
    )

    result = agent.run("What is 2 + 40?")
    print("\nfinal output:", result.output)
    print("steps:", result.steps, "| stopped:", result.stopped_reason)
    assert result.output == "The answer is 42.", "loop did not complete correctly"
    print("\nOK — harness loop works.")


if __name__ == "__main__":
    main()
