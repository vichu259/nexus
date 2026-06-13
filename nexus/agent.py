"""The agent harness: the reason -> act -> observe loop.

This is provider- and tool-agnostic. It calls the model, validates any tool
calls against their schema, executes them, feeds results back, and repeats
until the model stops asking for tools or a budget is hit.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

from nexus.providers.base import LLMProvider
from nexus.tools.base import ToolRegistry
from nexus.types import Completion, Message, Role, ToolCall, ToolResult

logger = logging.getLogger("nexus.agent")


@dataclass
class AgentResult:
    """The outcome of a run: final text plus the full transcript."""

    output: str
    messages: list[Message]
    steps: int
    stopped_reason: str  # "completed" | "max_steps"


@dataclass
class Agent:
    provider: LLMProvider
    tools: ToolRegistry = field(default_factory=ToolRegistry)
    system_prompt: str | None = None
    max_steps: int = 20
    max_tokens: int = 4096
    # Called after every step with (step_index, completion). For observability.
    on_step: Callable[[int, Completion], None] | None = None

    def run(self, task: str, history: list[Message] | None = None) -> AgentResult:
        messages: list[Message] = list(history or [])
        if self.system_prompt and not any(m.role == Role.SYSTEM for m in messages):
            messages.insert(0, Message.system(self.system_prompt))
        messages.append(Message.user(task))

        specs = self.tools.specs() if len(self.tools) else None

        for step in range(self.max_steps):
            completion = self.provider.complete(messages, specs, self.max_tokens)
            messages.append(completion.message)

            if self.on_step:
                self.on_step(step, completion)
            logger.debug(
                "step %d: stop=%s tool_calls=%d",
                step,
                completion.stop_reason,
                len(completion.message.tool_calls),
            )

            calls = completion.message.tool_calls
            if not calls:
                return AgentResult(
                    output=completion.message.content,
                    messages=messages,
                    steps=step + 1,
                    stopped_reason="completed",
                )

            for call in calls:
                result = self._execute(call)
                messages.append(Message.tool(result))

        return AgentResult(
            output=_last_text(messages),
            messages=messages,
            steps=self.max_steps,
            stopped_reason="max_steps",
        )

    # --- tool execution -------------------------------------------------------

    def _execute(self, call: ToolCall) -> ToolResult:
        tool = self.tools.get(call.name)
        if tool is None:
            return ToolResult(call.id, f"Error: unknown tool '{call.name}'", is_error=True)

        error = _validate_args(call.arguments, tool.spec.parameters)
        if error:
            return ToolResult(call.id, f"Error: invalid arguments: {error}", is_error=True)

        # Errors are fed back to the model so it can self-correct, rather than
        # crashing the loop.
        try:
            output = tool(**call.arguments)
            return ToolResult(call.id, str(output), is_error=False)
        except Exception as e:  # noqa: BLE001 - intentional: surface to model
            logger.exception("tool %s raised", call.name)
            return ToolResult(call.id, f"Error executing '{call.name}': {e}", is_error=True)


def _validate_args(args: dict, schema: dict) -> str | None:
    """Lightweight schema check. Returns an error string, or None if valid.

    Uses `jsonschema` if installed; otherwise falls back to a required-keys
    check so the harness works with zero extra dependencies.
    """
    try:
        import jsonschema

        try:
            jsonschema.validate(args, schema)
            return None
        except jsonschema.ValidationError as e:
            return e.message
    except ImportError:
        missing = [k for k in schema.get("required", []) if k not in args]
        if missing:
            return f"missing required: {', '.join(missing)}"
        return None


def _last_text(messages: list[Message]) -> str:
    for m in reversed(messages):
        if m.role == Role.ASSISTANT and m.content:
            return m.content
    return ""
