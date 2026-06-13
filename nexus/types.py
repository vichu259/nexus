"""Normalized data types shared across the harness.

Every provider translates its own API format to/from these types, so the
agent loop and tools never deal with provider-specific shapes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class ToolCall:
    """A request from the model to invoke a tool."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    """The outcome of executing a ToolCall, fed back to the model."""

    call_id: str
    content: str
    is_error: bool = False


@dataclass
class Message:
    """One turn in the conversation, normalized across providers."""

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Set when role == TOOL: which call this message answers.
    tool_result: ToolResult | None = None

    @classmethod
    def system(cls, content: str) -> "Message":
        return cls(role=Role.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str) -> "Message":
        return cls(role=Role.USER, content=content)

    @classmethod
    def assistant(cls, content: str = "", tool_calls: list[ToolCall] | None = None) -> "Message":
        return cls(role=Role.ASSISTANT, content=content, tool_calls=tool_calls or [])

    @classmethod
    def tool(cls, result: ToolResult) -> "Message":
        return cls(role=Role.TOOL, content=result.content, tool_result=result)


@dataclass
class Completion:
    """What a provider returns from one model call."""

    message: Message
    # Why the model stopped: "end_turn", "tool_use", "max_tokens", ...
    stop_reason: str
    raw: Any = None  # provider-native response, for debugging
