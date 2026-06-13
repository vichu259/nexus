"""Nexus: a generic, provider-agnostic agentic harness."""

from nexus.agent import Agent, AgentResult
from nexus.tools.base import Tool, ToolRegistry, ToolSpec
from nexus.tools.builtin import register_builtins
from nexus.types import Completion, Message, Role, ToolCall, ToolResult

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentResult",
    "Tool",
    "ToolRegistry",
    "ToolSpec",
    "register_builtins",
    "Completion",
    "Message",
    "Role",
    "ToolCall",
    "ToolResult",
]
