"""Tool system: registry, specs, and built-ins."""

from nexus.tools.base import Tool, ToolRegistry, ToolSpec
from nexus.tools.builtin import register_builtins

__all__ = ["Tool", "ToolRegistry", "ToolSpec", "register_builtins"]
