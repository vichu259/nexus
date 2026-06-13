"""Tool definitions and registry.

A tool is a Python callable plus a JSON schema describing its arguments. The
registry holds them; the agent validates the model's calls against the schema
before anything runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ToolSpec:
    """The model-facing description of a tool."""

    name: str
    description: str
    # JSON Schema for the arguments object.
    parameters: dict[str, Any]


class Tool:
    """A registered tool: spec + the function that runs it."""

    def __init__(self, spec: ToolSpec, fn: Callable[..., str]):
        self.spec = spec
        self.fn = fn

    def __call__(self, **kwargs) -> str:
        return self.fn(**kwargs)


class ToolRegistry:
    """Holds the set of tools available to an agent."""

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
    ) -> Callable[[Callable[..., str]], Callable[..., str]]:
        """Decorator that registers the wrapped function as a tool.

        Example:
            @registry.register("echo", "Echo text back",
                {"type": "object",
                 "properties": {"text": {"type": "string"}},
                 "required": ["text"]})
            def echo(text: str) -> str:
                return text
        """

        def decorator(fn: Callable[..., str]) -> Callable[..., str]:
            self._tools[name] = Tool(ToolSpec(name, description, parameters), fn)
            return fn

        return decorator

    def add(self, tool: Tool) -> None:
        self._tools[tool.spec.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools
