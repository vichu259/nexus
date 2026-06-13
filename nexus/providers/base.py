"""The LLM provider abstraction.

The harness talks to models exclusively through this interface. To support a
new backend (a local model, a new API), implement `complete`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from nexus.types import Completion, Message
from nexus.tools.base import ToolSpec


class LLMProvider(ABC):
    """Base class all model backends implement."""

    def __init__(self, model: str, **kwargs):
        self.model = model
        self.options = kwargs

    @abstractmethod
    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 4096,
    ) -> Completion:
        """Send the conversation to the model and return one completion.

        Implementations must:
          1. Translate `messages` to the provider's native format.
          2. Advertise `tools` so the model can request them.
          3. Parse the response back into a normalized Completion.
        """
        ...

    @property
    def name(self) -> str:
        return f"{type(self).__name__}({self.model})"
