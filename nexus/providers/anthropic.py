"""Anthropic (Claude) provider."""

from __future__ import annotations

import json

from nexus.providers.base import LLMProvider
from nexus.tools.base import ToolSpec
from nexus.types import Completion, Message, Role, ToolCall


class AnthropicProvider(LLMProvider):
    """Talks to Claude via the official `anthropic` SDK.

    Install with:  pip install anthropic
    Set ANTHROPIC_API_KEY in the environment.
    """

    def __init__(self, model: str = "claude-sonnet-4-6", api_key: str | None = None, **kwargs):
        super().__init__(model, **kwargs)
        try:
            from anthropic import Anthropic
        except ImportError as e:
            raise ImportError(
                "AnthropicProvider needs the 'anthropic' package: pip install anthropic"
            ) from e
        self._client = Anthropic(api_key=api_key) if api_key else Anthropic()

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 4096,
    ) -> Completion:
        system, api_messages = self._to_anthropic(messages)
        kwargs: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": api_messages,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [self._tool_to_anthropic(t) for t in tools]

        resp = self._client.messages.create(**kwargs)
        return self._from_anthropic(resp)

    # --- translation: normalized -> Anthropic ---------------------------------

    @staticmethod
    def _to_anthropic(messages: list[Message]) -> tuple[str, list[dict]]:
        system_parts: list[str] = []
        out: list[dict] = []
        for m in messages:
            if m.role == Role.SYSTEM:
                system_parts.append(m.content)
            elif m.role == Role.USER:
                out.append({"role": "user", "content": m.content})
            elif m.role == Role.ASSISTANT:
                content: list[dict] = []
                if m.content:
                    content.append({"type": "text", "text": m.content})
                for tc in m.tool_calls:
                    content.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                out.append({"role": "assistant", "content": content})
            elif m.role == Role.TOOL:
                res = m.tool_result
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": res.call_id,
                                "content": res.content,
                                "is_error": res.is_error,
                            }
                        ],
                    }
                )
        return "\n\n".join(system_parts), out

    @staticmethod
    def _tool_to_anthropic(spec: ToolSpec) -> dict:
        return {
            "name": spec.name,
            "description": spec.description,
            "input_schema": spec.parameters,
        }

    # --- translation: Anthropic -> normalized ---------------------------------

    @staticmethod
    def _from_anthropic(resp) -> Completion:
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(id=block.id, name=block.name, arguments=block.input)
                )
        msg = Message.assistant("".join(text_parts), tool_calls)
        return Completion(message=msg, stop_reason=resp.stop_reason, raw=resp)
