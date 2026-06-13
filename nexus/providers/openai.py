"""OpenAI-compatible provider.

Covers OpenAI itself plus anything that speaks the same API: Ollama, LM Studio,
vLLM, together.ai, etc. Point `base_url` at the local/remote server.

Examples:
    OpenAIProvider("gpt-4o")                                   # OpenAI
    OpenAIProvider("llama3.1", base_url="http://localhost:11434/v1",
                   api_key="ollama")                           # local Ollama
"""

from __future__ import annotations

import json

from nexus.providers.base import LLMProvider
from nexus.tools.base import ToolSpec
from nexus.types import Completion, Message, Role, ToolCall


class OpenAIProvider(LLMProvider):
    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs,
    ):
        super().__init__(model, **kwargs)
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError(
                "OpenAIProvider needs the 'openai' package: pip install openai"
            ) from e
        client_kwargs = {}
        if api_key:
            client_kwargs["api_key"] = api_key
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = OpenAI(**client_kwargs)

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 4096,
    ) -> Completion:
        kwargs: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [self._to_openai(m) for m in messages],
        }
        if tools:
            kwargs["tools"] = [self._tool_to_openai(t) for t in tools]

        resp = self._client.chat.completions.create(**kwargs)
        return self._from_openai(resp)

    # --- translation: normalized -> OpenAI ------------------------------------

    @staticmethod
    def _to_openai(m: Message) -> dict:
        if m.role == Role.SYSTEM:
            return {"role": "system", "content": m.content}
        if m.role == Role.USER:
            return {"role": "user", "content": m.content}
        if m.role == Role.ASSISTANT:
            out: dict = {"role": "assistant", "content": m.content or None}
            if m.tool_calls:
                out["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in m.tool_calls
                ]
            return out
        if m.role == Role.TOOL:
            res = m.tool_result
            return {
                "role": "tool",
                "tool_call_id": res.call_id,
                "content": res.content,
            }
        raise ValueError(f"unhandled role: {m.role}")

    @staticmethod
    def _tool_to_openai(spec: ToolSpec) -> dict:
        return {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }

    # --- translation: OpenAI -> normalized ------------------------------------

    @staticmethod
    def _from_openai(resp) -> Completion:
        choice = resp.choices[0]
        msg = choice.message
        tool_calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        norm = Message.assistant(msg.content or "", tool_calls)
        return Completion(message=norm, stop_reason=choice.finish_reason, raw=resp)
