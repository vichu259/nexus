"""Nexus REST server.

Exposes the agent harness over HTTP so any client can open a conversation
and exchange messages with the agent.

Usage:
    export ANTHROPIC_API_KEY=sk-...
    uvicorn nexus.server:app --reload

Environment variables:
    NEXUS_PROVIDER       anthropic | openai  (default: anthropic)
    NEXUS_MODEL          model name override (default: provider default)
    NEXUS_SYSTEM_PROMPT  system prompt sent to the agent
    OPENAI_BASE_URL      base URL for OpenAI-compatible local servers (e.g. Ollama)
"""

from __future__ import annotations

import os
import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from nexus import Agent, ToolRegistry, register_builtins
from nexus.types import Message, Role

app = FastAPI(title="nexus-harness", version="0.1.0")

# in-memory store: conversation_id -> message history
_conversations: dict[str, list[Message]] = {}


def _build_provider():
    name = os.getenv("NEXUS_PROVIDER", "ollama").lower()
    model = os.getenv("NEXUS_MODEL")
    if name == "anthropic":
        from nexus.providers import AnthropicProvider
        return AnthropicProvider(model or "claude-sonnet-4-6")
    if name == "openai":
        from nexus.providers import OpenAIProvider
        return OpenAIProvider(model or "gpt-4o", base_url=os.getenv("OPENAI_BASE_URL"))
    if name == "ollama":
        from nexus.providers import OpenAIProvider
        return OpenAIProvider(
            model or "gemma4",
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            api_key="ollama",
        )
    raise ValueError(f"Unknown NEXUS_PROVIDER: {name!r}. Choose 'anthropic', 'openai', or 'ollama'.")


def _build_agent() -> Agent:
    tools = register_builtins(ToolRegistry())
    return Agent(
        provider=_build_provider(),
        tools=tools,
        system_prompt=os.getenv("NEXUS_SYSTEM_PROMPT", "You are a helpful assistant."),
    )


# --- request / response models ---

class ConversationCreated(BaseModel):
    id: str

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    reply: str
    steps: int
    stopped_reason: str

class MessageOut(BaseModel):
    role: str
    content: str

class HistoryResponse(BaseModel):
    id: str
    messages: list[MessageOut]


# --- routes ---

@app.post("/conversations", response_model=ConversationCreated, status_code=201)
def create_conversation():
    """Open a new conversation. Returns an id to use in subsequent requests."""
    cid = str(uuid.uuid4())
    _conversations[cid] = []
    return ConversationCreated(id=cid)


@app.post("/conversations/{conversation_id}/chat", response_model=ChatResponse)
def chat(conversation_id: str, req: ChatRequest):
    """Send a message. The agent runs and returns its reply."""
    if conversation_id not in _conversations:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    agent = _build_agent()
    result = agent.run(req.message, history=_conversations[conversation_id])
    _conversations[conversation_id] = result.messages

    return ChatResponse(
        reply=result.output,
        steps=result.steps,
        stopped_reason=result.stopped_reason,
    )


@app.get("/conversations/{conversation_id}", response_model=HistoryResponse)
def get_conversation(conversation_id: str):
    """Return the full message history for a conversation."""
    if conversation_id not in _conversations:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    messages = [
        MessageOut(role=m.role.value, content=m.content)
        for m in _conversations[conversation_id]
        if m.content and m.role in (Role.USER, Role.ASSISTANT, Role.SYSTEM)
    ]
    return HistoryResponse(id=conversation_id, messages=messages)


@app.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str):
    """Delete a conversation and its history."""
    if conversation_id not in _conversations:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    del _conversations[conversation_id]
