"""Nexus REST server.

Exposes the agent harness over HTTP so any client can open a conversation
and exchange messages with the agent.

Usage:
    export ANTHROPIC_API_KEY=sk-...
    uvicorn nexus.server:app --reload

Environment variables:
    NEXUS_PROVIDER       anthropic | openai | ollama  (default: ollama)
    NEXUS_MODEL          model name override (default: provider default)
    NEXUS_SYSTEM_PROMPT  system prompt sent to the agent
    NEXUS_DB             SQLite file path (default: nexus.db)
    OPENAI_BASE_URL      base URL for OpenAI-compatible local servers (e.g. Ollama)
    OLLAMA_BASE_URL      Ollama server URL (default: http://localhost:11434/v1)
"""

from __future__ import annotations

import os
import uuid
from importlib.metadata import version

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from nexus import Agent, ToolRegistry, register_builtins
from nexus.telemetry import Telemetry
from nexus.types import Message, Role

app = FastAPI(title="nexus-harness", version="0.1.0")

# module-level singletons
_conversations: dict[str, list[Message]] = {}
_telemetry = Telemetry(db_path=os.getenv("NEXUS_DB", "nexus.db"))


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


def _build_agent(conversation_id: str) -> Agent:
    tools = register_builtins(ToolRegistry())
    return Agent(
        provider=_build_provider(),
        tools=tools,
        system_prompt=os.getenv(
            "NEXUS_SYSTEM_PROMPT",
            "You are a helpful assistant with access to tools. "
            "Always use the available tools when they can help answer the request. "
            "Do not guess or make up answers — use a tool to get accurate results.",
        ),
        on_step=_telemetry.make_on_step(conversation_id),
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
    content: str | None = None
    tool_calls: list[dict] | None = None
    tool_result: dict | None = None

class HistoryResponse(BaseModel):
    id: str
    messages: list[MessageOut]


# --- conversation routes ---

@app.post("/conversations", response_model=ConversationCreated, status_code=201)
def create_conversation():
    """Open a new conversation. Returns an id to use in subsequent requests."""
    cid = str(uuid.uuid4())
    _conversations[cid] = []
    _telemetry.record_conversation(cid)
    return ConversationCreated(id=cid)


@app.post("/conversations/{conversation_id}/chat", response_model=ChatResponse)
def chat(conversation_id: str, req: ChatRequest):
    """Send a message. The agent runs and returns its reply."""
    if conversation_id not in _conversations:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    agent = _build_agent(conversation_id)
    prev_len = len(_conversations[conversation_id])
    result = agent.run(req.message, history=_conversations[conversation_id])
    _conversations[conversation_id] = result.messages
    _telemetry.record_messages(conversation_id, result.messages[prev_len:])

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

    messages = []
    for m in _conversations[conversation_id]:
        if m.role == Role.TOOL:
            messages.append(MessageOut(
                role="tool",
                tool_result={"call_id": m.tool_result.call_id, "content": m.tool_result.content, "is_error": m.tool_result.is_error},
            ))
        elif m.role == Role.ASSISTANT:
            messages.append(MessageOut(
                role="assistant",
                content=m.content or None,
                tool_calls=[{"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in m.tool_calls] or None,
            ))
        else:
            messages.append(MessageOut(role=m.role.value, content=m.content))
    return HistoryResponse(id=conversation_id, messages=messages)


@app.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str):
    """Delete a conversation and its history."""
    if conversation_id not in _conversations:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    del _conversations[conversation_id]


# --- metrics routes ---

@app.get("/metrics")
def get_metrics():
    """Return aggregated telemetry data for charting."""
    return {
        "summary": _telemetry.summary(),
        "tokens_over_time": _telemetry.tokens_over_time(),
        "conversations_over_time": _telemetry.conversations_over_time(),
        "tool_usage": _telemetry.tool_usage(),
        "recent_conversations": _telemetry.recent_conversations(),
    }


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    """Simple HTML dashboard with charts."""
    return HTMLResponse(_DASHBOARD_HTML)


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Nexus Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4/dist/chart.umd.min.js"></script>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: system-ui, sans-serif; background: #0f1117; color: #e2e8f0; padding: 24px; }
    h1 { font-size: 1.4rem; font-weight: 600; margin-bottom: 24px; color: #f8fafc; }
    .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-bottom: 32px; }
    .card { background: #1e2130; border-radius: 10px; padding: 20px; }
    .card .label { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }
    .card .value { font-size: 2rem; font-weight: 700; margin-top: 6px; color: #f8fafc; }
    .charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 24px; }
    .chart-box { background: #1e2130; border-radius: 10px; padding: 20px; }
    .chart-box h2 { font-size: 0.85rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 16px; }
    canvas { max-height: 240px; }
    .recent { margin-top: 32px; background: #1e2130; border-radius: 10px; padding: 20px; }
    .recent h2 { font-size: 0.85rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 16px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    th { text-align: left; color: #64748b; padding: 6px 12px; border-bottom: 1px solid #2d3348; }
    td { padding: 8px 12px; border-bottom: 1px solid #1a1f2e; color: #cbd5e1; }
    tr:last-child td { border-bottom: none; }
  </style>
</head>
<body>
  <h1>Nexus Dashboard</h1>

  <div class="cards" id="cards"></div>

  <div class="charts">
    <div class="chart-box">
      <h2>Tokens over time</h2>
      <canvas id="tokensChart"></canvas>
    </div>
    <div class="chart-box">
      <h2>Conversations per day</h2>
      <canvas id="convsChart"></canvas>
    </div>
    <div class="chart-box">
      <h2>Tool usage</h2>
      <canvas id="toolsChart"></canvas>
    </div>
  </div>

  <div class="recent">
    <h2>Recent conversations</h2>
    <table>
      <thead><tr><th>ID</th><th>Created</th><th>Steps</th><th>Tokens</th></tr></thead>
      <tbody id="recentBody"></tbody>
    </table>
  </div>

<script>
const CHART_DEFAULTS = {
  color: '#94a3b8',
  borderColor: '#2d3348',
};
Chart.defaults.color = '#94a3b8';

async function load() {
  const data = await fetch('/metrics').then(r => r.json());
  const { summary, tokens_over_time, conversations_over_time, tool_usage, recent_conversations } = data;

  // --- summary cards ---
  const cardDefs = [
    { label: 'Conversations', value: summary.total_conversations },
    { label: 'User messages', value: summary.total_user_messages },
    { label: 'Total tokens', value: summary.total_tokens.toLocaleString() },
    { label: 'Input tokens',  value: summary.total_input_tokens.toLocaleString() },
    { label: 'Output tokens', value: summary.total_output_tokens.toLocaleString() },
  ];
  document.getElementById('cards').innerHTML = cardDefs
    .map(c => `<div class="card"><div class="label">${c.label}</div><div class="value">${c.value}</div></div>`)
    .join('');

  // --- tokens over time ---
  new Chart(document.getElementById('tokensChart'), {
    type: 'line',
    data: {
      labels: tokens_over_time.map(r => r.date),
      datasets: [
        { label: 'Input',  data: tokens_over_time.map(r => r.input_tokens),  borderColor: '#6366f1', backgroundColor: '#6366f120', fill: true, tension: 0.3 },
        { label: 'Output', data: tokens_over_time.map(r => r.output_tokens), borderColor: '#22d3ee', backgroundColor: '#22d3ee20', fill: true, tension: 0.3 },
      ],
    },
    options: { plugins: { legend: { position: 'bottom' } }, scales: { x: { grid: { color: '#2d3348' } }, y: { grid: { color: '#2d3348' }, beginAtZero: true } } },
  });

  // --- conversations over time ---
  new Chart(document.getElementById('convsChart'), {
    type: 'bar',
    data: {
      labels: conversations_over_time.map(r => r.date),
      datasets: [{ label: 'Conversations', data: conversations_over_time.map(r => r.count), backgroundColor: '#6366f1' }],
    },
    options: { plugins: { legend: { display: false } }, scales: { x: { grid: { color: '#2d3348' } }, y: { grid: { color: '#2d3348' }, beginAtZero: true } } },
  });

  // --- tool usage ---
  new Chart(document.getElementById('toolsChart'), {
    type: 'bar',
    data: {
      labels: tool_usage.map(r => r.tool),
      datasets: [{ label: 'Calls', data: tool_usage.map(r => r.count), backgroundColor: '#22d3ee' }],
    },
    options: { indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { grid: { color: '#2d3348' }, beginAtZero: true }, y: { grid: { color: '#2d3348' } } } },
  });

  // --- recent conversations table ---
  document.getElementById('recentBody').innerHTML = recent_conversations
    .map(r => `<tr>
      <td style="font-family:monospace;font-size:0.75rem">${r.id}</td>
      <td>${r.created_at.slice(0, 19).replace('T', ' ')}</td>
      <td>${r.steps}</td>
      <td>${r.tokens.toLocaleString()}</td>
    </tr>`)
    .join('');
}

load();
setInterval(load, 10000);  // auto-refresh every 10s
</script>
</body>
</html>
"""
