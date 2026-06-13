"""SQLite-backed telemetry for the nexus harness.

Plugs into Agent via the on_step callback. Records every step, token usage,
and the final message history so you can observe what the agent does over time.

Usage:
    tel = Telemetry()
    agent = Agent(provider=..., on_step=tel.make_on_step("conv-id"))
    result = agent.run(task)
    tel.record_messages("conv-id", result.messages)
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Callable

from nexus.types import Completion, Message, Role


def _extract_tokens(raw) -> tuple[int, int]:
    """Pull (input_tokens, output_tokens) from a provider response object."""
    usage = getattr(raw, "usage", None)
    if usage is None:
        return 0, 0
    # Anthropic: input_tokens / output_tokens
    # OpenAI:   prompt_tokens / completion_tokens
    inp = getattr(usage, "input_tokens", None) or getattr(usage, "prompt_tokens", 0) or 0
    out = getattr(usage, "output_tokens", None) or getattr(usage, "completion_tokens", 0) or 0
    return inp, out


_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS steps (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    step            INTEGER NOT NULL,
    stop_reason     TEXT,
    input_tokens    INTEGER DEFAULT 0,
    output_tokens   INTEGER DEFAULT 0,
    tool_calls      TEXT    DEFAULT '[]',
    created_at      TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    role            TEXT NOT NULL,
    content         TEXT,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
);
"""


class Telemetry:
    """Records agent activity to a local SQLite database."""

    def __init__(self, db_path: str = "nexus.db"):
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # --- write side ---

    def record_conversation(self, conversation_id: str) -> None:
        now = _now()
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO conversations (id, created_at) VALUES (?, ?)",
                (conversation_id, now),
            )
            self._conn.commit()

    def make_on_step(self, conversation_id: str) -> Callable[[int, Completion], None]:
        """Return an on_step callback bound to a conversation id."""
        def _on_step(step: int, completion: Completion) -> None:
            inp, out = _extract_tokens(completion.raw)
            tool_names = [tc.name for tc in completion.message.tool_calls]
            with self._lock:
                self._conn.execute(
                    """INSERT INTO steps
                       (conversation_id, step, stop_reason, input_tokens, output_tokens, tool_calls, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (conversation_id, step, completion.stop_reason,
                     inp, out, json.dumps(tool_names), _now()),
                )
                self._conn.commit()
        return _on_step

    def record_messages(self, conversation_id: str, messages: list[Message]) -> None:
        rows = [
            (conversation_id, m.role.value, m.content, _now())
            for m in messages
            if m.role in (Role.USER, Role.ASSISTANT) and m.content
        ]
        with self._lock:
            self._conn.executemany(
                "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                rows,
            )
            self._conn.commit()

    # --- read side (for dashboard) ---

    def summary(self) -> dict:
        cur = self._conn.execute("""
            SELECT
                (SELECT COUNT(*) FROM conversations)                             AS total_conversations,
                (SELECT COUNT(*) FROM messages WHERE role = 'user')              AS total_user_messages,
                (SELECT COALESCE(SUM(input_tokens  + output_tokens), 0) FROM steps) AS total_tokens,
                (SELECT COALESCE(SUM(input_tokens),  0) FROM steps)             AS total_input_tokens,
                (SELECT COALESCE(SUM(output_tokens), 0) FROM steps)             AS total_output_tokens
        """)
        return dict(cur.fetchone())

    def tokens_over_time(self) -> list[dict]:
        cur = self._conn.execute("""
            SELECT
                DATE(created_at)      AS date,
                SUM(input_tokens)     AS input_tokens,
                SUM(output_tokens)    AS output_tokens
            FROM steps
            GROUP BY DATE(created_at)
            ORDER BY date
        """)
        return [dict(r) for r in cur.fetchall()]

    def conversations_over_time(self) -> list[dict]:
        cur = self._conn.execute("""
            SELECT DATE(created_at) AS date, COUNT(*) AS count
            FROM conversations
            GROUP BY DATE(created_at)
            ORDER BY date
        """)
        return [dict(r) for r in cur.fetchall()]

    def tool_usage(self) -> list[dict]:
        cur = self._conn.execute("SELECT tool_calls FROM steps WHERE tool_calls != '[]'")
        counts: dict[str, int] = {}
        for row in cur.fetchall():
            for name in json.loads(row[0]):
                counts[name] = counts.get(name, 0) + 1
        return [{"tool": k, "count": v} for k, v in sorted(counts.items(), key=lambda x: -x[1])]

    def recent_conversations(self, limit: int = 20) -> list[dict]:
        cur = self._conn.execute("""
            SELECT
                c.id,
                c.created_at,
                COUNT(DISTINCT s.id)              AS steps,
                COALESCE(SUM(s.input_tokens + s.output_tokens), 0) AS tokens
            FROM conversations c
            LEFT JOIN steps s ON s.conversation_id = c.id
            GROUP BY c.id
            ORDER BY c.created_at DESC
            LIMIT ?
        """, (limit,))
        return [dict(r) for r in cur.fetchall()]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
