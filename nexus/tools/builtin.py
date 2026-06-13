"""A small set of general-purpose tools.

These make a fresh agent useful out of the box. Domain tools (market data,
exchange orders, ...) get registered the same way on top of these.

SECURITY NOTE: `python` and `shell` execute arbitrary code with the agent's
privileges. They are not sandboxed. Only enable them in a trusted/isolated
environment, or replace them with sandboxed equivalents.
"""

from __future__ import annotations

import io
import subprocess
import contextlib

from nexus.tools.base import ToolRegistry


def register_builtins(registry: ToolRegistry, *, enable_code_exec: bool = False) -> ToolRegistry:
    """Register the built-in tools. Code-execution tools are opt-in."""

    @registry.register(
        "read_file",
        "Read a UTF-8 text file and return its contents.",
        {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "File path"}},
            "required": ["path"],
        },
    )
    def read_file(path: str) -> str:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    @registry.register(
        "write_file",
        "Write text to a file, overwriting it. Returns bytes written.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    )
    def write_file(path: str, content: str) -> str:
        with open(path, "w", encoding="utf-8") as f:
            n = f.write(content)
        return f"wrote {n} chars to {path}"

    @registry.register(
        "http_get",
        "HTTP GET a URL and return the response body (truncated to 10k chars).",
        {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    )
    def http_get(url: str) -> str:
        import urllib.request

        with urllib.request.urlopen(url, timeout=30) as resp:
            return resp.read(10_000).decode("utf-8", errors="replace")

    if enable_code_exec:
        _register_code_tools(registry)

    return registry


def _register_code_tools(registry: ToolRegistry) -> None:
    @registry.register(
        "python",
        "Execute Python code and return stdout. State does NOT persist between calls.",
        {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python source"}},
            "required": ["code"],
        },
    )
    def python(code: str) -> str:
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(code, {"__name__": "__main__"})  # noqa: S102 - documented risk
        except Exception as e:  # noqa: BLE001
            return f"{buf.getvalue()}\n[error] {type(e).__name__}: {e}"
        return buf.getvalue() or "(no output)"

    @registry.register(
        "shell",
        "Run a shell command and return combined stdout/stderr.",
        {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    )
    def shell(command: str) -> str:
        proc = subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=60
        )
        return (proc.stdout + proc.stderr) or f"(exit {proc.returncode}, no output)"
