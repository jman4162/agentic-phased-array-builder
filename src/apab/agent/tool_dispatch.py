"""Tool dispatch: extract MCP tool schemas and execute tool calls."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import json
import logging
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

# Module-level executor reused across all dispatches to avoid per-call overhead.
_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)


def _argument_errors(exc: BaseException) -> str | None:
    """One-line summary if *exc* is an argument-validation failure, else None.

    Tool.run wraps the pydantic ValidationError raised for bad arguments in a
    ToolError, so look at the exception and its cause.
    """
    from pydantic import ValidationError

    for candidate in (exc, exc.__cause__):
        if isinstance(candidate, ValidationError):
            return "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or '<args>'}: {err['msg']}"
                for err in candidate.errors()
            )
    return None


class ToolDispatcher:
    """Bridges the LLM's tool calls to the MCP server's tool implementations."""

    def __init__(self, redaction_mode: str = "none") -> None:
        self._audit_log: list[dict[str, Any]] = []
        self._redaction_mode = redaction_mode

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """Extract tool schemas from the MCP server in LLM-friendly format."""
        from apab.mcp.server import get_mcp

        server = get_mcp()
        tools = server._tool_manager._tools

        schemas = []
        for name, tool in tools.items():
            schema = {
                "name": name,
                "description": tool.description or "",
                "inputSchema": tool.parameters if hasattr(tool, "parameters") else {},
            }
            schemas.append(schema)
        return schemas

    def dispatch(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Execute a tool call and return the JSON result string.

        Uses asyncio to call the async tool function from a sync context.
        """
        from apab.mcp.server import get_mcp

        server = get_mcp()
        tools = server._tool_manager._tools

        if tool_name not in tools:
            error = {"error": f"Unknown tool: {tool_name}"}
            self._log_call(tool_name, arguments, error)
            return json.dumps(error)

        tool = tools[tool_name]

        try:
            # Run the async tool through Tool.run so arguments are validated
            # against the tool schema (Literal choices, bounds, types) exactly
            # as an external MCP client's call would be.
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop and loop.is_running():
                # We're inside an async context — use the shared executor,
                # carrying this context (output root, trace) to the worker.
                ctx = contextvars.copy_context()
                result = _executor.submit(
                    ctx.run, asyncio.run, tool.run(arguments)
                ).result()
            else:
                result = asyncio.run(tool.run(arguments))

            self._log_call(tool_name, arguments, result)
            return json.dumps(result, default=str)

        except Exception as e:
            error = {"error": str(e), "tool": tool_name}
            self._log_call(tool_name, arguments, error)
            rejected = _argument_errors(e)
            if rejected is not None:
                # A model sending a bad argument is routine: one line, no traceback.
                logger.warning("Rejected arguments for %s: %s", tool_name, rejected)
            else:
                logger.exception("Tool dispatch failed: %s", tool_name)
            return json.dumps(error)

    def _log_call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        result: Any,
    ) -> None:
        """Append an entry to the audit log, respecting redaction mode."""
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tool": tool_name,
        }

        # Correlate with the active trace when observability is on.
        from apab.observability import current_trace_ids

        ids = current_trace_ids()
        if ids:
            entry["trace_id"], entry["span_id"] = ids

        if self._redaction_mode == "strict":
            entry["arguments"] = "[REDACTED]"
            entry["result_summary"] = "[REDACTED]"
        elif self._redaction_mode == "metadata_only":
            entry["arguments"] = list(arguments.keys())
            entry["result_summary"] = _summarise(result)
        else:
            entry["arguments"] = arguments
            entry["result_summary"] = _summarise(result)

        self._audit_log.append(entry)

    def save_audit_log(self, path: str | Any) -> None:
        """Persist the audit log to a JSON file."""
        from pathlib import Path

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self._audit_log, indent=2, default=str))

    @property
    def audit_log(self) -> list[dict[str, Any]]:
        """Return a copy of the audit log."""
        return list(self._audit_log)

    def clear_audit_log(self) -> None:
        """Forget earlier calls; each run's audit.json holds only its own."""
        self._audit_log.clear()


def _summarise(result: Any, max_len: int = 200) -> str:
    """Create a short summary of a result for the audit log."""
    text = str(result)
    if len(text) > max_len:
        return text[:max_len] + "..."
    return text
