"""Google Gemini LLM provider for APAB."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from typing import Any

from apab.providers.usage import ProviderUsage

# Approximate pricing per 1M tokens (as of early 2026).
_COST_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
}


class GeminiProvider:
    """LLM provider backed by the Google Gemini API."""

    def __init__(
        self,
        model: str = "gemini-2.5-pro",
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        import google.generativeai as genai

        if api_key:
            genai.configure(api_key=api_key)

        self._genai = genai
        self._model_name = model
        self._model = genai.GenerativeModel(model)
        self._last_usage: ProviderUsage | None = None

    @property
    def name(self) -> str:
        return "gemini"

    @property
    def last_usage(self) -> ProviderUsage | None:
        return self._last_usage

    def supports_tool_calling(self) -> bool:
        return True

    def supports_streaming(self) -> bool:
        return True

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Send a chat request to Gemini and return a normalised response."""
        gemini_tools = [_convert_tools(tools)] if tools else None
        contents = _convert_messages(messages)

        t0 = time.monotonic()
        response = self._model.generate_content(
            contents,
            tools=gemini_tools,
        )
        latency = time.monotonic() - t0

        self._last_usage = _extract_usage(response, latency, self._model_name)
        return _normalise_response(response)


def _convert_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert the orchestrator's messages to Gemini content format.

    Gemini uses ``"model"`` for the assistant and merges system messages
    into the first user message. Assistant tool calls become
    ``function_call`` parts; tool results become ``function_response``
    parts in a user turn (consecutive results share one turn).
    """
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role", "user")
        text = msg.get("content", "") or ""

        if role == "system":
            system_parts.append(text)
            continue

        if role == "assistant":
            parts: list[dict[str, Any]] = []
            if text:
                parts.append({"text": text})
            for tc in msg.get("tool_calls") or []:
                parts.append({
                    "function_call": {"name": tc["name"], "args": tc.get("arguments") or {}},
                })
            contents.append({"role": "model", "parts": parts or [{"text": "(no content)"}]})
            continue

        if role == "tool":
            try:
                payload = json.loads(text)
            except (json.JSONDecodeError, TypeError):
                payload = text
            if not isinstance(payload, dict):
                payload = {"result": payload}
            part = {"function_response": {"name": msg.get("name", ""), "response": payload}}
            prev = contents[-1] if contents else None
            if prev is not None and prev["role"] == "user" and all(
                "function_response" in p for p in prev["parts"]
            ):
                prev["parts"].append(part)
            else:
                contents.append({"role": "user", "parts": [part]})
            continue

        # Prepend system context to the first user message.
        if system_parts:
            text = "\n\n".join(system_parts) + "\n\n" + text
            system_parts = []

        contents.append({"role": "user", "parts": [{"text": text or "(empty)"}]})

    return contents


def _convert_tools(tools: list[dict[str, Any]]) -> Any:
    """Convert MCP-style tool schemas to a Gemini Tool object.

    Returns a ``genai.types.Tool`` wrapping ``FunctionDeclaration`` objects.
    """
    import google.generativeai as genai

    declarations = []
    for tool in tools:
        schema = tool.get("inputSchema", tool.get("parameters", {}))
        # Strip unsupported keys for Gemini's OpenAPI subset.
        clean_schema = _clean_schema(schema)

        decl = genai.types.FunctionDeclaration(
            name=tool["name"],
            description=tool.get("description", ""),
            parameters=clean_schema if clean_schema.get("properties") else None,
        )
        declarations.append(decl)

    return genai.types.Tool(function_declarations=declarations)


# Fields google-generativeai's Schema accepts; any other key raises
# "Unknown field for Schema" when the FunctionDeclaration is built.
_SCHEMA_FIELDS = (
    "type", "format", "description", "nullable", "enum", "items", "properties", "required",
)

_BOUND_NOTES = (
    ("minimum", ">="), ("exclusiveMinimum", ">"), ("maximum", "<="), ("exclusiveMaximum", "<"),
    ("minItems", "items >="), ("maxItems", "items <="),
)


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Reduce a JSON Schema to the subset Gemini's ``Schema`` accepts.

    ``anyOf [X, null]`` (pydantic's Optional) becomes X with ``nullable``.
    Numeric bounds and non-string enums, which Gemini cannot express, are
    appended to the description so the model still sees them; the MCP
    layer enforces them either way.
    """
    s = dict(schema)
    nullable = False
    any_of = s.pop("anyOf", None)
    if isinstance(any_of, list):
        branches = [b for b in any_of if isinstance(b, dict) and b.get("type") != "null"]
        nullable = len(branches) < len(any_of)
        base = branches[0] if branches else {"type": "string"}
        s = {**base, **s}  # the outer description wins over the branch's

    notes = [f"{label} {s[key]}" for key, label in _BOUND_NOTES if key in s]
    if "enum" in s and s.get("type") != "string":
        notes.append("one of " + ", ".join(str(v) for v in s.pop("enum")))

    out: dict[str, Any] = {}
    for key in _SCHEMA_FIELDS:
        if key not in s:
            continue
        value = s[key]
        if key == "properties" and isinstance(value, dict):
            out[key] = {name: _clean_schema(sub) for name, sub in value.items()}
        elif key == "items":
            out[key] = _clean_schema(value) if isinstance(value, dict) else {"type": "string"}
        else:
            out[key] = value
    if out.get("type") == "array" and "items" not in out:
        out["items"] = {"type": "string"}
    if nullable:
        out["nullable"] = True
    if notes:
        out["description"] = f"{out.get('description', '')} ({'; '.join(notes)})".strip()
    return out


def _plain(value: Any) -> Any:
    """Proto containers (MapComposite, RepeatedComposite) to dict/list, recursively."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_plain(v) for v in value]
    return value


def _normalise_response(response: Any) -> dict[str, Any]:
    """Normalise a Gemini GenerateContentResponse to APAB standard format."""
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    candidate = response.candidates[0]
    for part in candidate.content.parts:
        if hasattr(part, "function_call") and part.function_call.name:
            fc = part.function_call
            # Arguments arrive as proto containers, nested ones included.
            args = _plain(fc.args) if fc.args else {}
            tool_calls.append({
                "name": fc.name,
                "arguments": args,
            })
        elif hasattr(part, "text") and part.text:
            text_parts.append(part.text)

    return {
        "role": "assistant",
        "content": "\n".join(text_parts) if text_parts else None,
        "tool_calls": tool_calls if tool_calls else None,
    }


def _extract_usage(
    response: Any,
    latency: float,
    model: str,
) -> ProviderUsage:
    """Extract token usage and estimate cost from the response."""
    metadata = getattr(response, "usage_metadata", None)
    prompt_tokens = getattr(metadata, "prompt_token_count", 0) or 0
    completion_tokens = getattr(metadata, "candidates_token_count", 0) or 0

    input_cost, output_cost = _COST_PER_1M.get(model, (1.25, 10.00))
    cost = (prompt_tokens * input_cost + completion_tokens * output_cost) / 1_000_000

    return ProviderUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_s=latency,
        cost_estimate_usd=cost,
    )
