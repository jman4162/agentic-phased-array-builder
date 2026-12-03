"""Two-turn tool sessions through each provider's request format.

Each fake SDK client enforces the API's message rules: tool results
reference a tool-call id, assistant tool calls carry ids, roles are ones
the API accepts. Turn 1 returns a tool call; turn 2 must then be a valid
request containing the tool result. The provider unit tests mock the
client and accept any payload, which is how a turn-2 failure on every real
OpenAI, Anthropic and Gemini session went unnoticed.
"""

from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest

from apab.agent.orchestrator import AgentOrchestrator
from apab.core.schemas import ProjectConfig, ProjectMeta

NS = SimpleNamespace

TOOL_ARGS = {"nx": 4, "ny": 4, "dx_m": 0.005, "dy_m": 0.005, "freq_hz": 28e9}


@pytest.fixture()
def config(tmp_path):  # noqa: ANN001
    return ProjectConfig(project=ProjectMeta(name="t", workspace=str(tmp_path / "ws")))


def _run(config: ProjectConfig, provider: Any) -> tuple[str, AgentOrchestrator]:
    orch = AgentOrchestrator(config, provider=provider)
    answer = orch.run_to_completion("Compute the pattern of a 4x4 array at 28 GHz", max_turns=4)
    return answer, orch


# ── OpenAI ────────────────────────────────────────────────────────────────


class _OpenAIClient:
    def __init__(self) -> None:
        self.requests: list[list[dict[str, Any]]] = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, model: str, messages: list[dict[str, Any]], **kw: Any) -> Any:
        self.requests.append(messages)
        known_ids: set[str] = set()
        for m in messages:
            assert m["role"] in {"system", "user", "assistant", "tool"}, m
            if m["role"] == "assistant" and m.get("tool_calls") is not None:
                for tc in m["tool_calls"]:
                    assert tc["type"] == "function"
                    assert tc["id"]
                    assert isinstance(tc["function"]["arguments"], str)
                    json.loads(tc["function"]["arguments"])
                    known_ids.add(tc["id"])
            if m["role"] == "tool":
                assert m["tool_call_id"] in known_ids, "tool message without a known tool_call_id"
                assert isinstance(m["content"], str)
        usage = NS(prompt_tokens=10, completion_tokens=5)
        if len(self.requests) == 1:
            tc = NS(
                id="call_abc",
                type="function",
                function=NS(name="pattern_compute", arguments=json.dumps(TOOL_ARGS)),
            )
            msg = NS(role="assistant", content=None, tool_calls=[tc])
        else:
            msg = NS(role="assistant", content="Directivity computed.", tool_calls=None)
        return NS(choices=[NS(message=msg)], usage=usage)


def test_openai_two_turn_session(config: ProjectConfig) -> None:
    from apab.providers.openai import OpenAIProvider

    provider = OpenAIProvider.__new__(OpenAIProvider)
    provider._model = "gpt-4.1-mini"
    provider._client = _OpenAIClient()
    provider._last_usage = None

    answer, orch = _run(config, provider)
    assert answer == "Directivity computed."
    turn2 = provider._client.requests[1]
    assert turn2[-1]["role"] == "tool"
    assert turn2[-1]["tool_call_id"] == "call_abc"
    assert orch.dispatcher.audit_log[0]["tool"] == "pattern_compute"


def test_openai_compatible_two_turn_session(config: ProjectConfig) -> None:
    from apab.providers.openai import OpenAIProvider
    from apab.providers.openai_compat import OpenAICompatibleProvider

    delegate = OpenAIProvider.__new__(OpenAIProvider)
    delegate._model = "m"
    delegate._client = _OpenAIClient()
    delegate._last_usage = None
    provider = OpenAICompatibleProvider.__new__(OpenAICompatibleProvider)
    provider._delegate = delegate

    answer, _ = _run(config, provider)
    assert answer == "Directivity computed."


# ── Anthropic ─────────────────────────────────────────────────────────────


class _AnthropicClient:
    def __init__(self) -> None:
        self.requests: list[list[dict[str, Any]]] = []
        self.messages = NS(create=self._create)

    def _create(self, model: str, max_tokens: int, messages: list[dict[str, Any]],
                **kw: Any) -> Any:
        self.requests.append(messages)
        tool_use_ids: set[str] = set()
        for m in messages:
            assert set(m) <= {"role", "content"}, f"unexpected keys {set(m)}"
            assert m["role"] in {"user", "assistant"}, m
            assert m["content"] is not None and m["content"] != ""
            if isinstance(m["content"], list):
                for block in m["content"]:
                    if block["type"] == "tool_use":
                        assert m["role"] == "assistant" and block["id"]
                        assert isinstance(block["input"], dict)
                        tool_use_ids.add(block["id"])
                    if block["type"] == "tool_result":
                        assert m["role"] == "user"
                        assert block["tool_use_id"] in tool_use_ids
        usage = NS(input_tokens=10, output_tokens=5)
        if len(self.requests) == 1:
            content = [NS(type="tool_use", id="toolu_1", name="pattern_compute", input=TOOL_ARGS)]
        else:
            content = [NS(type="text", text="Directivity computed.")]
        return NS(content=content, usage=usage)


def test_anthropic_two_turn_session(config: ProjectConfig) -> None:
    from apab.providers.anthropic import AnthropicProvider

    provider = AnthropicProvider.__new__(AnthropicProvider)
    provider._model = "claude-sonnet-4-20250514"
    provider._max_tokens = 1024
    provider._client = _AnthropicClient()
    provider._last_usage = None

    answer, _ = _run(config, provider)
    assert answer == "Directivity computed."
    last = provider._client.requests[1][-1]
    assert last["role"] == "user"
    assert last["content"][0]["type"] == "tool_result"
    assert last["content"][0]["tool_use_id"] == "toolu_1"


# ── Gemini ────────────────────────────────────────────────────────────────


class _GeminiModel:
    def __init__(self) -> None:
        self.requests: list[list[dict[str, Any]]] = []

    def generate_content(self, contents: list[dict[str, Any]], tools: Any = None) -> Any:
        self.requests.append(contents)
        called: list[str] = []
        for c in contents:
            assert c["role"] in {"user", "model"}, c
            assert c["parts"], "empty parts"
            for part in c["parts"]:
                if "text" in part:
                    assert part["text"], "empty text part"
                if "function_call" in part:
                    assert c["role"] == "model"
                    called.append(part["function_call"]["name"])
                if "function_response" in part:
                    assert c["role"] == "user"
                    assert part["function_response"]["name"] in called
                    assert isinstance(part["function_response"]["response"], dict)
        usage = NS(prompt_token_count=10, candidates_token_count=5)
        if len(self.requests) == 1:
            fc = NS(name="pattern_compute", args=TOOL_ARGS)
            parts = [NS(function_call=fc, text="")]
        else:
            parts = [NS(function_call=NS(name="", args=None), text="Directivity computed.")]
        return NS(candidates=[NS(content=NS(parts=parts))], usage_metadata=usage)


@pytest.fixture()
def fake_genai(monkeypatch: pytest.MonkeyPatch) -> None:
    genai = types.ModuleType("google.generativeai")
    genai.types = NS(  # type: ignore[attr-defined]
        FunctionDeclaration=lambda **kw: kw, Tool=lambda **kw: kw,
    )
    google = types.ModuleType("google")
    google.generativeai = genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.generativeai", genai)


def test_gemini_two_turn_session(config: ProjectConfig, fake_genai: None) -> None:
    from apab.providers.gemini import GeminiProvider

    provider = GeminiProvider.__new__(GeminiProvider)
    provider._model_name = "gemini-2.5-pro"
    provider._model = _GeminiModel()
    provider._last_usage = None

    answer, _ = _run(config, provider)
    assert answer == "Directivity computed."
    last = provider._model.requests[1][-1]
    assert last["parts"][0]["function_response"]["name"] == "pattern_compute"


# Fields google-generativeai's Schema accepts; anything else raises
# "Unknown field for Schema" when the declaration is built.
_GEMINI_SCHEMA_FIELDS = {
    "type", "format", "description", "nullable", "enum", "items", "properties", "required",
}


def _gemini_schema_problems(schema: dict, path: str) -> list[str]:
    problems = [f"{path}: {key}" for key in schema if key not in _GEMINI_SCHEMA_FIELDS]
    if "enum" in schema and schema.get("type") != "string":
        problems.append(f"{path}: enum on {schema.get('type')}")
    if schema.get("type") == "array" and not isinstance(schema.get("items"), dict):
        problems.append(f"{path}: array without items")
    for name, sub in schema.get("properties", {}).items():
        problems += _gemini_schema_problems(sub, f"{path}.{name}")
    if isinstance(schema.get("items"), dict):
        problems += _gemini_schema_problems(schema["items"], f"{path}[]")
    return problems


def test_gemini_declarations_use_supported_schema_fields() -> None:
    from apab.agent.tool_dispatch import ToolDispatcher
    from apab.providers.gemini import _clean_schema

    problems: list[str] = []
    for tool in ToolDispatcher().get_tool_schemas():
        problems += _gemini_schema_problems(_clean_schema(tool["inputSchema"]), tool["name"])
    assert problems == []


def test_gemini_optional_parameter_becomes_nullable() -> None:
    from apab.providers.gemini import _clean_schema

    out = _clean_schema({
        "type": "object",
        "properties": {
            "n_pulses": {
                "anyOf": [{"type": "integer", "minimum": 1}, {"type": "null"}],
                "default": None,
                "description": "Pulses integrated",
            },
            "swerling": {"type": "integer", "enum": [0, 1, 2, 3, 4], "description": "Case"},
        },
    })
    n = out["properties"]["n_pulses"]
    assert n["type"] == "integer" and n["nullable"] is True
    assert ">= 1" in n["description"]  # the bound still reaches the model
    swerling = out["properties"]["swerling"]
    assert "enum" not in swerling and "0, 1, 2, 3, 4" in swerling["description"]


def test_gemini_nested_arguments_become_plain_json() -> None:
    # The SDK returns nested arguments as proto containers (MapComposite,
    # RepeatedComposite): mappings and sequences that are not dict or list.
    from types import MappingProxyType

    from apab.providers.gemini import _normalise_response

    args = MappingProxyType({
        "variables": (MappingProxyType({"name": "nx", "values": (8, 16)}),),
        "freq_hz": 28e9,
    })
    fc = NS(name="system_trade_study", args=args)
    response = NS(
        candidates=[NS(content=NS(parts=[NS(function_call=fc, text="")]))],
        usage_metadata=NS(prompt_token_count=1, candidates_token_count=1),
    )
    arguments = _normalise_response(response)["tool_calls"][0]["arguments"]
    assert arguments == {"variables": [{"name": "nx", "values": [8, 16]}], "freq_hz": 28e9}
    assert json.loads(json.dumps(arguments)) == arguments


def test_gemini_sdk_builds_every_declaration() -> None:
    pytest.importorskip("google.generativeai")
    from apab.agent.tool_dispatch import ToolDispatcher
    from apab.providers.gemini import _convert_tools

    _convert_tools(ToolDispatcher().get_tool_schemas())  # raises on an unsupported field


# ── Ollama ────────────────────────────────────────────────────────────────


class _OllamaClient:
    def __init__(self) -> None:
        self.requests: list[list[dict[str, Any]]] = []

    def chat(self, model: str, messages: list[dict[str, Any]], **kw: Any) -> Any:
        self.requests.append(messages)
        for m in messages:
            assert m["role"] in {"system", "user", "assistant", "tool"}
            for tc in m.get("tool_calls") or []:
                assert set(tc) == {"function"}
        if len(self.requests) == 1:
            fn = NS(name="pattern_compute", arguments=TOOL_ARGS)
            msg = NS(role="assistant", content="", tool_calls=[NS(function=fn)], thinking=None)
        else:
            msg = NS(role="assistant", content="Directivity computed.", tool_calls=None,
                     thinking=None)
        return NS(message=msg, prompt_eval_count=10, eval_count=5)


def test_ollama_two_turn_session(config: ProjectConfig) -> None:
    from apab.providers.ollama import OllamaProvider

    provider = OllamaProvider.__new__(OllamaProvider)
    provider._model = "qwen2.5-coder:14b"
    provider._client = _OllamaClient()
    provider._last_usage = None
    provider._base_url = "http://localhost:11434"
    provider._api_key = None
    provider._options = {}
    provider._think = None

    answer, _ = _run(config, provider)
    assert answer == "Directivity computed."
    assert provider._client.requests[1][-1]["role"] == "tool"
