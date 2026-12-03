"""Output-context scoping, workspace arguments, and read confinement.

Regressions from 0.5.2: the output root was a process global that a run
never cleared; the default ``workspace='./workspace'`` argument was
rejected whenever the root was elsewhere; files written to ``artifacts/``
could not be read back by the name they were written under; read tools
accepted any path; ``apab mcp serve`` without a config pointed at
``<cwd>/workspace`` (``/workspace`` under Claude Desktop).
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from apab.core.workspace import (
    output_root,
    resolve_input_path,
    resolve_output_path,
    resolve_workspace_arg,
    set_output_context,
)
from apab.emtool.importers import write_touchstone

FIXTURE = Path(__file__).parent / "fixtures" / "patch_28ghz_synthetic.s2p"


def _tool(name: str, **args: Any) -> Any:
    from apab.mcp.server import get_mcp

    return asyncio.run(get_mcp()._tool_manager._tools[name].run(args))


# ── scoping ───────────────────────────────────────────────────────────────


class TestScoping:
    def test_thread_does_not_see_or_change_callers_root(self, tmp_path: Path) -> None:
        set_output_context(tmp_path / "main")
        seen: dict[str, Path] = {}

        def worker() -> None:
            set_output_context(tmp_path / "worker")
            seen["worker"] = output_root()

        t = threading.Thread(target=worker)
        t.start()
        t.join()
        assert seen["worker"] == (tmp_path / "worker").resolve()
        assert output_root() == (tmp_path / "main").resolve()

    def test_run_restores_previous_root(self, tmp_path: Path) -> None:
        from apab.agent.orchestrator import AgentOrchestrator
        from apab.core.schemas import ProjectConfig, ProjectMeta

        before = output_root()
        provider = MagicMock()
        provider.name = "fake"
        provider.last_usage = None
        provider.chat.return_value = {"role": "assistant", "content": "ok", "tool_calls": None}
        cfg = ProjectConfig(project=ProjectMeta(name="t", workspace=str(tmp_path / "ws")))
        AgentOrchestrator(cfg, provider=provider).run_to_completion("hi", max_turns=1)
        assert output_root() == before

    def test_tool_run_from_inside_event_loop_sees_root(self, tmp_path: Path) -> None:
        # The dispatcher runs tools on a worker thread when a loop is running.
        from apab.agent.tool_dispatch import ToolDispatcher

        root = tmp_path / "loop_root"
        set_output_context(root)

        async def call() -> str:
            return ToolDispatcher().dispatch(
                "pattern_plot_cuts",
                {"nx": 4, "ny": 4, "dx_m": 0.005, "dy_m": 0.005, "freq_hz": 28e9},
            )

        import json

        result = json.loads(asyncio.run(call()))
        assert result["status"] == "saved", result
        assert Path(result["output_path"]).is_relative_to(root.resolve())


# ── workspace arguments ───────────────────────────────────────────────────


class TestWorkspaceArg:
    @pytest.mark.parametrize("value", ["", ".", "./workspace", "workspace"])
    def test_default_values_mean_the_root(self, tmp_path: Path, value: str) -> None:
        set_output_context(tmp_path / "root")
        assert resolve_workspace_arg(value) == (tmp_path / "root").resolve()

    def test_relative_value_is_under_root(self, tmp_path: Path) -> None:
        set_output_context(tmp_path / "root")
        assert resolve_workspace_arg("proj") == (tmp_path / "root" / "proj").resolve()

    def test_absolute_outside_root_rejected(self, tmp_path: Path) -> None:
        set_output_context(tmp_path / "root")
        with pytest.raises(ValueError):
            resolve_workspace_arg(str(tmp_path / "elsewhere"))

    def test_save_with_default_workspace_succeeds(self, tmp_path: Path) -> None:
        set_output_context(tmp_path / "root")
        result = _tool("io_save_hdf5", run_id="r1", data_json='{"a": 1}')
        assert result["status"] == "saved", result
        assert Path(result["filepath"]).is_relative_to((tmp_path / "root").resolve())


# ── reads ─────────────────────────────────────────────────────────────────


class TestReadPaths:
    def test_bare_name_finds_file_written_to_output_dir(self, tmp_path: Path) -> None:
        set_output_context(tmp_path)
        written = write_touchstone(resolve_output_path("cell.s1p"), [1e9, 2e9],
                                   [np.array([[0.5]]), np.array([[0.4]])])
        assert resolve_input_path("cell.s1p") == Path(written).resolve()

    def test_relative_path_falls_back_to_root(self, tmp_path: Path) -> None:
        set_output_context(tmp_path)
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "m.s2p").write_text("x")
        assert resolve_input_path("data/m.s2p") == (tmp_path / "data" / "m.s2p").resolve()

    def test_outside_root_rejected(self, tmp_path: Path) -> None:
        set_output_context(tmp_path / "root")
        with pytest.raises(ValueError, match="into the workspace"):
            resolve_input_path(str(FIXTURE))

    def test_traversal_rejected(self, tmp_path: Path) -> None:
        set_output_context(tmp_path)
        with pytest.raises(ValueError):
            resolve_input_path("../secret.s2p")

    def test_import_reads_back_by_written_name(self, tmp_path: Path) -> None:
        set_output_context(tmp_path)
        write_touchstone(resolve_output_path("cell.s1p"), [1e9, 2e9],
                         [np.array([[0.5]]), np.array([[0.4]])])
        result = _tool("io_import_touchstone", filepath="cell.s1p")
        assert result["status"] == "imported", result

    @pytest.mark.parametrize(
        ("tool", "args"),
        [
            ("io_import_touchstone", {}),
            ("emtool_import_results", {}),
            ("project_validate", None),
        ],
    )
    def test_read_tools_refuse_outside_root(
        self, tmp_path: Path, tool: str, args: dict[str, Any] | None
    ) -> None:
        set_output_context(tmp_path / "root")
        if args is None:
            result = _tool(tool, config_path=str(FIXTURE))
            assert result["valid"] is False
        else:
            result = _tool(tool, filepath=str(FIXTURE), **args)
            assert result["status"] == "failed"
        assert "into the workspace" in result["error"]

    def test_compare_refuses_outside_root(self, tmp_path: Path) -> None:
        set_output_context(tmp_path / "root")
        result = _tool("compare_sim_measured", sim_path=str(FIXTURE),
                       measured_path=str(FIXTURE), run_id="r1")
        assert result["status"] == "failed"
        assert "into the workspace" in result["error"]

    def test_compare_reads_inside_root(self, tmp_path: Path) -> None:
        set_output_context(tmp_path)
        shutil.copy(FIXTURE, tmp_path / FIXTURE.name)
        meta = FIXTURE.parent / (FIXTURE.name + ".meta.yaml")
        if not meta.exists():
            meta = FIXTURE.with_suffix(".meta.yaml")
        shutil.copy(meta, tmp_path / meta.name)
        result = _tool("compare_sim_measured", sim_path=FIXTURE.name,
                       measured_path=FIXTURE.name, run_id="r1")
        assert result["rmse_db"] == pytest.approx(0.0, abs=1e-9), result


# ── mcp serve without a config ────────────────────────────────────────────


class TestServeWithoutConfig:
    def _serve(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from apab.commands.mcp_serve import cmd_mcp_serve

        monkeypatch.chdir(tmp_path)
        with patch("apab.mcp.server.run_server"):
            cmd_mcp_serve(argparse.Namespace(config="missing.yaml", transport="stdio"))

    def test_uses_apab_workspace_env(self, tmp_path: Path,
                                     monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("APAB_WORKSPACE", str(tmp_path / "envws"))
        self._serve(tmp_path, monkeypatch)
        assert output_root() == (tmp_path / "envws").resolve()

    def test_falls_back_to_user_data_dir(self, tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("APAB_WORKSPACE", raising=False)
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "home" / ".local" / "share"))
        (tmp_path / "cwd").mkdir()
        self._serve(tmp_path / "cwd", monkeypatch)
        root = output_root()
        assert root.is_relative_to((tmp_path / "home").resolve())
        assert not root.is_relative_to((tmp_path / "cwd").resolve())

    def test_stdout_stays_clean_for_stdio(self, tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch,
                                          capsys: pytest.CaptureFixture[str]) -> None:
        # stdout carries JSON-RPC under the stdio transport.
        monkeypatch.setenv("APAB_WORKSPACE", str(tmp_path / "envws"))
        self._serve(tmp_path, monkeypatch)
        out, err = capsys.readouterr()
        assert out == ""
        assert str((tmp_path / "envws").resolve()) in err

    def test_config_workspace_relative_to_config_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from apab.commands.mcp_serve import cmd_mcp_serve

        proj = tmp_path / "proj"
        proj.mkdir()
        (proj / "apab.yaml").write_text("project:\n  name: p\n  workspace: ./workspace\n")
        elsewhere = tmp_path / "cwd"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        with patch("apab.mcp.server.run_server"):
            cmd_mcp_serve(argparse.Namespace(config=str(proj / "apab.yaml"), transport="stdio"))
        assert output_root() == (proj / "workspace").resolve()


# ── Ollama ping ───────────────────────────────────────────────────────────


class TestOllamaPing:
    def _provider(self, api_key: str | None) -> Any:
        from apab.providers.ollama import OllamaProvider

        with patch("ollama.Client"):
            return OllamaProvider(model="qwen2.5-coder:14b", base_url="https://ollama.example",
                                  api_key=api_key)

    def test_sends_bearer_key(self) -> None:
        provider = self._provider("sekret")
        resp = MagicMock()
        resp.json.return_value = {"models": [{"name": "qwen2.5-coder:14b"}]}
        with patch("httpx.get", return_value=resp) as get:
            ok, _ = provider.ping()
        assert ok
        assert get.call_args.kwargs["headers"]["Authorization"] == "Bearer sekret"

    def test_http_error_is_reported_not_raised(self) -> None:
        import httpx

        provider = self._provider("wrong")
        request = httpx.Request("GET", "https://ollama.example/api/tags")
        response = httpx.Response(401, request=request)
        resp = MagicMock()
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "401", request=request, response=response
        )
        with patch("httpx.get", return_value=resp):
            ok, msg = provider.ping()
        assert not ok
        assert "401" in msg
