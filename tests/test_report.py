"""Tests for the report builder."""

from __future__ import annotations

import json

import pytest

from apab.report.build_report import ReportBuilder


@pytest.fixture()
def run_dir(tmp_path):
    """A run bundle in the layout Workspace.new_run() creates."""
    from apab.core.workspace import Workspace

    ws = Workspace(tmp_path / "ws")
    ws.ensure_dirs()
    ctx = ws.new_run("test_run")
    ctx.ensure_dirs()
    run = ctx.run_dir

    # Write manifest
    manifest = {
        "run_id": "test_run",
        "timestamp": "2024-01-15T12:00:00Z",
        "config_hash": "abc123",
        "geometry_hash": "def456",
        "sweep_hash": "ghi789",
        "solver_version": "edgefem 1.0.0",
        "artifacts": ["artifacts/patterns/pattern.json", "artifacts/plots/cuts.png"],
        "status": "completed",
    }
    (run / "manifest.json").write_text(json.dumps(manifest))

    pattern = {
        "directivity_dbi": 17.5,
        "sidelobe_level_db": -13.2,
        "metadata": {
            "e_plane_hpbw_deg": 10.5,
            "h_plane_hpbw_deg": 11.2,
        },
    }
    (ctx.patterns_dir / "pattern.json").write_text(json.dumps(pattern))

    system = {"eirp_dbw": 45.2, "snr_db": 15.3}
    (ctx.system_dir / "metrics.json").write_text(json.dumps(system))

    (ctx.plots_dir / "cuts.png").write_bytes(b"png")
    # Tools given a bare filename write straight into artifacts/.
    (ctx.artifacts_dir / "pattern_cuts.png").write_bytes(b"png")

    return run


class TestReportBuilder:
    def test_build_markdown(self, run_dir):
        builder = ReportBuilder(run_dir)
        report = builder.build_markdown()

        assert "test_run" in report
        assert "17.50 dBi" in report
        assert "-13.20 dB" in report
        assert "10.50" in report

    def test_markdown_includes_system(self, run_dir):
        builder = ReportBuilder(run_dir)
        report = builder.build_markdown()

        assert "System Analysis" in report
        assert "eirp_dbw" in report

    def test_empty_run_dir(self, tmp_path):
        empty = tmp_path / "empty_run"
        empty.mkdir()

        builder = ReportBuilder(empty)
        report = builder.build_markdown()

        assert "No artifacts found" in report

    def test_manifest_loaded(self, run_dir):
        builder = ReportBuilder(run_dir)
        report = builder.build_markdown()

        assert "abc123" in report
        assert "edgefem 1.0.0" in report

    def test_missing_artifacts_handled(self, tmp_path):
        """Even with a manifest referencing missing files, report shouldn't crash."""
        run = tmp_path / "partial_run"
        run.mkdir()
        manifest = {
            "run_id": "partial_run",
            "timestamp": "2024-01-15T12:00:00Z",
            "artifacts": ["missing/file.json"],
        }
        (run / "manifest.json").write_text(json.dumps(manifest))

        builder = ReportBuilder(run)
        report = builder.build_markdown()
        assert "partial_run" in report


class TestRealRunLayout:
    def test_reads_artifact_subdirectories(self, run_dir):
        md = ReportBuilder(run_dir).build_markdown()
        assert "17.50 dBi" in md
        assert "eirp_dbw: 45.2" in md

    def test_links_plots_in_plots_dir_and_artifacts_root(self, run_dir):
        md = ReportBuilder(run_dir).build_markdown()
        assert "(artifacts/plots/cuts.png)" in md
        assert "(artifacts/pattern_cuts.png)" in md


class TestReportFormats:
    def test_html_is_not_offered(self):
        from apab.cli import build_parser

        with pytest.raises(SystemExit):
            build_parser().parse_args(["report", "r1", "--format", "html"])
