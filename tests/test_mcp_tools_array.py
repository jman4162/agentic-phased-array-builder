"""Tests for MCP array-pattern tools."""

from __future__ import annotations

import os

import pytest

from apab.mcp.tools_array import (
    pattern_compute,
    pattern_multi_beam,
    pattern_null_steer,
    pattern_plot_3d,
    pattern_plot_cuts,
)


@pytest.mark.asyncio
class TestPatternCompute:
    async def test_returns_directivity(self):
        result = await pattern_compute(
            nx=4, ny=4, dx_m=0.005, dy_m=0.005, freq_hz=10e9,
        )
        assert "directivity_dbi" in result
        assert isinstance(result["directivity_dbi"], float)

    async def test_with_steering(self):
        result = await pattern_compute(
            nx=4, ny=4, dx_m=0.005, dy_m=0.005, freq_hz=10e9,
            theta0=15.0, phi0=0.0,
        )
        assert result["metadata"]["theta0_deg"] == 15.0

    async def test_with_taper(self):
        result = await pattern_compute(
            nx=4, ny=4, dx_m=0.005, dy_m=0.005, freq_hz=10e9,
            taper="taylor",
        )
        assert result["directivity_dbi"] is not None


@pytest.mark.asyncio
class TestPatternPlotCuts:
    async def test_saves_plot(self, tmp_path):
        path = tmp_path / "cuts.png"
        result = await pattern_plot_cuts(
            nx=4, ny=4, dx_m=0.005, dy_m=0.005, freq_hz=10e9,
            output_path=str(path),
        )
        assert result["status"] == "saved"
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0

    async def test_relative_path_goes_to_artifacts(self, tmp_path):
        result = await pattern_plot_cuts(
            nx=4, ny=4, dx_m=0.005, dy_m=0.005, freq_hz=10e9, output_path="cuts.png",
        )
        assert result["status"] == "saved"
        assert result["output_path"] == str((tmp_path / "artifacts" / "cuts.png").resolve())
        assert os.path.exists(result["output_path"])

    async def test_absolute_path_outside_workspace_refused(self, tmp_path):
        outside = tmp_path.parent / f"{tmp_path.name}_outside" / "cuts.png"
        result = await pattern_plot_cuts(
            nx=4, ny=4, dx_m=0.005, dy_m=0.005, freq_hz=10e9, output_path=str(outside),
        )
        assert result["status"] == "failed"
        assert "outside the allowed root" in result["error"]
        assert not outside.exists()


@pytest.mark.asyncio
class TestPatternPlot3D:
    async def test_saves_plot(self, tmp_path):
        path = tmp_path / "pattern3d.png"
        result = await pattern_plot_3d(
            nx=4, ny=4, dx_m=0.005, dy_m=0.005, freq_hz=10e9,
            output_path=str(path),
        )
        assert result["status"] == "saved"
        assert os.path.exists(path)


@pytest.mark.asyncio
class TestPatternMultiBeam:
    async def test_multi_beam(self):
        result = await pattern_multi_beam(
            nx=8, ny=8, dx_m=0.005, dy_m=0.005, freq_hz=10e9,
            beam_directions=[[0.0, 0.0], [15.0, 0.0]],
        )
        assert result["n_beams"] == 2
        assert "directivity_dbi" in result


@pytest.mark.asyncio
class TestPatternNullSteer:
    async def test_null_steer(self):
        result = await pattern_null_steer(
            nx=8, ny=8, dx_m=0.005, dy_m=0.005, freq_hz=10e9,
            theta0=0.0, phi0=0.0,
            null_directions=[[30.0, 0.0]],
        )
        assert result["n_nulls"] == 1
        assert "directivity_dbi" in result


@pytest.mark.asyncio
class TestToolContract:
    """The two convention contract tests, back-ported from antenna-cad."""

    async def test_errors_returned_not_raised(self):
        """A failing tool returns {"error", "status": "failed"}, never raises."""
        result = await pattern_plot_cuts(
            nx=0, ny=0, dx_m=0.005, dy_m=0.005, freq_hz=10e9,
            output_path="/nonexistent-root/nowhere/out.png",
        )
        assert result["status"] == "failed"
        assert "error" in result

    async def test_path_traversal_rejected(self):
        result = await pattern_plot_cuts(
            nx=4, ny=4, dx_m=0.005, dy_m=0.005, freq_hz=10e9,
            output_path="../../etc/evil.png",
        )
        assert result["status"] == "failed"
        assert "traversal" in result["error"].lower() or ".." in result["error"]


# ── schema bounds, warnings, plot axes ──────────────────────────────────────

import asyncio  # noqa: E402

from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402

from apab.mcp.server import get_mcp  # noqa: E402

_BASE = dict(nx=8, ny=8, dx_m=0.005, dy_m=0.005, freq_hz=28e9)


def _run(tool_name: str, **args):
    tool = get_mcp()._tool_manager._tools[tool_name]
    return asyncio.run(tool.run(args))


class TestPatternToolBounds:
    @pytest.mark.parametrize(
        "override",
        [
            {"freq_hz": -28e9},
            {"freq_hz": 0.0},
            {"dx_m": -0.005},
            {"dy_m": 0.0},
            {"nx": 0},
            {"ny": 1000},
            {"nx": 65},
            {"theta0": 95.0},
            {"taper": "not_a_taper"},
        ],
    )
    @pytest.mark.parametrize(
        "tool_name", ["pattern_compute", "pattern_plot_cuts", "plot_quicklook"]
    )
    def test_rejects_out_of_range(self, tool_name: str, override: dict) -> None:
        with pytest.raises(ToolError):
            _run(tool_name, **{**_BASE, **override})

    def test_multi_beam_rejects_bad_direction(self) -> None:
        result = _run("pattern_multi_beam", **_BASE, beam_directions=[[0, 0], [120, 0]])
        assert result["status"] == "failed"
        assert "theta" in result["error"]


class TestPatternWarnings:
    def test_no_warnings_for_half_wave_broadside(self) -> None:
        assert _run("pattern_compute", **_BASE)["warnings"] == []

    def test_grating_lobe_warning(self) -> None:
        # 20 mm at 28 GHz is 1.87 wavelengths: grating lobes at any steer.
        result = _run("pattern_compute", **{**_BASE, "dx_m": 0.02, "dy_m": 0.02}, theta0=45.0)
        assert any("grating lobe" in w for w in result["warnings"])

    def test_grating_lobe_from_scan_only(self) -> None:
        # 0.8 wavelengths: fine at broadside, grating lobe at 30 deg
        # (onset 1/(1+sin 30) = 0.667).
        d = 0.8 * 299_792_458.0 / 28e9
        broadside = _run("pattern_compute", **{**_BASE, "dx_m": d, "dy_m": d})
        scanned = _run("pattern_compute", **{**_BASE, "dx_m": d, "dy_m": d}, theta0=30.0)
        assert broadside["warnings"] == []
        assert any("grating lobe" in w for w in scanned["warnings"])

    def test_endfire_warning(self) -> None:
        result = _run("pattern_compute", **_BASE, theta0=80.0)
        assert any("endfire" in w for w in result["warnings"])


class TestPlotAxes:
    @pytest.mark.parametrize("tool_name", ["pattern_plot_cuts", "plot_quicklook"])
    def test_cut_angles_span_plus_minus_90(self, tool_name: str, monkeypatch) -> None:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.axes import Axes

        xs: list = []
        original = Axes.plot

        def spy(self, *args, **kwargs):
            if args:
                xs.append(list(args[0]))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Axes, "plot", spy)
        result = _run(tool_name, **_BASE)
        assert result["status"] == "saved"
        assert xs, "no line was plotted"
        assert min(xs[0]) >= -90.0
        assert max(xs[0]) <= 90.0
