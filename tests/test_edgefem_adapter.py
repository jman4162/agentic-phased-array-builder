"""EdgeFEMAdapter and EdgeFEM tool behaviour, with a fake edgefem module.

The fake records how the adapter drives ``UnitCellDesign`` so the tests run
without the C++ solver (and without EdgeFEM 1.0's periodic-BC failure).
"""

from __future__ import annotations

import asyncio
import sys
import types
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from apab.core.schemas import (
    FreqRange,
    GeometryKind,
    GeometrySpec,
    LatticeSpec,
    ScanSpec,
    SweepSpec,
    UnitCellSpec,
)
from apab.coupling.sparams import EdgeFEMAdapter
from apab.emtool.importers import import_touchstone, write_touchstone


class _FakeDesign:
    calls: list[dict[str, Any]] = []
    error: Exception | None = None

    def __init__(self, **kwargs: Any) -> None:
        _FakeDesign.calls.append({"init": kwargs})

    def add_patch(self, **kwargs: Any) -> None:
        _FakeDesign.calls.append({"add_patch": kwargs})

    def generate_mesh(self, **kwargs: Any) -> None:
        _FakeDesign.calls.append({"generate_mesh": kwargs})

    def frequency_sweep_reflection(self, f_start, f_stop, n_points=51, **kw):  # noqa: ANN001
        _FakeDesign.calls.append({"sweep": kw})
        if _FakeDesign.error is not None:
            raise _FakeDesign.error
        f = np.linspace(f_start, f_stop, n_points)
        r = 0.9 * np.exp(1j * np.linspace(0, np.pi, n_points))
        return f, r, np.zeros(n_points, complex)

    def reflection_transmission(self, freq, **kw):  # noqa: ANN001
        _FakeDesign.calls.append({"point": kw})
        return 0.5 + 0.5j, 0.0j

    def surface_impedance(self, freq, **kw):  # noqa: ANN001
        _FakeDesign.calls.append({"zs": kw})
        return 10.0 + 200.0j


@pytest.fixture
def fake_edgefem(monkeypatch: pytest.MonkeyPatch) -> type[_FakeDesign]:
    _FakeDesign.calls = []
    _FakeDesign.error = None
    designs = types.ModuleType("edgefem.designs")
    designs.UnitCellDesign = _FakeDesign  # type: ignore[attr-defined]
    pkg = types.ModuleType("edgefem")
    pkg.designs = designs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "edgefem", pkg)
    monkeypatch.setitem(sys.modules, "edgefem.designs", designs)
    return _FakeDesign


def _cell(**params: Any) -> UnitCellSpec:
    return UnitCellSpec(
        lattice=LatticeSpec(dx_m=0.005, dy_m=0.005),
        geometry=GeometrySpec(kind=GeometryKind("patch"), params=params),
    )


def _sweep(f0: float, f1: float, n: int = 5) -> SweepSpec:
    return SweepSpec(
        freq_hz=FreqRange(start=f0, stop=f1, n=n),
        scan=ScanSpec(theta_deg=[0.0], phi_deg=[0.0], n_theta=1, n_phi=1),
        polarization=["H"],
    )


def _calls(fake: type[_FakeDesign], key: str) -> list[dict[str, Any]]:
    return [c[key] for c in fake.calls if key in c]


class TestAdapter:
    def test_mesh_sized_for_sweep_center(self, fake_edgefem: type[_FakeDesign]) -> None:
        EdgeFEMAdapter().run_frequency_sweep(_cell(), _sweep(27e9, 29e9))
        assert _calls(fake_edgefem, "generate_mesh")[0]["design_freq"] == pytest.approx(28e9)

    def test_mesh_sized_for_single_point(self, fake_edgefem: type[_FakeDesign]) -> None:
        EdgeFEMAdapter().surface_impedance(_cell(), 28e9)
        assert _calls(fake_edgefem, "generate_mesh")[0]["design_freq"] == pytest.approx(28e9)

    @pytest.mark.parametrize(("label", "expected"), [("H", "TE"), ("V", "TM"), ("TE", "TE")])
    def test_polarization_mapped_in_every_path(
        self, fake_edgefem: type[_FakeDesign], label: str, expected: str
    ) -> None:
        adapter = EdgeFEMAdapter()
        adapter.run_frequency_sweep(_cell(), _sweep(9e9, 11e9), pol=label)
        adapter.run_single_point(_cell(), 10e9, pol=label)
        adapter.surface_impedance(_cell(), 10e9, pol=label)
        assert _calls(fake_edgefem, "sweep")[0]["pol"] == expected
        assert _calls(fake_edgefem, "point")[0]["pol"] == expected
        assert _calls(fake_edgefem, "zs")[0]["pol"] == expected

    def test_unknown_polarization_rejected(self, fake_edgefem: type[_FakeDesign]) -> None:
        with pytest.raises(ValueError, match="polarization"):
            EdgeFEMAdapter().run_frequency_sweep(_cell(), _sweep(9e9, 11e9), pol="X")

    def test_export_touchstone_writes_one_port(self, tmp_path) -> None:  # noqa: ANN001
        freqs = [27e9, 28e9, 29e9]
        r = [0.9 + 0.1j, 0.5 - 0.5j, -0.8 + 0.2j]
        written = EdgeFEMAdapter().export_touchstone(str(tmp_path / "cell.s1p"), freqs, r)
        data = import_touchstone(written)
        assert written.endswith("cell.s1p")
        assert data["n_ports"] == 1
        np.testing.assert_allclose([s[0, 0] for s in data["s_params"]], r, atol=1e-9)
        np.testing.assert_allclose(data["freqs"], freqs)


class TestWriteTouchstone:
    def test_two_port_round_trip_keeps_s21_s12(self, tmp_path) -> None:  # noqa: ANN001
        s = np.array([[0.1, 0.01], [10.0, 0.2]], dtype=complex)  # S21 = 10, S12 = 0.01
        path = write_touchstone(tmp_path / "amp.s2p", [1e9], [s])
        back = import_touchstone(path)["s_params"][0]
        np.testing.assert_allclose(back, s, atol=1e-9)

    def test_extension_follows_port_count(self, tmp_path) -> None:  # noqa: ANN001
        path = write_touchstone(tmp_path / "cell.txt", [1e9], [np.array([[0.5]])])
        assert path.endswith("cell.s1p")


def _tool(name: str, **args: Any) -> dict[str, Any]:
    from apab.mcp.server import get_mcp

    return asyncio.run(get_mcp()._tool_manager._tools[name].run(args))


_CELL_ARGS = dict(period_x=0.005, period_y=0.005, substrate_height=0.000254, substrate_eps_r=2.2)


class TestTools:
    def test_run_unit_cell_returns_reflection(self, fake_edgefem: type[_FakeDesign]) -> None:
        result = _tool(
            "edgefem_run_unit_cell", **_CELL_ARGS, freq_start=27e9, freq_stop=29e9, n_freq=5,
        )
        assert result["status"] == "completed"
        assert len(result["r_mag"]) == len(result["r_phase_deg"]) == len(result["freq_hz"]) == 5
        assert result["r_mag"][0] == pytest.approx(0.9)
        assert result["r_phase_deg"][-1] == pytest.approx(180.0)

    def test_known_periodic_bc_failure_explained(self, fake_edgefem: type[_FakeDesign]) -> None:
        fake_edgefem.error = RuntimeError("Could not find matching slave edge for master edge 7")
        result = _tool(
            "edgefem_run_unit_cell", **_CELL_ARGS, freq_start=27e9, freq_stop=29e9, n_freq=3,
        )
        assert result["status"] == "failed"
        assert "EdgeFEM 1.0" in result["error"]

    def test_surface_impedance_uses_patch_dims(self, fake_edgefem: type[_FakeDesign]) -> None:
        _tool(
            "edgefem_surface_impedance", **_CELL_ARGS, freq_hz=28e9,
            patch_w_m=0.0038, patch_l_m=0.003, substrate_tan_d=0.0009,
        )
        assert _calls(fake_edgefem, "add_patch")[0] == {"width": 0.0038, "length": 0.003}
        assert _calls(fake_edgefem, "init")[0]["substrate_tan_d"] == pytest.approx(0.0009)

    def test_export_tool_writes_file(self, fake_edgefem: type[_FakeDesign], tmp_path) -> None:  # noqa: ANN001
        result = _tool(
            "edgefem_export_touchstone", **_CELL_ARGS, freq_start=27e9, freq_stop=29e9,
            n_freq=3, filepath="cell.s1p",
        )
        assert result["status"] == "exported"
        assert import_touchstone(result["filepath"])["n_ports"] == 1

    @pytest.mark.parametrize(
        "override",
        [{"period_x": 0.0}, {"substrate_eps_r": 0.5}, {"n_freq": 0}, {"polarization": "X"}],
    )
    def test_bounds(self, fake_edgefem: type[_FakeDesign], override: dict[str, Any]) -> None:
        from mcp.server.fastmcp.exceptions import ToolError

        args = {**_CELL_ARGS, "freq_start": 27e9, "freq_stop": 29e9, "n_freq": 3, **override}
        with pytest.raises(ToolError):
            _tool("edgefem_run_unit_cell", **args)

    def test_descriptions_say_experimental(self) -> None:
        from apab.mcp.server import get_mcp

        tools = get_mcp()._tool_manager._tools
        for name in ("edgefem_run_unit_cell", "edgefem_surface_impedance",
                     "edgefem_export_touchstone"):
            assert "experimental" in (tools[name].description or "").lower()


def test_patch_target_still_importable() -> None:
    # The tool tests in test_mcp_tools_edgefem.py patch this name.
    with patch("apab.coupling.sparams.EdgeFEMAdapter"):
        pass
