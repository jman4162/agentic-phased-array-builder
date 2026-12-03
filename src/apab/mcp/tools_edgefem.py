"""MCP tools for EdgeFEM unit-cell simulation (experimental).

EdgeFEM's unit-cell solver is experimental upstream: its reflection results
are not yet validated against a reference, and edgefem 1.0.0 fails to mesh
periodic boundaries for every cell tried so far. The tool descriptions say
so, and the known failure comes back as a readable error.
"""

from __future__ import annotations

import cmath
import logging
import math
from typing import Annotated, Any, Literal

from pydantic import Field

from apab.mcp.server import get_mcp

logger = logging.getLogger(__name__)
mcp = get_mcp()

_EXPERIMENTAL = (
    " Experimental: EdgeFEM's unit-cell solver is not yet validated, and "
    "edgefem 1.0.0 fails to mesh periodic boundaries."
)

PeriodX = Annotated[float, Field(gt=0, description="Unit-cell period in x (metres)")]
PeriodY = Annotated[float, Field(gt=0, description="Unit-cell period in y (metres)")]
SubstrateH = Annotated[float, Field(gt=0, description="Substrate height (metres)")]
EpsR = Annotated[float, Field(ge=1, description="Substrate relative permittivity")]
TanD = Annotated[float, Field(ge=0, lt=1, description="Substrate loss tangent")]
FreqHz = Annotated[float, Field(gt=0, description="Frequency (Hz)")]
NFreq = Annotated[int, Field(ge=1, le=201, description="Number of frequency points")]
ThetaDeg = Annotated[float, Field(ge=0, lt=90, description="Scan angle theta (degrees)")]
PhiDeg = Annotated[float, Field(ge=-360, le=360, description="Scan angle phi (degrees)")]
Pol = Annotated[
    Literal["H", "V", "TE", "TM"],
    Field(description="Polarization: H (TE Floquet mode) or V (TM)"),
]
PatchDim = Annotated[
    float | None, Field(gt=0, description="Patch dimension (metres); default 0.6 x period")
]


def _unit_cell(
    period_x: float,
    period_y: float,
    substrate_height: float,
    substrate_eps_r: float,
    substrate_tan_d: float,
    patch_w_m: float | None,
    patch_l_m: float | None,
) -> Any:
    from apab.core.schemas import GeometryKind, GeometrySpec, LatticeSpec, UnitCellSpec

    params: dict[str, Any] = {
        "substrate_h_m": substrate_height,
        "er": substrate_eps_r,
        "tan_d": substrate_tan_d,
    }
    if patch_w_m is not None:
        params["patch_w_m"] = patch_w_m
    if patch_l_m is not None:
        params["patch_l_m"] = patch_l_m
    return UnitCellSpec(
        lattice=LatticeSpec(dx_m=period_x, dy_m=period_y),
        geometry=GeometrySpec(kind=GeometryKind("patch"), params=params),
    )


def _sweep(freq_start: float, freq_stop: float, n_freq: int, theta: float, phi: float,
           pol: str) -> Any:
    from apab.core.schemas import FreqRange, ScanSpec, SweepSpec

    if freq_stop < freq_start:
        raise ValueError(f"freq_stop ({freq_stop:g}) must be >= freq_start ({freq_start:g})")
    return SweepSpec(
        freq_hz=FreqRange(start=freq_start, stop=freq_stop, n=n_freq),
        scan=ScanSpec(theta_deg=[theta], phi_deg=[phi], n_theta=1, n_phi=1),
        polarization=[pol],
    )


def _failure(tool: str, exc: Exception) -> dict[str, Any]:
    from apab.coupling.sparams import PERIODIC_BC_ERROR

    if PERIODIC_BC_ERROR in str(exc):
        logger.warning("%s: EdgeFEM periodic-boundary meshing failed: %s", tool, exc)
        return {
            "error": (
                f"EdgeFEM 1.0 could not mesh the unit cell's periodic boundaries ({exc}). "
                "This is a known EdgeFEM fault, not a problem with the inputs; full-wave "
                "unit-cell results are unavailable until EdgeFEM fixes it."
            ),
            "status": "failed",
        }
    logger.exception("%s failed", tool)
    return {"error": str(exc), "status": "failed"}


@mcp.tool(
    description=(
        "Run an EdgeFEM Floquet unit-cell frequency sweep at one scan angle and "
        "polarization; returns reflection magnitude and phase (and |T|) per frequency."
        + _EXPERIMENTAL
    )
)
async def edgefem_run_unit_cell(
    period_x: PeriodX,
    period_y: PeriodY,
    substrate_height: SubstrateH,
    substrate_eps_r: EpsR,
    freq_start: FreqHz,
    freq_stop: FreqHz,
    n_freq: NFreq,
    theta_deg: ThetaDeg = 0.0,
    phi_deg: PhiDeg = 0.0,
    polarization: Pol = "H",
    patch_w_m: PatchDim = None,
    patch_l_m: PatchDim = None,
    substrate_tan_d: TanD = 0.0,
) -> dict[str, Any]:
    try:
        from apab.coupling.sparams import EdgeFEMAdapter

        logger.info(
            "Running unit-cell sweep: freq=%.2e–%.2e Hz, n=%d, theta=%.1f, phi=%.1f",
            freq_start, freq_stop, n_freq, theta_deg, phi_deg,
        )
        cell = _unit_cell(period_x, period_y, substrate_height, substrate_eps_r,
                          substrate_tan_d, patch_w_m, patch_l_m)
        sweep = _sweep(freq_start, freq_stop, n_freq, theta_deg, phi_deg, polarization)

        adapter = EdgeFEMAdapter()
        freqs, r_array, t_array = adapter.run_frequency_sweep(
            cell, sweep, theta=theta_deg, phi=phi_deg, pol=polarization,
        )
        r = [complex(v) for v in r_array]
        t = [complex(v) for v in t_array] if t_array is not None else []

        logger.info("Unit-cell sweep completed: %d freq points", len(freqs))
        return {
            "freq_hz": [float(f) for f in freqs],
            "r_mag": [abs(v) for v in r],
            "r_phase_deg": [math.degrees(cmath.phase(v)) for v in r],
            "t_mag": [abs(v) for v in t],
            "scan_deg": {"theta": theta_deg, "phi": phi_deg},
            "polarization": polarization,
            "status": "completed",
        }
    except Exception as e:
        return _failure("edgefem_run_unit_cell", e)


@mcp.tool(
    description="Compute the surface impedance of a unit cell at one frequency." + _EXPERIMENTAL
)
async def edgefem_surface_impedance(
    period_x: PeriodX,
    period_y: PeriodY,
    substrate_height: SubstrateH,
    substrate_eps_r: EpsR,
    freq_hz: FreqHz,
    theta_deg: ThetaDeg = 0.0,
    phi_deg: PhiDeg = 0.0,
    polarization: Pol = "H",
    patch_w_m: PatchDim = None,
    patch_l_m: PatchDim = None,
    substrate_tan_d: TanD = 0.0,
) -> dict[str, Any]:
    try:
        from apab.coupling.sparams import EdgeFEMAdapter

        logger.info("Computing surface impedance at %.2e Hz", freq_hz)
        cell = _unit_cell(period_x, period_y, substrate_height, substrate_eps_r,
                          substrate_tan_d, patch_w_m, patch_l_m)
        adapter = EdgeFEMAdapter()
        z = adapter.surface_impedance(cell, freq_hz, theta_deg, phi_deg, polarization)

        return {
            "impedance_real": float(z.real),
            "impedance_imag": float(z.imag),
            "impedance_mag": float(abs(z)),
            "freq_hz": freq_hz,
            "status": "completed",
        }
    except Exception as e:
        return _failure("edgefem_surface_impedance", e)


@mcp.tool(
    description=(
        "Run a unit-cell frequency sweep and write the reflection data as a 1-port "
        "Touchstone (.s1p) file." + _EXPERIMENTAL
    )
)
async def edgefem_export_touchstone(
    period_x: PeriodX,
    period_y: PeriodY,
    substrate_height: SubstrateH,
    substrate_eps_r: EpsR,
    freq_start: FreqHz,
    freq_stop: FreqHz,
    n_freq: NFreq,
    filepath: Annotated[
        str, Field(description="Output Touchstone path; relative paths go to the run artifacts dir")
    ],
    theta_deg: ThetaDeg = 0.0,
    phi_deg: PhiDeg = 0.0,
    polarization: Pol = "H",
    patch_w_m: PatchDim = None,
    patch_l_m: PatchDim = None,
    substrate_tan_d: TanD = 0.0,
) -> dict[str, str]:
    try:
        from apab.core.workspace import resolve_output_path

        out_path = resolve_output_path(filepath)

        from apab.coupling.sparams import EdgeFEMAdapter

        logger.info("Exporting Touchstone to %s", filepath)
        cell = _unit_cell(period_x, period_y, substrate_height, substrate_eps_r,
                          substrate_tan_d, patch_w_m, patch_l_m)
        sweep = _sweep(freq_start, freq_stop, n_freq, theta_deg, phi_deg, polarization)

        adapter = EdgeFEMAdapter()
        freqs, r_array, _t_array = adapter.run_frequency_sweep(
            cell, sweep, theta=theta_deg, phi=phi_deg, pol=polarization,
        )
        # Grounded cell: reflection only (1-port).
        written = adapter.export_touchstone(str(out_path), freqs, r_array)

        return {"filepath": str(written), "status": "exported"}
    except Exception as e:
        return _failure("edgefem_export_touchstone", e)
