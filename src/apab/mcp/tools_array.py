"""MCP tools for array-pattern computation (phased-array-modeling).

Conventions: element spacing in metres, isotropic elements, directivity
integrated over the upper hemisphere (no radiation behind the array), the
same convention as ``system_evaluate``. Every tool returns a ``warnings``
list (grating lobes, endfire steering) that the caller should report.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any

from pydantic import Field

from apab.core.schemas import ArraySpec, ScanPoint
from apab.mcp.params import FreqHz, NElemX, NElemY, Phi0, SpacingX, SpacingY, Taper, Theta0
from apab.mcp.server import get_mcp

logger = logging.getLogger(__name__)
mcp = get_mcp()

def _build_array_spec(
    nx: int,
    ny: int,
    dx_m: float,
    dy_m: float,
    taper: str,
    theta0: float,
    phi0: float,
) -> ArraySpec:
    """Build an ArraySpec from individual parameters."""

    return ArraySpec(
        size=[nx, ny],
        spacing_m=[dx_m, dy_m],
        taper=taper,
        steer=ScanPoint(theta_deg=theta0, phi_deg=phi0),
    )


def _directions(pairs: list[list[float]], what: str) -> list[tuple[float, float]]:
    """Validate [theta, phi] pairs in degrees (theta in [0, 90))."""
    out: list[tuple[float, float]] = []
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError(f"each {what} must be [theta, phi] in degrees; got {pair}")
        theta, phi = float(pair[0]), float(pair[1])
        if not 0.0 <= theta < 90.0:
            raise ValueError(f"{what} theta must be in [0, 90) degrees; got {theta}")
        out.append((theta, phi))
    return out


@mcp.tool()
async def pattern_compute(
    nx: NElemX,
    ny: NElemY,
    dx_m: SpacingX,
    dy_m: SpacingY,
    freq_hz: FreqHz,
    theta0: Theta0 = 0.0,
    phi0: Phi0 = 0.0,
    taper: Taper = "uniform",
) -> dict[str, Any]:
    """Compute a full 2-D array radiation pattern.

    Returns peak directivity (dBi, hemisphere convention), peak sidelobe
    level (dB, highest sidelobe in visible space), E- and H-plane
    beamwidths through the beam, and ``warnings``.
    """
    try:
        from apab.pattern.wrappers_pam import PAMPatternEngine, pattern_warnings

        logger.info(
            "Computing pattern: %dx%d array @ %.2e Hz, taper=%s", nx, ny, freq_hz, taper,
        )

        spec = _build_array_spec(nx, ny, dx_m, dy_m, taper, theta0, phi0)
        engine = PAMPatternEngine()
        result = engine.full_pattern(spec, freq_hz, theta0, phi0)

        logger.info("Pattern computed: directivity=%.2f dBi", result.directivity_dbi)
        return {
            "directivity_dbi": result.directivity_dbi,
            "sidelobe_level_db": result.sidelobe_level_db,
            "metadata": result.metadata,
            "theta_deg_len": len(result.theta_deg),
            "phi_deg_len": len(result.phi_deg),
            "warnings": pattern_warnings(dx_m, dy_m, freq_hz, [(theta0, phi0)]),
        }
    except Exception as e:
        logger.exception("pattern_compute failed")
        return {"error": str(e), "status": "failed"}


@mcp.tool()
async def pattern_plot_cuts(
    nx: NElemX,
    ny: NElemY,
    dx_m: SpacingX,
    dy_m: SpacingY,
    freq_hz: FreqHz,
    theta0: Theta0 = 0.0,
    phi0: Phi0 = 0.0,
    taper: Taper = "uniform",
    output_path: Annotated[
        str, Field(description="Output PNG path; relative paths go to the run artifacts dir")
    ] = "pattern_cuts.png",
) -> dict[str, Any]:
    """Compute and plot E-plane / H-plane pattern cuts."""
    try:
        from apab.core.workspace import resolve_output_path

        out_path = resolve_output_path(output_path)

        from apab.pattern.wrappers_pam import PAMPatternEngine, pattern_warnings

        logger.info("Plotting pattern cuts to %s", output_path)

        spec = _build_array_spec(nx, ny, dx_m, dy_m, taper, theta0, phi0)
        theta_deg, e_plane_db, h_plane_db = PAMPatternEngine().pattern_cuts(
            spec, freq_hz, theta0, phi0,
        )

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 5))
        # E-plane by theta in the phi0 plane; H-plane by angle from the beam.
        ax.plot(theta_deg, e_plane_db, label=f"E-plane (theta, phi = {phi0:g} deg)")
        ax.plot(theta_deg, h_plane_db, label="H-plane (angle from beam)")
        ax.set_xlabel("Angle (deg)")
        ax.set_ylabel("Normalized pattern (dB)")
        ax.set_title(f"Pattern cuts — {nx}×{ny} array @ {freq_hz/1e9:.2f} GHz")
        ax.legend()
        ax.grid(True)
        ax.set_xlim(-90, 90)
        ax.set_ylim(bottom=-40)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

        return {
            "output_path": str(out_path),
            "status": "saved",
            "warnings": pattern_warnings(dx_m, dy_m, freq_hz, [(theta0, phi0)]),
        }
    except Exception as e:
        logger.exception("pattern_plot_cuts failed")
        return {"error": str(e), "status": "failed"}


@mcp.tool()
async def pattern_plot_3d(
    nx: NElemX,
    ny: NElemY,
    dx_m: SpacingX,
    dy_m: SpacingY,
    freq_hz: FreqHz,
    theta0: Theta0 = 0.0,
    phi0: Phi0 = 0.0,
    taper: Taper = "uniform",
    output_path: Annotated[
        str, Field(description="Output PNG path; relative paths go to the run artifacts dir")
    ] = "pattern_3d.png",
) -> dict[str, Any]:
    """Compute and plot the full pattern as a theta-phi map."""
    try:
        from apab.core.workspace import resolve_output_path

        out_path = resolve_output_path(output_path)

        import numpy as np

        from apab.pattern.wrappers_pam import PAMPatternEngine, pattern_warnings

        logger.info("Plotting 3D pattern to %s", output_path)

        spec = _build_array_spec(nx, ny, dx_m, dy_m, taper, theta0, phi0)
        engine = PAMPatternEngine()
        result = engine.full_pattern(spec, freq_hz, theta0, phi0)

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        theta = np.array(result.theta_deg)
        phi = np.array(result.phi_deg)
        pattern_db = np.array(result.pattern_db)

        fig, ax = plt.subplots(figsize=(8, 6))
        c = ax.pcolormesh(phi, theta, pattern_db, shading="auto", cmap="jet")
        fig.colorbar(c, ax=ax, label="dB")
        ax.set_xlabel("Phi (deg)")
        ax.set_ylabel("Theta (deg)")
        ax.set_title(f"Full pattern — {nx}×{ny} array @ {freq_hz/1e9:.2f} GHz")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

        return {
            "output_path": str(out_path),
            "directivity_dbi": result.directivity_dbi,
            "status": "saved",
            "warnings": pattern_warnings(dx_m, dy_m, freq_hz, [(theta0, phi0)]),
        }
    except Exception as e:
        logger.exception("pattern_plot_3d failed")
        return {"error": str(e), "status": "failed"}


@mcp.tool()
async def pattern_multi_beam(
    nx: NElemX,
    ny: NElemY,
    dx_m: SpacingX,
    dy_m: SpacingY,
    freq_hz: FreqHz,
    beam_directions: Annotated[
        list[list[float]],
        Field(min_length=1, description="List of [theta, phi] pairs in degrees, theta in [0, 90)"),
    ],
    taper: Taper = "uniform",
) -> dict[str, Any]:
    """Compute a multi-beam pattern by superposing tapered steering vectors."""
    try:
        from apab.pattern.wrappers_pam import PAMPatternEngine, pattern_warnings

        logger.info("Computing multi-beam pattern: %d beams", len(beam_directions))

        dirs = _directions(beam_directions, "beam direction")
        spec = ArraySpec(
            size=[nx, ny],
            spacing_m=[dx_m, dy_m],
            taper=taper,
            steer=ScanPoint(theta_deg=0, phi_deg=0),
        )
        engine = PAMPatternEngine()
        result = engine.multi_beam(spec, freq_hz, dirs)

        return {
            "directivity_dbi": result.directivity_dbi,
            "n_beams": len(beam_directions),
            "metadata": result.metadata,
            "warnings": pattern_warnings(dx_m, dy_m, freq_hz, dirs),
        }
    except Exception as e:
        logger.exception("pattern_multi_beam failed")
        return {"error": str(e), "status": "failed"}


@mcp.tool()
async def pattern_null_steer(
    nx: NElemX,
    ny: NElemY,
    dx_m: SpacingX,
    dy_m: SpacingY,
    freq_hz: FreqHz,
    theta0: Theta0,
    phi0: Phi0,
    null_directions: Annotated[
        list[list[float]],
        Field(description="List of [theta, phi] null directions in degrees, theta in [0, 90)"),
    ],
    taper: Taper = "uniform",
) -> dict[str, Any]:
    """Compute a pattern with nulls projected out of the tapered steering weights."""
    try:
        from apab.pattern.wrappers_pam import PAMPatternEngine, pattern_warnings

        logger.info("Computing null-steered pattern: %d nulls", len(null_directions))

        null_dirs = _directions(null_directions, "null direction")
        spec = ArraySpec(
            size=[nx, ny],
            spacing_m=[dx_m, dy_m],
            taper=taper,
            steer=ScanPoint(theta_deg=theta0, phi_deg=phi0),
        )
        engine = PAMPatternEngine()
        result = engine.null_steering(spec, freq_hz, theta0, phi0, null_dirs)

        return {
            "directivity_dbi": result.directivity_dbi,
            "n_nulls": len(null_directions),
            "metadata": result.metadata,
            "warnings": pattern_warnings(dx_m, dy_m, freq_hz, [(theta0, phi0)]),
        }
    except Exception as e:
        logger.exception("pattern_null_steer failed")
        return {"error": str(e), "status": "failed"}
