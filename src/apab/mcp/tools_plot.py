"""MCP tools for quick-look plotting."""

from __future__ import annotations

import logging
from typing import Annotated, Any

from pydantic import Field

from apab.mcp.params import FreqHz, NElemX, NElemY, Phi0, SpacingX, SpacingY, Taper, Theta0
from apab.mcp.server import get_mcp

logger = logging.getLogger(__name__)
mcp = get_mcp()


@mcp.tool()
async def plot_quicklook(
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
    ] = "quicklook.png",
) -> dict[str, Any]:
    """Generate a quick-look summary plot: pattern cuts + array geometry."""
    try:
        from apab.core.workspace import resolve_output_path

        out_path = resolve_output_path(output_path)

        import numpy as np

        from apab.core.schemas import ArraySpec, ScanPoint
        from apab.pattern.wrappers_pam import PAMPatternEngine, pattern_warnings

        logger.info("Generating quicklook plot to %s", output_path)

        spec = ArraySpec(
            size=[nx, ny],
            spacing_m=[dx_m, dy_m],
            taper=taper,
            steer=ScanPoint(theta_deg=theta0, phi_deg=phi0),
        )
        engine = PAMPatternEngine()
        geom = engine.create_geometry(spec, freq_hz)
        theta_deg, e_plane_db, h_plane_db = engine.pattern_cuts(spec, freq_hz, theta0, phi0)

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Left: pattern cuts
        ax = axes[0]
        # E-plane by theta in the phi0 plane; H-plane by angle from the beam.
        ax.plot(theta_deg, e_plane_db, label=f"E-plane (theta, phi = {phi0:g} deg)")
        ax.plot(theta_deg, h_plane_db, label="H-plane (angle from beam)")
        ax.set_xlabel("Angle (deg)")
        ax.set_ylabel("Normalized pattern (dB)")
        ax.set_title("Pattern cuts")
        ax.legend()
        ax.grid(True)
        ax.set_xlim(-90, 90)
        ax.set_ylim(bottom=-40)

        # Right: element positions
        ax = axes[1]
        # Colour by taper amplitude (steering phases do not change |w|).
        ax.scatter(geom.x, geom.y, c=np.abs(engine.apply_taper(spec)), cmap="viridis", s=15)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"Array layout — {nx}×{ny}")
        ax.set_aspect("equal")
        ax.grid(True)

        title = (
            f"{nx}×{ny} array @ {freq_hz/1e9:.2f} GHz,"
            f" steer=({theta0}\u00b0,{phi0}\u00b0)"
        )
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

        return {
            "output_path": str(out_path),
            "status": "saved",
            "warnings": pattern_warnings(dx_m, dy_m, freq_hz, [(theta0, phi0)]),
        }
    except Exception as e:
        logger.exception("plot_quicklook failed")
        return {"error": str(e), "status": "failed"}
