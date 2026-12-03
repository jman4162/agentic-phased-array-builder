"""Wrapper around the phased-array-modeling (PAM) library for APAB pattern computations."""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import phased_array as pa

from apab.core.schemas import ArraySpec, PatternResult

logger = logging.getLogger(__name__)

_C = 299_792_458.0  # speed of light (m/s)

# Polyfill: phased-array-modeling's compute_directivity uses np.trapz which was
# removed in NumPy 2.0.  Provide a local implementation that works with both.
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid  # type: ignore[attr-defined]


def wavenumber(freq_hz: float) -> float:
    """Free-space wavenumber 2*pi*f/c (rad/m), with the exact speed of light.

    ``pa.frequency_to_k`` defaults to c = 3e8; geometry here uses the exact
    value, so the two must agree.
    """
    return float(pa.frequency_to_k(freq_hz, c=_C))


def _directivity_dbi(theta_1d: np.ndarray, phi_1d: np.ndarray, pattern_db: np.ndarray) -> float:
    """Peak directivity (dBi) of a pattern sampled in dB on a (theta, phi) grid.

    ``pa.compute_directivity`` squares its input, so it takes field
    amplitude; the dB pattern is converted first. ``compute_full_pattern``
    samples the upper hemisphere only, so the result assumes no radiation
    behind the array plane: a ground-plane-backed array, the same convention
    as the 4*pi*A/lambda^2 directivity in phased-array-systems.
    """
    theta_grid, phi_grid = np.meshgrid(theta_1d, phi_1d, indexing="ij")
    amplitude = 10.0 ** (np.asarray(pattern_db) / 20.0)
    directivity_linear = pa.compute_directivity(theta_grid, phi_grid, amplitude)
    return 10.0 * math.log10(max(directivity_linear, 1e-30))


# Largest (directions x elements) block evaluated at once: 2**20 entries,
# about 16 MB per complex temporary, whatever the array size.
_AF_BLOCK = 1 << 20

# Grid of compute_full_pattern: upper hemisphere, 0.5 deg in theta, 1 deg in phi.
_N_THETA = 181
_N_PHI = 361


def _array_factor(
    x: np.ndarray, y: np.ndarray, weights: np.ndarray, k: float, u: Any, v: Any
) -> np.ndarray:
    """AF(u, v) = sum_n w_n exp(jk(x_n u + y_n v)) at direction cosines u, v.

    Same convention as ``pa.array_factor_vectorized`` and
    ``pa.steering_vector`` (planar arrays), evaluated in blocks so memory
    does not grow with directions x elements.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    w = np.asarray(weights).ravel()
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.broadcast_to(np.asarray(v, dtype=float), u_arr.shape)
    u_flat, v_flat = u_arr.ravel(), v_arr.ravel()
    out = np.empty(u_flat.size, dtype=complex)
    step = max(1, _AF_BLOCK // max(1, x.size))
    for i in range(0, u_flat.size, step):
        phase = np.outer(u_flat[i : i + step], x)
        phase += np.outer(v_flat[i : i + step], y)
        phase *= k
        out[i : i + step] = np.exp(1j * phase) @ w
    return out.reshape(u_arr.shape)


def _direction_cosines(theta_deg: float, phi_deg: float) -> tuple[float, float]:
    t, p = math.radians(theta_deg), math.radians(phi_deg)
    return math.sin(t) * math.cos(p), math.sin(t) * math.sin(p)


def _hemisphere_pattern(
    geom: Any, weights: np.ndarray, k: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Pattern on the ``compute_full_pattern`` grid, evaluated in blocks.

    Returns ``(theta_rad, phi_rad, pattern_db, peak_amplitude)``:
    ``pattern_db`` is |AF|^2 in dB normalised to its largest sample, whose
    |AF| is ``peak_amplitude``.
    """
    theta_1d = np.linspace(0.0, np.pi / 2, _N_THETA)
    phi_1d = np.linspace(0.0, 2 * np.pi, _N_PHI)
    theta_grid, phi_grid = np.meshgrid(theta_1d, phi_1d, indexing="ij")
    sin_t = np.sin(theta_grid)
    u, v = sin_t * np.cos(phi_grid), sin_t * np.sin(phi_grid)
    af = np.abs(_array_factor(geom.x, geom.y, weights, k, u, v))
    peak = float(af.max())
    pattern_db = (
        np.asarray(pa.linear_to_db((af / peak) ** 2), dtype=float)
        if peak > 0
        else np.zeros_like(af)
    )
    return theta_1d, phi_1d, pattern_db, peak


class PAMPatternEngine:
    """High-level pattern engine backed by *phased-array-modeling*."""

    def __init__(self) -> None:
        pass

    # ── geometry ────────────────────────────────────────────────────────

    def create_geometry(self, spec: ArraySpec, freq_hz: float) -> Any:
        """Build a rectangular ``ArrayGeometry`` from an :class:`ArraySpec`.

        Parameters
        ----------
        spec:
            Array specification (size, spacing, etc.).
        freq_hz:
            Operating frequency in Hz.  Used to convert physical spacing to
            wavelengths for the PAM API.

        Returns
        -------
        ArrayGeometry
            The PAM geometry dataclass.
        """
        wavelength = _C / freq_hz
        dx_wavelengths = spec.spacing_m[0] / wavelength
        dy_wavelengths = spec.spacing_m[1] / wavelength
        return pa.create_rectangular_array(
            spec.size[0],
            spec.size[1],
            dx_wavelengths,
            dy_wavelengths,
            wavelength=wavelength,
        )

    # ── weights / tapers ───────────────────────────────────────────────

    def compute_steering_weights(
        self,
        geom: Any,
        freq_hz: float,
        theta0: float,
        phi0: float,
    ) -> np.ndarray:
        """Return complex steering weights for the given scan angle.

        Parameters
        ----------
        geom:
            PAM ``ArrayGeometry`` object.
        freq_hz:
            Operating frequency in Hz.
        theta0, phi0:
            Steering direction in degrees.
        """
        k = wavenumber(freq_hz)
        return np.asarray(pa.steering_vector(k, geom.x, geom.y, theta0, phi0, z=geom.z))

    def apply_taper(self, spec: ArraySpec) -> np.ndarray:
        """Return a real-valued amplitude taper for the given :class:`ArraySpec`.

        Supported taper names: ``uniform``, ``taylor``, ``chebyshev``,
        ``hamming``, ``hanning``, ``cosine``, ``gaussian``.
        """
        nx, ny = spec.size[0], spec.size[1]
        taper_name = spec.taper.lower()

        taper_map: dict[str, Any] = {
            "taylor": pa.taylor_taper_2d,
            "chebyshev": pa.chebyshev_taper_2d,
            "hamming": pa.hamming_taper_2d,
            "hanning": pa.hanning_taper_2d,
            "cosine": pa.cosine_taper_2d,
            "gaussian": pa.gaussian_taper_2d,
        }

        if taper_name == "uniform":
            return np.ones(nx * ny)

        func = taper_map.get(taper_name)
        if func is None:
            raise ValueError(
                f"Unknown taper '{spec.taper}'. "
                f"Choose from: uniform, {', '.join(sorted(taper_map))}."
            )
        return func(nx, ny)  # type: ignore[no-any-return]

    # ── full pattern ───────────────────────────────────────────────────

    def pattern_cuts(
        self,
        spec: ArraySpec,
        freq_hz: float,
        theta0: float | None = None,
        phi0: float | None = None,
    ) -> tuple[Any, Any, Any]:
        """E- and H-plane cuts ``(theta_deg, e_db, h_db)`` over -90..90 deg.

        Weights are the steering weights times the taper; ``theta0``/``phi0``
        default to ``spec.steer``. The sample spacing follows the beamwidth
        (see :func:`_cut_points`), so large arrays' sidelobes are resolved.
        """
        theta0 = spec.steer.theta_deg if theta0 is None else theta0
        phi0 = spec.steer.phi_deg if phi0 is None else phi0
        geom = self.create_geometry(spec, freq_hz)
        steering = self.compute_steering_weights(geom, freq_hz, theta0, phi0)
        weights = steering * self.apply_taper(spec)
        return self._cuts(spec, freq_hz, geom, weights, theta0, phi0)

    def _cuts(
        self, spec: ArraySpec, freq_hz: float, geom: Any, weights: Any, theta0: float, phi0: float
    ) -> tuple[Any, Any, Any]:
        """E-plane: theta from -90 to 90 deg in the phi0 plane (negative theta
        lies at phi0 + 180), so the beam is at theta0. H-plane: the great
        circle through the beam orthogonal to the E-plane, by angle from the
        beam (beam at 0). Both in dB relative to the beam peak."""
        angles = np.linspace(-90.0, 90.0, _cut_points(spec, freq_hz))
        a = np.radians(angles)
        t0, p0 = math.radians(theta0), math.radians(phi0)
        k = wavenumber(freq_hz)
        e_af = np.abs(_array_factor(
            geom.x, geom.y, weights, k, np.sin(a) * math.cos(p0), np.sin(a) * math.sin(p0),
        ))
        radial = np.cos(a) * math.sin(t0)
        h_af = np.abs(_array_factor(
            geom.x, geom.y, weights, k,
            radial * math.cos(p0) - np.sin(a) * math.sin(p0),
            radial * math.sin(p0) + np.sin(a) * math.cos(p0),
        ))
        u0, v0 = _direction_cosines(theta0, phi0)
        beam = abs(complex(_array_factor(geom.x, geom.y, weights, k, u0, v0)))
        ref = max(beam, float(e_af.max()), float(h_af.max()), 1e-300)
        return angles, pa.linear_to_db((e_af / ref) ** 2), pa.linear_to_db((h_af / ref) ** 2)

    def _peak_sidelobe_db(
        self, spec: ArraySpec, freq_hz: float, geom: Any, weights: Any, theta0: float, phi0: float
    ) -> float | None:
        """Peak sidelobe level (dB) from two cuts through the beam along the
        array axes in direction-cosine space: u varying at v = v0, and v
        varying at u = u0, over visible space. The tapers here are separable
        (x times y), so these two cuts hold the pattern's highest sidelobe
        wherever the beam points; E/H cuts do not when phi0 is off-axis."""
        wavelength = _C / freq_hz
        u0, v0 = _direction_cosines(theta0, phi0)
        k = wavenumber(freq_hz)
        levels = []
        for axis, n, d, beam, other in (
            (0, spec.size[0], spec.spacing_m[0], u0, v0),
            (1, spec.size[1], spec.spacing_m[1], v0, u0),
        ):
            half = math.sqrt(max(0.0, 1.0 - other * other))
            step = min(math.sin(math.radians(0.5)), wavelength / (n * d) / 20.0)
            count = min(int(math.ceil(2 * half / step)) + 1, 20001)
            t = np.union1d(np.linspace(-half, half, count), [beam])
            fixed = np.full_like(t, other)
            u, v = (t, fixed) if axis == 0 else (fixed, t)
            cut = np.abs(_array_factor(geom.x, geom.y, weights, k, u, v))
            peak = float(cut.max())
            if peak <= 0:
                continue
            level = _sidelobe_level(
                np.asarray(pa.linear_to_db((cut / peak) ** 2), dtype=float)
            )
            if level is not None:
                levels.append(level)
        return max(levels) if levels else None

    def full_pattern(
        self,
        spec: ArraySpec,
        freq_hz: float,
        theta0: float | None = None,
        phi0: float | None = None,
    ) -> PatternResult:
        """Compute a full 2-D pattern and return a :class:`PatternResult`.

        The element weights are the product of steering weights and the
        amplitude taper specified in *spec*. ``theta0``/``phi0`` default to
        ``spec.steer``.
        """
        if theta0 is None:
            theta0 = spec.steer.theta_deg
        if phi0 is None:
            phi0 = spec.steer.phi_deg
        logger.debug(
            "full_pattern: %dx%d, freq=%.2e Hz, taper=%s",
            spec.size[0], spec.size[1], freq_hz, spec.taper,
        )
        geom = self.create_geometry(spec, freq_hz)
        steering = self.compute_steering_weights(geom, freq_hz, theta0, phi0)
        taper = self.apply_taper(spec)
        weights = steering * taper

        k = wavenumber(freq_hz)

        theta_1d, phi_1d, pattern_db, grid_peak = _hemisphere_pattern(geom, weights, k)

        # A phase-steered beam with a real taper peaks exactly at (theta0,
        # phi0), usually between grid samples; the grid's largest sample
        # understates the peak, so correct the directivity by the difference.
        u0, v0 = _direction_cosines(theta0, phi0)
        beam = abs(complex(_array_factor(geom.x, geom.y, weights, k, u0, v0)))
        peak_gain_db = 20.0 * math.log10(beam / grid_peak) if grid_peak > 0 and beam > 0 else 0.0
        directivity_dbi = _directivity_dbi(theta_1d, phi_1d, pattern_db) + max(0.0, peak_gain_db)

        # E/H cuts through the beam for beamwidth; sidelobe level from the
        # array-axis cuts through the beam.
        theta_cut, e_plane_db, h_plane_db = self._cuts(spec, freq_hz, geom, weights, theta0, phi0)
        e_hpbw = pa.compute_half_power_beamwidth(theta_cut, e_plane_db)
        h_hpbw = pa.compute_half_power_beamwidth(theta_cut, h_plane_db)
        sll = self._peak_sidelobe_db(spec, freq_hz, geom, weights, theta0, phi0)

        return PatternResult(
            theta_deg=np.rad2deg(theta_1d).tolist(),
            phi_deg=np.rad2deg(phi_1d).tolist(),
            pattern_db=pattern_db.tolist(),
            directivity_dbi=directivity_dbi,
            sidelobe_level_db=sll,
            metadata={
                "e_plane_hpbw_deg": e_hpbw,
                "h_plane_hpbw_deg": h_hpbw,
                "theta0_deg": theta0,
                "phi0_deg": phi0,
                "freq_hz": freq_hz,
            },
        )

    # ── multi-beam ─────────────────────────────────────────────────────

    def multi_beam(
        self,
        spec: ArraySpec,
        freq_hz: float,
        beam_directions: list[tuple[float, float]],
    ) -> PatternResult:
        """Compute a multi-beam pattern via weight superposition."""
        geom = self.create_geometry(spec, freq_hz)
        k = wavenumber(freq_hz)
        taper = self.apply_taper(spec)
        weights = pa.multi_beam_weights_superposition(
            geom, k, beam_directions, tapers=[taper] * len(beam_directions),
        )

        theta_1d, phi_1d, pattern_db, _ = _hemisphere_pattern(geom, weights, k)

        directivity_dbi = _directivity_dbi(theta_1d, phi_1d, pattern_db)

        return PatternResult(
            theta_deg=np.rad2deg(theta_1d).tolist(),
            phi_deg=np.rad2deg(phi_1d).tolist(),
            pattern_db=pattern_db.tolist(),
            directivity_dbi=directivity_dbi,
            metadata={
                "beam_directions": beam_directions,
                "taper": spec.taper,
                "freq_hz": freq_hz,
            },
        )

    # ── null steering ──────────────────────────────────────────────────

    def null_steering(
        self,
        spec: ArraySpec,
        freq_hz: float,
        theta0: float,
        phi0: float,
        null_directions: list[tuple[float, float]],
    ) -> PatternResult:
        """Compute a pattern with nulls steered to specific directions."""
        geom = self.create_geometry(spec, freq_hz)
        k = wavenumber(freq_hz)
        steer = self.compute_steering_weights(geom, freq_hz, theta0, phi0)
        initial = steer * self.apply_taper(spec)
        weights = pa.null_steering_projection(
            geom, k, theta0, phi0, null_directions, initial_weights=initial,
        )

        theta_1d, phi_1d, pattern_db, _ = _hemisphere_pattern(geom, weights, k)

        directivity_dbi = _directivity_dbi(theta_1d, phi_1d, pattern_db)

        return PatternResult(
            theta_deg=np.rad2deg(theta_1d).tolist(),
            phi_deg=np.rad2deg(phi_1d).tolist(),
            pattern_db=pattern_db.tolist(),
            directivity_dbi=directivity_dbi,
            metadata={
                "theta0_deg": theta0,
                "phi0_deg": phi0,
                "null_directions": null_directions,
                "taper": spec.taper,
                "freq_hz": freq_hz,
            },
        )

    # ── impairments ────────────────────────────────────────────────────

    def with_impairments(
        self,
        weights: np.ndarray,
        phase_bits: int | None = None,
    ) -> np.ndarray:
        """Apply hardware impairments (phase quantisation) to *weights*.

        Parameters
        ----------
        weights:
            Complex element weights.
        phase_bits:
            If not ``None``, quantise the phase of each weight to
            ``2**phase_bits`` levels.
        """
        if phase_bits is not None:
            weights = pa.quantize_phase(weights, phase_bits)
        return weights


# ── helpers ────────────────────────────────────────────────────────────

# Above this steering angle the isotropic-element model overstates gain:
# real elements roll off toward the array plane.
_ENDFIRE_WARN_DEG = 70.0


def pattern_warnings(
    dx_m: float,
    dy_m: float,
    freq_hz: float,
    beams: list[tuple[float, float]],
) -> list[str]:
    """Physics caveats for a rectangular array steered to *beams* (theta, phi deg).

    Flags grating lobes that enter visible space (exact check over the
    rectangular-lattice lobes, not the 1/(1 + sin theta0) rule of thumb)
    and steering near endfire.
    """
    lam = _C / freq_hz
    out: list[str] = []
    for theta0, phi0 in beams:
        ux = math.sin(math.radians(theta0)) * math.cos(math.radians(phi0))
        uy = math.sin(math.radians(theta0)) * math.sin(math.radians(phi0))
        lobes = []
        for m in range(-3, 4):
            for n in range(-3, 4):
                if m == 0 and n == 0:
                    continue
                gx = ux - m * lam / dx_m
                gy = uy - n * lam / dy_m
                if gx * gx + gy * gy < 1.0:
                    gt = math.degrees(math.asin(min(1.0, math.hypot(gx, gy))))
                    gp = math.degrees(math.atan2(gy, gx))
                    lobes.append(f"({gt:.1f}, {gp:.1f})")
        if lobes:
            out.append(
                f"grating lobe(s) in visible space for beam ({theta0:g}, {phi0:g}) deg at "
                f"(theta, phi) = {', '.join(lobes)}: spacing {dx_m / lam:.3f} x {dy_m / lam:.3f} "
                "wavelengths is too large for this scan"
            )
        if theta0 > _ENDFIRE_WARN_DEG:
            out.append(
                f"beam ({theta0:g}, {phi0:g}) deg is near endfire; the isotropic-element "
                "model overstates gain there"
            )
    return out



def _cut_points(spec: ArraySpec, freq_hz: float) -> int:
    """Samples for a -90..90 deg cut: at most 0.5 deg apart, and at least 20
    per broadside half-power beamwidth (~50.8 deg / aperture in wavelengths),
    capped at 20001."""
    wavelength = _C / freq_hz
    aperture_m = max(spec.size[0] * spec.spacing_m[0], spec.size[1] * spec.spacing_m[1])
    aperture_wl = aperture_m / wavelength
    step = min(0.5, 50.8 / aperture_wl / 20.0)
    return min(int(math.ceil(180.0 / step)) + 1, 20001)


def _sidelobe_level(cut_db: np.ndarray) -> float | None:
    """Peak sidelobe level of a 1-D pattern cut, in dB relative to the peak.

    The main lobe extends from the peak down to the first null on each side
    (the first sample where the pattern stops falling). The sidelobe level
    is the highest sample outside that span, or ``None`` if there is none.
    """
    cut = np.asarray(cut_db, dtype=float)
    peak_idx = int(np.argmax(cut))
    peak_val = cut[peak_idx]

    left = peak_idx
    while left > 0 and cut[left - 1] <= cut[left]:
        left -= 1
    right = peak_idx
    while right < len(cut) - 1 and cut[right + 1] <= cut[right]:
        right += 1

    outside = np.concatenate([cut[:left], cut[right + 1 :]])
    if outside.size == 0:
        return None
    return float(np.max(outside) - peak_val)
