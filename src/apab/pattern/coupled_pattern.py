"""Coupled-pattern computation: apply an S-matrix to the array excitation."""

from __future__ import annotations

import warnings

import numpy as np

from apab.core.schemas import ArraySpec, PatternResult
from apab.pattern.wrappers_pam import (
    PAMPatternEngine,
    _directivity_dbi,
    _hemisphere_pattern,
    wavenumber,
)

# Tolerances for the passivity and reciprocity warnings.
_PASSIVITY_TOL = 1e-6
_RECIPROCITY_TOL = 1e-6


def coupled_pattern(
    engine: PAMPatternEngine,
    spec: ArraySpec,
    freq_hz: float,
    theta0: float,
    phi0: float,
    s_matrix: np.ndarray | None = None,
    excitation: np.ndarray | None = None,
) -> PatternResult:
    """Compute a far-field pattern with mutual coupling from an S-matrix.

    With incident waves ``a`` the ports reflect ``b = S a``, and each
    element radiates in proportion to its port current, ``a - b``. The
    pattern therefore uses the weights ``(I - S) a`` with each element's
    isolated pattern (isotropic here). This is the standard first-order
    coupling model; it assumes minimum-scattering elements.

    If *s_matrix* is ``None`` the function falls back to
    :meth:`PAMPatternEngine.full_pattern` (no coupling applied).

    Parameters
    ----------
    engine:
        A :class:`PAMPatternEngine` instance.
    spec:
        Array specification.
    freq_hz:
        Operating frequency in Hz.
    theta0, phi0:
        Steering direction in degrees (used by the fallback and recorded in
        the metadata; the steering itself is in *excitation*).
    s_matrix:
        Complex S-parameter matrix of shape ``(N, N)`` where *N* is the
        number of elements. ``None`` disables coupling.
    excitation:
        Complex incident-wave vector ``a`` of length *N*. Required when
        *s_matrix* is provided.

    Raises
    ------
    ValueError
        If the shapes do not match the array, or if ``(I - S) a`` is zero
        (all incident power reflected, nothing radiates).

    Warns
    -----
    UserWarning
        If *s_matrix* is not passive (largest singular value above 1) or
        not reciprocal (``S != S.T``).
    """
    if s_matrix is None:
        return engine.full_pattern(spec, freq_hz, theta0, phi0)

    if excitation is None:
        raise ValueError(
            "excitation must be provided when s_matrix is not None"
        )

    n = spec.size[0] * spec.size[1]
    s = np.asarray(s_matrix, dtype=complex)
    a = np.asarray(excitation, dtype=complex)
    if s.shape != (n, n):
        raise ValueError(f"s_matrix must have shape ({n}, {n}) for this array; got {s.shape}")
    if a.shape != (n,):
        raise ValueError(f"excitation must have length {n} for this array; got shape {a.shape}")

    sigma_max = float(np.linalg.norm(s, 2))
    if sigma_max > 1.0 + _PASSIVITY_TOL:
        warnings.warn(
            f"s_matrix is not passive: largest singular value {sigma_max:.3f} > 1",
            UserWarning,
            stacklevel=2,
        )
    asym = float(np.max(np.abs(s - s.T)))
    if asym > _RECIPROCITY_TOL:
        warnings.warn(
            f"s_matrix is not reciprocal: max |S_ij - S_ji| = {asym:.3g}",
            UserWarning,
            stacklevel=2,
        )

    radiating = (np.eye(n) - s) @ a
    if not np.any(np.abs(radiating) > 1e-12 * max(float(np.max(np.abs(a))), 1e-300)):
        raise ValueError(
            "(I - S) @ excitation is zero: the ports reflect all incident power "
            "and the array does not radiate"
        )

    geom = engine.create_geometry(spec, freq_hz)
    k = wavenumber(freq_hz)

    theta_1d, phi_1d, pattern_db, _ = _hemisphere_pattern(geom, radiating, k)
    directivity_dbi = _directivity_dbi(theta_1d, phi_1d, pattern_db)

    return PatternResult(
        theta_deg=np.rad2deg(theta_1d).tolist(),
        phi_deg=np.rad2deg(phi_1d).tolist(),
        pattern_db=pattern_db.tolist(),
        directivity_dbi=directivity_dbi,
        metadata={
            "coupled": True,
            "coupling_model": "(I - S) a, minimum-scattering elements",
            "theta0_deg": theta0,
            "phi0_deg": phi0,
            "freq_hz": freq_hz,
        },
    )
