"""Tests for coupled_pattern (S-matrix coupling overlay)."""

from __future__ import annotations

import numpy as np
import pytest

from apab.core.schemas import ArraySpec, PatternResult, ScanPoint
from apab.pattern.coupled_pattern import coupled_pattern
from apab.pattern.wrappers_pam import PAMPatternEngine

FREQ_HZ = 10e9
NX, NY = 4, 4
N_ELEMENTS = NX * NY


@pytest.fixture
def engine() -> PAMPatternEngine:
    return PAMPatternEngine()


@pytest.fixture
def spec() -> ArraySpec:
    wavelength = 3e8 / FREQ_HZ
    half_lambda = wavelength / 2.0
    return ArraySpec(
        size=[NX, NY],
        spacing_m=[half_lambda, half_lambda],
        taper="uniform",
        steer=ScanPoint(theta_deg=0, phi_deg=0),
    )


class TestCoupledPatternFallback:
    """When s_matrix is None, coupled_pattern should fall back to full_pattern."""

    def test_returns_pattern_result(
        self, engine: PAMPatternEngine, spec: ArraySpec,
    ) -> None:
        result = coupled_pattern(engine, spec, FREQ_HZ, theta0=0, phi0=0)
        assert isinstance(result, PatternResult)

    def test_matches_uncoupled(
        self, engine: PAMPatternEngine, spec: ArraySpec,
    ) -> None:
        uncoupled = engine.full_pattern(spec, FREQ_HZ, theta0=0, phi0=0)
        fallback = coupled_pattern(
            engine, spec, FREQ_HZ, theta0=0, phi0=0, s_matrix=None,
        )
        # Should produce identical patterns since no coupling is applied
        np.testing.assert_allclose(
            np.asarray(fallback.pattern_db),
            np.asarray(uncoupled.pattern_db),
        )
        assert fallback.directivity_dbi == uncoupled.directivity_dbi


class TestCoupledPatternNoCoupling:
    """Without mutual coupling the pattern shape and directivity are unchanged.

    The radiating weights are (I - S) a. A diagonal S with equal entries
    (identical mismatch, no coupling) only scales them by (1 - s11).
    S = I would be total reflection; see test_physics_reference.py.
    """

    @staticmethod
    def _excitation(engine: PAMPatternEngine, spec: ArraySpec) -> np.ndarray:
        geom = engine.create_geometry(spec, FREQ_HZ)
        steering = engine.compute_steering_weights(geom, FREQ_HZ, 0, 0)
        return steering * engine.apply_taper(spec)  # type: ignore[no-any-return]

    def test_equal_mismatch_keeps_pattern(
        self, engine: PAMPatternEngine, spec: ArraySpec,
    ) -> None:
        excitation = self._excitation(engine, spec)
        s_matrix = 0.3 * np.exp(1j * 0.7) * np.eye(N_ELEMENTS, dtype=complex)

        result_coupled = coupled_pattern(
            engine, spec, FREQ_HZ, theta0=0, phi0=0,
            s_matrix=s_matrix, excitation=excitation,
        )
        result_uncoupled = engine.full_pattern(spec, FREQ_HZ, theta0=0, phi0=0)

        # Compare above -60 dB: deep nulls are rounding noise.
        np.testing.assert_allclose(
            np.maximum(np.asarray(result_coupled.pattern_db), -60.0),
            np.maximum(np.asarray(result_uncoupled.pattern_db), -60.0),
            atol=1e-6,
        )

    def test_equal_mismatch_keeps_directivity(
        self, engine: PAMPatternEngine, spec: ArraySpec,
    ) -> None:
        excitation = self._excitation(engine, spec)
        s_matrix = 0.3 * np.eye(N_ELEMENTS, dtype=complex)

        result = coupled_pattern(
            engine, spec, FREQ_HZ, theta0=0, phi0=0,
            s_matrix=s_matrix, excitation=excitation,
        )
        uncoupled = engine.full_pattern(spec, FREQ_HZ, theta0=0, phi0=0)

        assert result.directivity_dbi is not None
        assert uncoupled.directivity_dbi is not None
        assert abs(result.directivity_dbi - uncoupled.directivity_dbi) < 0.01


class TestCoupledPatternValidation:
    """Edge-case and validation tests."""

    def test_s_matrix_without_excitation_raises(
        self, engine: PAMPatternEngine, spec: ArraySpec,
    ) -> None:
        s = np.eye(N_ELEMENTS, dtype=complex)
        with pytest.raises(ValueError, match="excitation must be provided"):
            coupled_pattern(
                engine, spec, FREQ_HZ, theta0=0, phi0=0,
                s_matrix=s, excitation=None,
            )
