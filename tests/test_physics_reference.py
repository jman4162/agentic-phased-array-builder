"""Closed-form reference checks for the array-pattern and system numbers.

Every other pattern test only checks types and signs. These compare APAB's
outputs with array theory, so a units or convention error shows up as a
failed assertion instead of a plausible-looking number.

Conventions under test: element positions in metres, isotropic elements,
and directivity integrated over the upper hemisphere (no back radiation),
which is the convention phased-array-systems uses for 4*pi*A/lambda^2.
"""

from __future__ import annotations

import asyncio
import math
import warnings

import numpy as np
import pytest

from apab.core.schemas import ArraySpec, ScanPoint
from apab.pattern.coupled_pattern import coupled_pattern
from apab.pattern.wrappers_pam import PAMPatternEngine

C0 = 299_792_458.0
FREQ_HZ = 28e9
LAM = C0 / FREQ_HZ
D_M = 0.005  # 0.467 wavelengths at 28 GHz


def _spec(nx: int, ny: int, taper: str = "uniform", theta: float = 0.0) -> ArraySpec:
    return ArraySpec(
        size=[nx, ny],
        spacing_m=[D_M, D_M],
        taper=taper,
        steer=ScanPoint(theta_deg=theta, phi_deg=0.0),
    )


def _exact_isotropic_directivity_db(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Full-sphere directivity of isotropic point sources at broadside.

    D = |sum w|^2 / sum_mn w_m w_n^* sinc(k r_mn), with sinc(u) = sin(u)/u.
    """
    k = 2 * math.pi / LAM
    r = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    kr = k * r
    s = np.ones_like(kr)
    nz = kr > 0
    s[nz] = np.sin(kr[nz]) / kr[nz]
    num = abs(np.sum(w)) ** 2
    den = float(np.real(np.sum(np.outer(w, np.conj(w)) * s)))
    return 10 * math.log10(num / den)


@pytest.fixture(scope="module")
def engine() -> PAMPatternEngine:
    return PAMPatternEngine()


class TestDirectivity:
    def test_matches_exact_isotropic_sum(self, engine: PAMPatternEngine) -> None:
        # The pattern of a planar array is symmetric about its plane, so the
        # hemisphere convention is exactly 3.01 dB above the full sphere.
        spec = _spec(8, 8)
        geom = engine.create_geometry(spec, FREQ_HZ)
        w = engine.compute_steering_weights(geom, FREQ_HZ, 0, 0) * engine.apply_taper(spec)
        exact = _exact_isotropic_directivity_db(np.asarray(geom.x), np.asarray(geom.y), w)
        result = engine.full_pattern(spec, FREQ_HZ, 0, 0)
        assert result.directivity_dbi == pytest.approx(exact + 10 * math.log10(2), abs=0.1)

    def test_near_aperture_formula(self, engine: PAMPatternEngine) -> None:
        area = (8 * D_M) ** 2
        aperture_db = 10 * math.log10(4 * math.pi * area / LAM**2)
        result = engine.full_pattern(_spec(8, 8), FREQ_HZ, 0, 0)
        assert result.directivity_dbi == pytest.approx(aperture_db, abs=0.5)

    def test_grows_6db_when_elements_quadruple(self, engine: PAMPatternEngine) -> None:
        d8 = engine.full_pattern(_spec(8, 8), FREQ_HZ, 0, 0).directivity_dbi
        d16 = engine.full_pattern(_spec(16, 16), FREQ_HZ, 0, 0).directivity_dbi
        assert d16 - d8 == pytest.approx(6.02, abs=0.3)

    def test_decreases_with_scan(self, engine: PAMPatternEngine) -> None:
        d = [
            engine.full_pattern(_spec(8, 8, theta=t), FREQ_HZ, t, 0).directivity_dbi
            for t in (0.0, 30.0, 60.0)
        ]
        assert d[0] > d[1] > d[2]
        # Projected aperture: about 10*log10(cos 60 deg) = -3 dB at 60 deg.
        assert d[2] - d[0] == pytest.approx(-3.0, abs=0.6)

    def test_multi_beam_and_null_steer_directivity_plausible(
        self, engine: PAMPatternEngine
    ) -> None:
        spec = _spec(8, 8)
        single = engine.full_pattern(spec, FREQ_HZ, 0, 0).directivity_dbi
        nulled = engine.null_steering(spec, FREQ_HZ, 0, 0, [(30.0, 0.0)]).directivity_dbi
        two = engine.multi_beam(spec, FREQ_HZ, [(0.0, 0.0), (30.0, 0.0)]).directivity_dbi
        # One extra null costs little gain; splitting into two beams costs ~3 dB.
        assert nulled == pytest.approx(single, abs=1.0)
        assert two == pytest.approx(single - 3.0, abs=1.0)


class TestSidelobeLevel:
    def test_cut_resolution_follows_beamwidth(self, engine: PAMPatternEngine) -> None:
        # 64 elements at 0.467 wavelengths: main lobe ~1.7 deg wide. A fixed
        # 0.5 deg cut lands between sidelobe samples (reads -14.0 dB).
        from apab.pattern.wrappers_pam import _sidelobe_level

        theta, e_db, _h_db = engine.pattern_cuts(_spec(64, 64), FREQ_HZ)
        assert float(np.diff(theta).max()) <= 0.1
        assert _sidelobe_level(e_db) == pytest.approx(-13.26, abs=0.05)

    def test_uniform_8_elements(self, engine: PAMPatternEngine) -> None:
        # Uniform N=8 linear array: first sidelobe -12.80 dB.
        result = engine.full_pattern(_spec(8, 8), FREQ_HZ, 0, 0)
        assert result.sidelobe_level_db == pytest.approx(-12.80, abs=0.1)

    def test_uniform_large_n_approaches_13_26(self, engine: PAMPatternEngine) -> None:
        result = engine.full_pattern(_spec(32, 32), FREQ_HZ, 0, 0)
        assert result.sidelobe_level_db == pytest.approx(-13.26, abs=0.1)

    def test_taylor_meets_design_value(self, engine: PAMPatternEngine) -> None:
        # PAM's Taylor default is -30 dB (nbar=4); N=32 samples it closely.
        result = engine.full_pattern(_spec(32, 32, taper="taylor"), FREQ_HZ, 0, 0)
        assert result.sidelobe_level_db == pytest.approx(-30.0, abs=1.0)

    def test_reports_worse_plane(self, engine: PAMPatternEngine) -> None:
        # 16x4: the 4-element plane has the higher sidelobe (-11.3 dB).
        result = engine.full_pattern(_spec(16, 4), FREQ_HZ, 0, 0)
        assert result.sidelobe_level_db == pytest.approx(-11.30, abs=0.15)


def _steered(nx: int, ny: int, theta: float, phi: float, taper: str = "uniform") -> ArraySpec:
    return ArraySpec(
        size=[nx, ny],
        spacing_m=[D_M, D_M],
        taper=taper,
        steer=ScanPoint(theta_deg=theta, phi_deg=phi),
    )


class TestOffAxisSteer:
    """Beams steered off the array axes (phi0 not a multiple of 90 deg)."""

    @pytest.mark.parametrize("phi0", [0.0, 10.0, 20.0, 45.0, 90.0])
    def test_uniform_sidelobe_level_independent_of_phi0(
        self, engine: PAMPatternEngine, phi0: float
    ) -> None:
        # Separable uniform 16x16: the peak sidelobe is the N = 16 value
        # (-13.15 dB) along the array axes through the beam, wherever it points.
        result = engine.full_pattern(_steered(16, 16, 30.0, phi0), FREQ_HZ)
        assert result.sidelobe_level_db == pytest.approx(-13.15, abs=0.05)

    def test_taylor_sidelobe_level_off_axis(self, engine: PAMPatternEngine) -> None:
        on_axis = engine.full_pattern(_steered(16, 16, 30.0, 0.0, "taylor"), FREQ_HZ)
        off_axis = engine.full_pattern(_steered(16, 16, 30.0, 20.0, "taylor"), FREQ_HZ)
        assert on_axis.sidelobe_level_db is not None
        assert off_axis.sidelobe_level_db == pytest.approx(on_axis.sidelobe_level_db, abs=0.3)

    def test_cuts_pass_through_beam(self, engine: PAMPatternEngine) -> None:
        # E-plane: theta in the phi0 plane, beam at theta0. H-plane: angle from
        # the beam on the great circle orthogonal to it, beam at 0. Both are
        # normalised to the beam peak.
        theta, e_db, h_db = engine.pattern_cuts(_steered(8, 8, 30.0, 45.0), FREQ_HZ)
        assert theta[np.argmax(e_db)] == pytest.approx(30.0, abs=0.3)
        assert theta[np.argmax(h_db)] == pytest.approx(0.0, abs=0.3)
        assert max(np.max(e_db), np.max(h_db)) == pytest.approx(0.0, abs=0.01)
        # Away from the main lobe nothing comes near the peak.
        assert np.max(h_db[np.abs(theta) > 20.0]) < -10.0

    def test_h_plane_beamwidth_does_not_broaden_with_scan(
        self, engine: PAMPatternEngine
    ) -> None:
        broadside = engine.full_pattern(_steered(8, 8, 0.0, 45.0), FREQ_HZ)
        scanned = engine.full_pattern(_steered(8, 8, 30.0, 45.0), FREQ_HZ)
        assert scanned.metadata["h_plane_hpbw_deg"] == pytest.approx(
            broadside.metadata["h_plane_hpbw_deg"], rel=0.02
        )


class TestLargeArrays:
    def test_off_grid_beam_directivity(self, engine: PAMPatternEngine) -> None:
        # Beam midway between samples of the 0.5 x 1 deg grid: the grid's
        # largest sample is below the true peak.
        spec = _steered(32, 32, 40.25, 33.5)
        geom = engine.create_geometry(spec, FREQ_HZ)
        x, y = np.asarray(geom.x), np.asarray(geom.y)
        taper = engine.apply_taper(spec)
        # Full-sphere D = |AF(beam)|^2 / mean over the sphere of |AF|^2; the
        # mean is the sinc sum and |AF(beam)| = sum |w| for a phase-steered beam.
        k = 2 * math.pi / LAM
        kr = k * np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
        w = engine.compute_steering_weights(geom, FREQ_HZ, 40.25, 33.5) * taper
        sinc = np.where(kr > 0, np.sin(kr) / np.where(kr > 0, kr, 1.0), 1.0)
        mean_power = float(np.real(np.sum(np.outer(w, np.conj(w)) * sinc)))
        exact_hemisphere = 10 * math.log10(np.sum(np.abs(taper)) ** 2 / mean_power * 2)
        result = engine.full_pattern(spec, FREQ_HZ)
        assert result.directivity_dbi == pytest.approx(exact_hemisphere, abs=0.06)

    def test_full_pattern_memory_is_bounded(self, engine: PAMPatternEngine) -> None:
        # One (angles x elements) matrix for 24x24 on the 181 x 361 grid is
        # 600 MB of complex128; the evaluation must work in chunks.
        import tracemalloc

        tracemalloc.start()
        try:
            engine.full_pattern(_spec(24, 24), FREQ_HZ)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 200e6


class TestBeamwidthAndSteering:
    def test_uniform_hpbw(self, engine: PAMPatternEngine) -> None:
        n = 8
        expected = math.degrees(0.886 * LAM / (n * D_M))
        result = engine.full_pattern(_spec(n, n), FREQ_HZ, 0, 0)
        assert result.metadata["e_plane_hpbw_deg"] == pytest.approx(expected, rel=0.03)

    def test_full_pattern_defaults_to_spec_steer(self, engine: PAMPatternEngine) -> None:
        spec = _spec(8, 8, theta=15.0)
        implicit = engine.full_pattern(spec, FREQ_HZ)
        explicit = engine.full_pattern(spec, FREQ_HZ, 15.0, 0.0)
        assert implicit.metadata["theta0_deg"] == 15.0
        assert implicit.directivity_dbi == pytest.approx(explicit.directivity_dbi)


class TestTaperIsApplied:
    def test_multi_beam_uses_taper(self, engine: PAMPatternEngine) -> None:
        beams = [(0.0, 0.0), (30.0, 0.0)]
        uni = engine.multi_beam(_spec(8, 8), FREQ_HZ, beams).directivity_dbi
        tay = engine.multi_beam(_spec(8, 8, taper="taylor"), FREQ_HZ, beams).directivity_dbi
        assert tay < uni - 0.3

    def test_null_steering_uses_taper(self, engine: PAMPatternEngine) -> None:
        nulls = [(30.0, 0.0)]
        uni = engine.null_steering(_spec(8, 8), FREQ_HZ, 0, 0, nulls).directivity_dbi
        tay = engine.null_steering(
            _spec(8, 8, taper="taylor"), FREQ_HZ, 0, 0, nulls
        ).directivity_dbi
        assert tay < uni - 0.3


class TestCoupledPattern:
    def _excitation(self, engine: PAMPatternEngine, spec: ArraySpec) -> np.ndarray:
        geom = engine.create_geometry(spec, FREQ_HZ)
        steer = engine.compute_steering_weights(geom, FREQ_HZ, 0, 0)
        return steer * engine.apply_taper(spec)  # type: ignore[no-any-return]

    def test_zero_s_matrix_equals_uncoupled(self, engine: PAMPatternEngine) -> None:
        # S = 0: matched ports, no coupling. Nothing changes.
        spec = _spec(4, 4)
        a = self._excitation(engine, spec)
        coupled = coupled_pattern(
            engine, spec, FREQ_HZ, 0, 0, s_matrix=np.zeros((16, 16), complex), excitation=a
        )
        uncoupled = engine.full_pattern(spec, FREQ_HZ, 0, 0)
        assert coupled.directivity_dbi == pytest.approx(uncoupled.directivity_dbi, abs=1e-6)
        np.testing.assert_allclose(coupled.pattern_db, uncoupled.pattern_db, atol=1e-6)

    def test_weights_are_incident_minus_reflected(self, engine: PAMPatternEngine) -> None:
        # Radiated field follows the port current, a - b = (I - S) a.
        spec = _spec(4, 4)
        a = self._excitation(engine, spec)
        rng = np.random.default_rng(0)
        s = 0.05 * (rng.standard_normal((16, 16)) + 1j * rng.standard_normal((16, 16)))
        s = 0.5 * (s + s.T)  # reciprocal
        coupled = coupled_pattern(engine, spec, FREQ_HZ, 0, 0, s_matrix=s, excitation=a)

        import phased_array as pa

        geom = engine.create_geometry(spec, FREQ_HZ)
        k = 2 * math.pi / LAM
        _, _, expected_db = pa.compute_full_pattern(geom.x, geom.y, (np.eye(16) - s) @ a, k)
        np.testing.assert_allclose(coupled.pattern_db, expected_db, atol=1e-6)

    def test_total_reflection_raises(self, engine: PAMPatternEngine) -> None:
        spec = _spec(4, 4)
        a = self._excitation(engine, spec)
        with pytest.raises(ValueError, match="radiat"):
            coupled_pattern(engine, spec, FREQ_HZ, 0, 0, s_matrix=np.eye(16), excitation=a)

    def test_wrong_shape_raises(self, engine: PAMPatternEngine) -> None:
        spec = _spec(4, 4)
        a = self._excitation(engine, spec)
        with pytest.raises(ValueError, match="16"):
            coupled_pattern(engine, spec, FREQ_HZ, 0, 0, s_matrix=np.zeros((16, 15)), excitation=a)

    def test_non_passive_warns(self, engine: PAMPatternEngine) -> None:
        spec = _spec(4, 4)
        a = self._excitation(engine, spec)
        with pytest.warns(UserWarning, match="passive"):
            coupled_pattern(
                engine, spec, FREQ_HZ, 0, 0, s_matrix=-0.5 * np.eye(16) + 0.9, excitation=a
            )

    def test_non_reciprocal_warns(self, engine: PAMPatternEngine) -> None:
        spec = _spec(4, 4)
        a = self._excitation(engine, spec)
        s = np.zeros((16, 16), complex)
        s[0, 1] = 0.2
        with pytest.warns(UserWarning, match="reciprocal"):
            coupled_pattern(engine, spec, FREQ_HZ, 0, 0, s_matrix=s, excitation=a)

    def test_valid_s_matrix_does_not_warn(self, engine: PAMPatternEngine) -> None:
        spec = _spec(4, 4)
        a = self._excitation(engine, spec)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            coupled_pattern(
                engine, spec, FREQ_HZ, 0, 0, s_matrix=0.1 * np.eye(16), excitation=a
            )


def _system(**overrides: object) -> dict:
    from apab.mcp.tools_system import system_evaluate

    args: dict = dict(
        nx=8, ny=8, dx_m=D_M, dy_m=D_M, freq_hz=FREQ_HZ, bandwidth_hz=100e6,
        range_m=500.0, tx_power_w_per_elem=0.1, scenario_type="comms",
    )
    args.update(overrides)
    return asyncio.run(system_evaluate(**args))


class TestSystemConsistency:
    def test_pattern_and_system_directivity_agree(self, engine: PAMPatternEngine) -> None:
        pattern = engine.full_pattern(_spec(8, 8), FREQ_HZ, 0, 0).directivity_dbi
        system = _system()["directivity_db"]
        assert pattern == pytest.approx(system, abs=0.5)

    def test_system_taper_changes_result(self) -> None:
        uni = _system(taper="uniform")
        tay = _system(taper="taylor")
        assert tay["eirp_dbw"] < uni["eirp_dbw"]

    def test_system_rejects_unknown_taper(self) -> None:
        from mcp.server.fastmcp.exceptions import ToolError

        from apab.mcp.server import get_mcp

        tool = get_mcp()._tool_manager._tools["system_evaluate"]
        args = dict(
            nx=8, ny=8, dx_m=D_M, dy_m=D_M, freq_hz=FREQ_HZ, bandwidth_hz=100e6,
            range_m=500.0, tx_power_w_per_elem=0.1, scenario_type="comms",
            taper="not_a_taper",
        )
        with pytest.raises(ToolError, match="taper"):
            asyncio.run(tool.run(args))
