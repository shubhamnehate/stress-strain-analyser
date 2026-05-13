"""
Unit tests for curve_fitting module.
Run with:  pytest tests/
"""

import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.curve_fitting import (
    fit_elastic_modulus,
    find_yield_point,
    find_peak_strength,
    find_failure_point,
    extract_all_parameters,
)


# ─── Fixtures ──────────────────────────────────────────────────────────────

def make_brittle_curve():
    """Simple piecewise brittle curve for testing."""
    rng = np.random.default_rng(0)
    E = 50_000
    n = 200
    eps_f = 0.004
    strain = np.linspace(0, eps_f, n)
    eps_y  = 0.0025
    stress = np.where(strain <= eps_y, E * strain,
                      E * eps_y * np.exp(-80 * (strain - eps_y)))
    stress += rng.normal(0, 0.2, n)
    stress = np.clip(stress, 0, None)
    return strain, stress


def make_ductile_curve():
    rng = np.random.default_rng(1)
    E = 180_000
    sy = 250.0
    n = 500
    eps_f = 0.18
    strain = np.linspace(0, eps_f, n)
    eps_y = sy / E
    stress = np.where(strain <= eps_y, E * strain,
                      sy + (410 - sy) * ((strain - eps_y) / (eps_f - eps_y))**0.3)
    stress += rng.normal(0, 1.0, n)
    stress = np.clip(stress, 0, None)
    return strain, stress


# ─── Tests ─────────────────────────────────────────────────────────────────

class TestElasticModulus:
    def test_known_E(self):
        """Fit should recover E within 5% for clean linear data."""
        E_true = 70_000
        strain = np.linspace(0, 0.002, 100)
        stress = E_true * strain
        E_fit, _, _ = fit_elastic_modulus(strain, stress)
        assert abs(E_fit - E_true) / E_true < 0.05

    def test_noisy_linear(self):
        rng = np.random.default_rng(99)
        E_true = 40_000
        strain = np.linspace(0, 0.003, 150)
        stress = E_true * strain + rng.normal(0, 20, 150)
        E_fit, _, _ = fit_elastic_modulus(strain, stress)
        assert abs(E_fit - E_true) / E_true < 0.10

    def test_returns_positive_E(self):
        strain, stress = make_brittle_curve()
        E, intercept, idx = fit_elastic_modulus(strain, stress)
        assert E > 0
        assert 0 <= idx < len(strain)


class TestYieldPoint:
    def test_yield_is_before_peak(self):
        strain, stress = make_ductile_curve()
        E, intercept, _ = fit_elastic_modulus(strain, stress)
        yield_idx, yield_strain, yield_stress = find_yield_point(strain, stress, E, intercept)
        peak_idx, _ = find_peak_strength(stress)
        assert yield_idx < peak_idx

    def test_yield_strain_positive(self):
        strain, stress = make_brittle_curve()
        E, intercept, _ = fit_elastic_modulus(strain, stress)
        _, yield_strain, yield_stress = find_yield_point(strain, stress, E, intercept)
        assert yield_strain > 0
        assert yield_stress > 0


class TestPeakAndFailure:
    def test_peak_is_max_stress(self):
        strain, stress = make_brittle_curve()
        idx, val = find_peak_strength(stress)
        assert val == pytest.approx(max(stress), rel=1e-6)

    def test_failure_idx_after_peak(self):
        strain, stress = make_brittle_curve()
        peak_idx, _ = find_peak_strength(stress)
        fail_idx, _ = find_failure_point(strain, stress)
        assert fail_idx >= peak_idx

    def test_failure_strain_lt_max(self):
        strain, stress = make_brittle_curve()
        _, failure_strain = find_failure_point(strain, stress)
        assert failure_strain <= strain[-1]


class TestExtractAll:
    def test_all_keys_present(self):
        strain, stress = make_ductile_curve()
        params = extract_all_parameters(strain, stress)
        expected_keys = {
            'elastic_modulus_MPa', 'yield_stress_MPa', 'yield_strain',
            'peak_stress_MPa', 'failure_strain', 'yield_idx', 'peak_idx', 'fail_idx'
        }
        assert expected_keys.issubset(params.keys())

    def test_monotone_indices(self):
        strain, stress = make_ductile_curve()
        params = extract_all_parameters(strain, stress)
        assert params['yield_idx'] < params['peak_idx']
        assert params['peak_idx'] <= params['fail_idx']
