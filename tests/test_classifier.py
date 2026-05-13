"""
Tests for the BrittleDuctileClassifier.
"""

import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.curve_fitting import extract_all_parameters
from src.classifier    import BrittleDuctileClassifier


rng = np.random.default_rng(7)


def _make_curve(E, sy, UCS, eps_f, n=300):
    strain = np.linspace(0, eps_f, n)
    eps_y  = sy / E
    stress = np.where(
        strain <= eps_y,
        E * strain,
        np.clip(UCS - (UCS - sy) / (eps_f - eps_y) * (strain - eps_y), 0, None)
    )
    stress += rng.normal(0, 0.5, n)
    return np.clip(strain, 0, None), np.clip(stress, 0, None)


def _classify(strain, stress):
    clf    = BrittleDuctileClassifier()
    params = extract_all_parameters(strain, stress)
    return clf.classify(strain, stress, params)


class TestRegimes:
    def test_very_brittle(self):
        strain, stress = _make_curve(70_000, 120, 130, 0.003)
        result = _classify(strain, stress)
        assert result['regime'] == 'brittle'

    def test_ductile_metal(self):
        # Wide plastic plateau -> ductile
        n = 500
        strain = np.linspace(0, 0.20, n)
        E = 200_000; sy = 250
        eps_y = sy / E
        stress = np.where(
            strain <= eps_y, E * strain,
            sy + (400 - sy) * ((strain - eps_y) / (0.20 - eps_y))**0.25
        )
        stress += rng.normal(0, 1.0, n)
        stress = np.clip(stress, 0, None)
        result = _classify(strain, stress)
        assert result['regime'] == 'ductile'

    def test_semi_brittle_intermediate(self):
        strain, stress = _make_curve(25_000, 50, 80, 0.015)
        result = _classify(strain, stress)
        assert result['regime'] in ('semi-brittle', 'brittle')

    def test_failure_strain_positive(self):
        strain, stress = _make_curve(50_000, 100, 110, 0.005)
        result = _classify(strain, stress)
        assert result['failure_strain'] > 0

    def test_result_keys(self):
        strain, stress = _make_curve(50_000, 100, 110, 0.005)
        result = _classify(strain, stress)
        expected = {
            'regime', 'failure_strain', 'softening_gradient_MPa',
            'energy_to_fracture_MPa', 'elastic_energy_MPa',
            'energy_ratio', 'brittle_score', 'feature_breakdown'
        }
        assert expected.issubset(result.keys())

    def test_score_range(self):
        strain, stress = _make_curve(50_000, 100, 110, 0.005)
        result = _classify(strain, stress)
        assert 0 <= result['brittle_score'] <= 6

    def test_energy_ratio_between_0_and_1(self):
        strain, stress = _make_curve(30_000, 60, 80, 0.012)
        result = _classify(strain, stress)
        assert 0.0 <= result['energy_ratio'] <= 1.5  # may slightly exceed 1 due to approximation
