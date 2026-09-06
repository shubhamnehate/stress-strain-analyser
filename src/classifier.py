"""
Rule-based brittle–ductile failure regime classifier.

Three features drive the classification:

  1. Strain-to-failure (eps_f)
       brittle    : eps_f < 1 %
       semi-brittle: 1 % <= eps_f < 3 %
       ductile    : eps_f >= 3 %

  2. Post-peak softening gradient (dσ/dε after UCS/UTS)
       steep negative gradient -> brittle behaviour

  3. Fracture energy ratio (elastic energy / total energy to failure)
       high ratio (mostly elastic) -> brittle

Each feature contributes a score; final class is determined by total score.
Thresholds are calibrated against published datasets for limestone, sandstone,
granite, and metals under confining pressures 0–100 MPa.
"""

import numpy as np

# np.trapz was renamed to np.trapezoid in NumPy 2.0; keep both working.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


class BrittleDuctileClassifier:
    # Strain thresholds (dimensionless)
    EPS_BRITTLE = 0.010      # < 1 %  -> brittle contribution
    EPS_DUCTILE = 0.030      # >= 3 % -> ductile contribution

    # Post-peak softening gradient thresholds (MPa / unit strain)
    GRAD_STEEP = -200.0      # steeper than this -> brittle
    GRAD_MODERATE = -50.0    # between -200 and -50 -> semi-brittle

    # Elastic energy fraction thresholds
    ENERGY_RATIO_BRITTLE = 0.65   # mostly elastic -> brittle
    ENERGY_RATIO_DUCTILE = 0.25   # mostly inelastic -> ductile

    def classify(self, strain, stress, params):
        """
        Classify failure regime from curve features.

        Parameters
        ----------
        strain : np.ndarray
        stress : np.ndarray
        params : dict  – output of curve_fitting.extract_all_parameters()

        Returns
        -------
        dict with keys:
            regime, failure_strain, softening_gradient,
            energy_to_fracture_MPa, elastic_energy_MPa, energy_ratio,
            brittle_score, feature_breakdown
        """
        eps_f     = params['failure_strain']
        peak_idx  = params['peak_idx']
        fail_idx  = params['fail_idx']
        yield_idx = params['yield_idx']

        softening_grad = self._softening_gradient(strain, stress, peak_idx, fail_idx)
        energy_to_frac = float(_trapezoid(stress[:fail_idx + 1], strain[:fail_idx + 1]))
        elastic_energy  = 0.5 * params['yield_stress_MPa'] * params['yield_strain']
        energy_ratio    = (elastic_energy / energy_to_frac
                           if energy_to_frac > 0 else 1.0)

        score, breakdown = self._score(eps_f, softening_grad, energy_ratio)
        regime = self._regime(score)

        return {
            'regime': regime,
            'failure_strain': eps_f,
            'softening_gradient_MPa': softening_grad,
            'energy_to_fracture_MPa': energy_to_frac,
            'elastic_energy_MPa': elastic_energy,
            'energy_ratio': energy_ratio,
            'brittle_score': score,
            'feature_breakdown': breakdown,
        }

    # -------------------------------------------------------------------------

    def _softening_gradient(self, strain, stress, peak_idx, fail_idx):
        """Mean dσ/dε over post-peak region (negative for softening)."""
        if fail_idx <= peak_idx:
            return 0.0
        delta_s = stress[fail_idx] - stress[peak_idx]
        delta_e = strain[fail_idx] - strain[peak_idx]
        return float(delta_s / delta_e) if delta_e > 0 else 0.0

    def _score(self, eps_f, grad, energy_ratio):
        score = 0
        breakdown = {}

        # Feature 1: strain to failure
        if eps_f < self.EPS_BRITTLE:
            s1 = 2
        elif eps_f < self.EPS_DUCTILE:
            s1 = 1
        else:
            s1 = 0
        score += s1
        breakdown['strain_score'] = s1

        # Feature 2: post-peak gradient
        if grad < self.GRAD_STEEP:
            s2 = 2
        elif grad < self.GRAD_MODERATE:
            s2 = 1
        else:
            s2 = 0
        score += s2
        breakdown['gradient_score'] = s2

        # Feature 3: energy ratio
        if energy_ratio > self.ENERGY_RATIO_BRITTLE:
            s3 = 2
        elif energy_ratio > self.ENERGY_RATIO_DUCTILE:
            s3 = 1
        else:
            s3 = 0
        score += s3
        breakdown['energy_score'] = s3

        return score, breakdown

    def _regime(self, score):
        if score >= 4:
            return 'brittle'
        elif score >= 2:
            return 'semi-brittle'
        else:
            return 'ductile'
