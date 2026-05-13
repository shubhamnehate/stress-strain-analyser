"""
Curve fitting and key mechanical parameter extraction from stress-strain data.

Methods follow standard geomechanics and materials testing conventions:
  - Elastic modulus: least-squares linear fit to initial linear segment
  - Yield point:    0.2% offset method (ASTM E8 / ISRM standard)
  - UTS/UCS:        global stress maximum
  - Failure strain: strain at which post-peak stress reaches 20% of peak

References:
  Jaeger, J.C., Cook, N.G.W., Zimmerman, R.W. (2007). Fundamentals of Rock
  Mechanics (4th ed.). Blackwell.
  Paterson, M.S., Wong, T.-F. (2005). Experimental Rock Deformation. Springer.
"""

import numpy as np
from scipy import stats


# ─────────────────────────────────────────────────────────────────────────────
# Elastic modulus
# ─────────────────────────────────────────────────────────────────────────────

def fit_elastic_modulus(strain, stress, initial_fraction=0.4):
    """
    Fit Young's / elastic modulus from the linear portion of the curve.

    Algorithm
    ---------
    1. Take the first `initial_fraction` of the data as a candidate window.
    2. Run OLS regression; identify points with residual > 2*sigma as outliers.
    3. Re-fit on inliers.
    4. Return slope (GPa), intercept, and the index of the last linear point.
    """
    n_pts = max(int(len(strain) * initial_fraction), 4)
    s_seg = strain[:n_pts]
    sig_seg = stress[:n_pts]

    slope, intercept, *_ = stats.linregress(s_seg, sig_seg)

    residuals = sig_seg - (slope * s_seg + intercept)
    sigma = np.std(residuals)
    inliers = np.abs(residuals) < 2.0 * sigma

    if inliers.sum() >= 3:
        slope, intercept, *_ = stats.linregress(s_seg[inliers], sig_seg[inliers])
        last_linear_idx = int(np.where(inliers)[0][-1])
    else:
        last_linear_idx = n_pts - 1

    return float(slope), float(intercept), last_linear_idx


# ─────────────────────────────────────────────────────────────────────────────
# Yield point
# ─────────────────────────────────────────────────────────────────────────────

def find_yield_point(strain, stress, E, intercept, offset=0.002):
    """
    Locate yield point via the 0.2% offset method.

    The offset line is  sigma = E * (epsilon - offset) + sigma_0,
    where sigma_0 is the stress-axis intercept from the elastic fit.
    The yield point is the first intersection of the actual curve with this
    offset line after the elastic region.

    Falls back to a deviation-from-linearity method if no intersection found.
    """
    offset_stress = E * (strain - offset) + intercept
    diff = stress - offset_stress

    # Find sign changes (curve crossing the offset line from below)
    sign_change_indices = np.where(np.diff(np.sign(diff)) > 0)[0]

    if len(sign_change_indices) > 0:
        idx = int(sign_change_indices[0])
        # Linear interpolation for sub-sample accuracy
        t = -diff[idx] / (diff[idx + 1] - diff[idx])
        yield_strain = strain[idx] + t * (strain[idx + 1] - strain[idx])
        yield_stress = stress[idx] + t * (stress[idx + 1] - stress[idx])
        return idx, float(yield_strain), float(yield_stress)

    return _yield_by_deviation(strain, stress, E, intercept)


def _yield_by_deviation(strain, stress, E, intercept):
    """Backup method: first point where stress deviates >2% from linear fit."""
    linear_stress = E * strain + intercept
    stress_range = np.max(stress) - np.min(stress)
    deviation = np.abs(stress - linear_stress) / stress_range

    above = np.where(deviation > 0.02)[0]
    idx = int(above[0]) if len(above) > 0 else len(strain) // 3
    return idx, float(strain[idx]), float(stress[idx])


# ─────────────────────────────────────────────────────────────────────────────
# Ultimate strength and failure
# ─────────────────────────────────────────────────────────────────────────────

def find_peak_strength(stress):
    """Return index and value of maximum stress (UTS or UCS)."""
    idx = int(np.argmax(stress))
    return idx, float(stress[idx])


def find_failure_point(strain, stress, residual_fraction=0.20):
    """
    Determine failure strain.

    Failure is defined as the first post-peak point at which stress drops
    to `residual_fraction` of peak stress.  If no such point exists (e.g.
    ductile material that never fully fails within test range), the last data
    point is returned.
    """
    peak_idx, peak_stress = find_peak_strength(stress)
    threshold = residual_fraction * peak_stress

    post_peak_stress = stress[peak_idx:]
    below = np.where(post_peak_stress < threshold)[0]

    if len(below) == 0:
        return len(strain) - 1, float(strain[-1])

    fail_idx = peak_idx + int(below[0])
    return fail_idx, float(strain[fail_idx])


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────

def extract_all_parameters(strain, stress):
    """
    Convenience wrapper: run full extraction pipeline and return dict of results.
    """
    E, intercept, linear_end_idx = fit_elastic_modulus(strain, stress)
    yield_idx, yield_strain, yield_stress = find_yield_point(
        strain, stress, E, intercept
    )
    peak_idx, peak_stress = find_peak_strength(stress)
    fail_idx, failure_strain = find_failure_point(strain, stress)

    return {
        'elastic_modulus_MPa': E,
        'intercept': intercept,
        'linear_end_idx': linear_end_idx,
        'yield_idx': yield_idx,
        'yield_strain': yield_strain,
        'yield_stress_MPa': yield_stress,
        'peak_idx': peak_idx,
        'peak_stress_MPa': peak_stress,
        'fail_idx': fail_idx,
        'failure_strain': failure_strain,
    }
