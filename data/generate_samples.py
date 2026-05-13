"""
Generate synthetic but physically realistic stress-strain datasets for
limestone (brittle), sandstone (semi-brittle), and mild steel (ductile).

Run once to create the CSV files in this directory:
    python data/generate_samples.py
"""

import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

OUTPUT_DIR = os.path.dirname(__file__)


def noisy(arr, level=0.5):
    return arr + rng.normal(0, level, size=len(arr))


# ─────────────────────────────────────────────────────────────────────────────
# Limestone – brittle
# ─────────────────────────────────────────────────────────────────────────────
def gen_limestone():
    E      = 70_000    # MPa
    UCS    = 150.0
    eps_f  = 0.0045    # ~0.45% failure strain

    n = 300
    strain = np.linspace(0, eps_f, n)

    # Linear elastic phase
    eps_yield = UCS * 0.90 / E
    stress = np.where(
        strain <= eps_yield,
        E * strain,
        UCS - (UCS / (eps_f - eps_yield)) * (strain - eps_yield)
    )
    stress = np.clip(noisy(stress, 0.8), 0, None)

    # Abrupt post-peak drop
    idx_peak = np.argmax(stress)
    stress[idx_peak:] = np.clip(
        stress[idx_peak] * np.exp(-12 * (strain[idx_peak:] - strain[idx_peak])),
        0, None
    )
    stress = np.clip(noisy(stress, 0.3), 0, None)

    df = pd.DataFrame({'strain': np.round(strain, 7),
                       'stress': np.round(stress, 4)})
    path = os.path.join(OUTPUT_DIR, 'limestone_sample.csv')
    df.to_csv(path, index=False)
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Sandstone – semi-brittle
# ─────────────────────────────────────────────────────────────────────────────
def gen_sandstone():
    E      = 20_000
    UCS    = 80.0
    eps_y  = 0.003
    eps_f  = 0.018

    n = 350
    strain = np.linspace(0, eps_f, n)

    def hardening(eps):
        """Piecewise: elastic -> slight hardening -> softening"""
        if eps <= eps_y:
            return E * eps
        elif eps <= eps_y + 0.005:
            t = (eps - eps_y) / 0.005
            return UCS * (0.9 + 0.1 * t)
        else:
            t = (eps - (eps_y + 0.005)) / (eps_f - eps_y - 0.005)
            return UCS * (1.0 - 0.65 * t)

    stress = np.array([hardening(e) for e in strain])
    stress = np.clip(noisy(stress, 0.6), 0, None)

    df = pd.DataFrame({'strain': np.round(strain, 7),
                       'stress': np.round(stress, 4)})
    path = os.path.join(OUTPUT_DIR, 'sandstone_sample.csv')
    df.to_csv(path, index=False)
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Mild steel – ductile
# ─────────────────────────────────────────────────────────────────────────────
def gen_steel():
    E     = 200_000
    sy    = 250.0      # yield stress MPa
    UTS   = 410.0
    eps_f = 0.20

    n = 500
    strain = np.linspace(0, eps_f, n)
    eps_y = sy / E

    def steel_curve(eps):
        if eps <= eps_y:
            return E * eps
        elif eps <= eps_y + 0.01:
            # Luders band plateau
            return sy + 0.0
        else:
            # Power-law strain hardening
            t = eps - (eps_y + 0.01)
            s = sy + (UTS - sy) * (t / (eps_f - eps_y - 0.01)) ** 0.25
            # Necking / softening after UTS at ~80% of eps_f
            if eps > 0.80 * eps_f:
                drop = (eps - 0.80 * eps_f) / (0.20 * eps_f)
                s = s * (1 - 0.6 * drop)
            return s

    stress = np.array([steel_curve(e) for e in strain])
    stress = np.clip(noisy(stress, 1.2), 0, None)

    df = pd.DataFrame({'strain': np.round(strain, 7),
                       'stress': np.round(stress, 4)})
    path = os.path.join(OUTPUT_DIR, 'steel_sample.csv')
    df.to_csv(path, index=False)
    print(f"  Saved: {path}")


if __name__ == '__main__':
    print("Generating sample datasets...")
    gen_limestone()
    gen_sandstone()
    gen_steel()
    print("Done.")
