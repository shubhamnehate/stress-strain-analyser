import os
import json
import numpy as np


def smooth_curve(stress, window=5):
    """Simple moving-average smoother to reduce noise before fitting."""
    if window < 2:
        return stress
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(stress, pad, mode='edge')
    smoothed = np.convolve(padded, kernel, mode='valid')
    return smoothed[:len(stress)]


def trim_post_fracture(strain, stress, drop_threshold=0.85):
    """
    Remove data points well beyond fracture (stress oscillation / noise tail).
    Keeps everything up to the first time post-peak stress drops below
    `drop_threshold` * peak stress.
    """
    peak_idx = int(np.argmax(stress))
    peak_s   = stress[peak_idx]
    post     = stress[peak_idx:]
    below    = np.where(post < drop_threshold * peak_s)[0]
    if len(below) == 0:
        return strain, stress
    cut = peak_idx + int(below[0]) + 1
    return strain[:cut], stress[:cut]


def print_results_table(params, classification, label=''):
    width = 52
    sep = '─' * width
    print(sep)
    title = f"  Results: {label}" if label else "  Results"
    print(title)
    print(sep)
    print(f"  Elastic modulus     : {params['elastic_modulus_MPa'] / 1000:.2f} GPa")
    print(f"  Yield stress        : {params['yield_stress_MPa']:.1f} MPa "
          f"(strain = {params['yield_strain'] * 100:.3f} %)")
    print(f"  Peak strength (UCS) : {params['peak_stress_MPa']:.1f} MPa")
    print(f"  Failure strain      : {params['failure_strain'] * 100:.3f} %")
    print(sep)
    print(f"  Failure regime      : {classification['regime'].upper()}")
    print(f"  Brittle score       : {classification['brittle_score']}/6")
    bd = classification['feature_breakdown']
    print(f"    Strain score      : {bd['strain_score']}")
    print(f"    Gradient score    : {bd['gradient_score']}")
    print(f"    Energy score      : {bd['energy_score']}")
    print(f"  Softening gradient  : {classification['softening_gradient_MPa']:.1f} MPa")
    print(f"  Fracture energy     : {classification['energy_to_fracture_MPa']:.2f} MPa")
    print(f"  Elastic/total W     : {classification['energy_ratio']:.3f}")
    print(sep)


def save_results_json(params, classification, label, output_dir='results'):
    os.makedirs(output_dir, exist_ok=True)
    safe_label = label.replace(' ', '_').replace('/', '-')
    path = os.path.join(output_dir, f"{safe_label}_results.json")

    data = {
        'label': label,
        'parameters': {
            'elastic_modulus_MPa':  round(params['elastic_modulus_MPa'], 3),
            'yield_stress_MPa':     round(params['yield_stress_MPa'], 3),
            'yield_strain':         round(params['yield_strain'], 6),
            'peak_stress_MPa':      round(params['peak_stress_MPa'], 3),
            'failure_strain':       round(params['failure_strain'], 6),
        },
        'classification': {
            'regime':               classification['regime'],
            'brittle_score':        classification['brittle_score'],
            'softening_gradient_MPa': round(classification['softening_gradient_MPa'], 2),
            'energy_to_fracture_MPa': round(classification['energy_to_fracture_MPa'], 4),
            'energy_ratio':           round(classification['energy_ratio'], 4),
        },
    }

    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

    return path
