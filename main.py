#!/usr/bin/env python3
"""
Stress-Strain Curve Analyser – command-line entry point.

Usage examples:
  # Analyse a single file (stress-strain CSV)
  python main.py --input data/limestone_sample.csv --label Limestone

  # Analyse all sample datasets and produce plots + JSON results
  python main.py --all-samples

  # Analyse a load-displacement file (specify specimen geometry)
  python main.py --input mydata.csv --mode ld --area 707 --gauge 100 --label MyRock
"""

import argparse
import os
import sys

import numpy as np

from src.data_loader   import load_stress_strain, load_load_displacement, list_sample_datasets
from src.curve_fitting import extract_all_parameters
from src.classifier    import BrittleDuctileClassifier
from src.plotter       import plot_stress_strain, plot_energy_diagram, plot_regime_boundary_map
from src.utils         import smooth_curve, trim_post_fracture, print_results_table, save_results_json


def analyse_file(filepath, label, mode='ss', area=None, gauge=None,
                 output_dir='results', smooth=True):
    """Full analysis pipeline for one input file."""
    print(f"\n[*] Analysing: {label}")

    if mode == 'ld':
        if area is None or gauge is None:
            raise ValueError("--area and --gauge required for load-displacement mode.")
        strain, stress = load_load_displacement(filepath, area, gauge)
    else:
        strain, stress = load_stress_strain(filepath)

    if smooth:
        stress = smooth_curve(stress, window=5)

    strain, stress = trim_post_fracture(strain, stress)

    params         = extract_all_parameters(strain, stress)
    classifier     = BrittleDuctileClassifier()
    classification = classifier.classify(strain, stress, params)

    print_results_table(params, classification, label)

    # Save figures
    safe = label.replace(' ', '_')
    plot_stress_strain(
        strain, stress, params, classification, label=label,
        save_path=os.path.join(output_dir, f"{safe}_stress_strain.png")
    )
    plot_energy_diagram(
        strain, stress, params, classification, label=label,
        save_path=os.path.join(output_dir, f"{safe}_energy.png")
    )

    # Save JSON
    json_path = save_results_json(params, classification, label, output_dir)
    print(f"  Results saved to {json_path}")

    return {
        'label':                  label,
        'failure_strain':         params['failure_strain'],
        'softening_gradient_MPa': classification['softening_gradient_MPa'],
        'energy_to_fracture_MPa': classification['energy_to_fracture_MPa'],
        'regime':                 classification['regime'],
    }


def main():
    parser = argparse.ArgumentParser(description='Stress-Strain Curve Analyser')
    parser.add_argument('--input',        help='Path to input CSV/XLSX file')
    parser.add_argument('--label',        default='Sample', help='Sample label for plots')
    parser.add_argument('--mode',         default='ss', choices=['ss', 'ld'],
                        help='ss = stress-strain, ld = load-displacement')
    parser.add_argument('--area',         type=float, help='Cross-section area (mm^2), for ld mode')
    parser.add_argument('--gauge',        type=float, help='Gauge length (mm), for ld mode')
    parser.add_argument('--output-dir',   default='results', help='Output directory for figures and JSON')
    parser.add_argument('--no-smooth',    action='store_true', help='Disable pre-processing smoothing')
    parser.add_argument('--all-samples',  action='store_true',
                        help='Analyse all bundled sample datasets')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    smooth = not args.no_smooth

    if args.all_samples:
        datasets = list_sample_datasets()
        if not datasets:
            print("No sample CSVs found in data/. Run: python data/generate_samples.py")
            sys.exit(1)
        all_results = []
        for label, path in sorted(datasets.items()):
            r = analyse_file(path, label.replace('_', ' ').title(),
                             output_dir=args.output_dir, smooth=smooth)
            all_results.append(r)

        if len(all_results) > 1:
            map_path = os.path.join(args.output_dir, 'regime_boundary_map.png')
            plot_regime_boundary_map(all_results, save_path=map_path)
            print(f"\n  Regime boundary map saved to {map_path}")

    elif args.input:
        analyse_file(args.input, args.label, mode=args.mode,
                     area=args.area, gauge=args.gauge,
                     output_dir=args.output_dir, smooth=smooth)
    else:
        parser.print_help()
        sys.exit(0)


if __name__ == '__main__':
    main()
