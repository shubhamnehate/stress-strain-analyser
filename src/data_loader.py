import os
import numpy as np
import pandas as pd


SUPPORTED_EXTENSIONS = ['.csv', '.txt', '.xlsx']


def load_stress_strain(filepath):
    """
    Load pre-computed stress (MPa) and strain (dimensionless) columns from file.
    Expected columns: 'strain', 'stress'
    """
    ext = os.path.splitext(filepath)[1].lower()
    if ext == '.xlsx':
        df = pd.read_excel(filepath)
    elif ext in ('.csv', '.txt'):
        df = pd.read_csv(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    df.columns = [c.strip().lower() for c in df.columns]

    required = {'strain', 'stress'}
    if not required.issubset(df.columns):
        raise KeyError(
            f"File must contain columns {required}. Found: {list(df.columns)}"
        )

    strain = df['strain'].values.astype(float)
    stress = df['stress'].values.astype(float)

    # Basic sanity checks
    if np.any(strain < 0):
        raise ValueError("Negative strain values found – check input data.")
    if len(strain) < 10:
        raise ValueError("Too few data points (need at least 10).")

    return strain, stress


def load_load_displacement(filepath, cross_section_area_mm2, gauge_length_mm):
    """
    Load raw load (N) / displacement (mm) data and convert to stress/strain.

    Parameters
    ----------
    filepath : str
    cross_section_area_mm2 : float  – specimen cross-sectional area in mm^2
    gauge_length_mm : float          – gauge length in mm

    Returns
    -------
    strain : np.ndarray  (dimensionless)
    stress : np.ndarray  (MPa)
    """
    ext = os.path.splitext(filepath)[1].lower()
    if ext == '.xlsx':
        df = pd.read_excel(filepath)
    else:
        df = pd.read_csv(filepath)

    df.columns = [c.strip().lower() for c in df.columns]

    col_map = {}
    for col in df.columns:
        if 'load' in col or 'force' in col:
            col_map['load'] = col
        if 'displ' in col or 'disp' in col or 'deform' in col:
            col_map['disp'] = col

    if 'load' not in col_map or 'disp' not in col_map:
        raise KeyError(
            "Could not identify load/displacement columns. "
            f"Available: {list(df.columns)}"
        )

    load = df[col_map['load']].values.astype(float)
    disp = df[col_map['disp']].values.astype(float)

    stress = load / cross_section_area_mm2        # MPa
    strain = disp / gauge_length_mm                # dimensionless

    return strain, stress


def list_sample_datasets():
    """Return paths to bundled sample CSV files."""
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    data_dir = os.path.abspath(data_dir)
    return {
        os.path.splitext(f)[0]: os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.endswith('.csv')
    }
