"""
app.py - Streamlit front-end for the Stress-Strain Curve Analyser.

Wraps the same pipeline as main.py (load -> smooth -> trim -> extract
parameters -> classify) but renders results in the browser instead of
writing PNG/JSON files.

Run locally:
    streamlit run app.py
"""

import os
import tempfile

import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import (
    load_stress_strain,
    load_load_displacement,
    list_sample_datasets,
)
from src.curve_fitting import extract_all_parameters
from src.classifier import BrittleDuctileClassifier
from src.plotter import plot_stress_strain, plot_energy_diagram
from src.utils import smooth_curve, trim_post_fracture

MAX_UPLOAD_BYTES = 5_000_000  # generous for a stress-strain CSV; guards the free-tier RAM
MAX_UPLOAD_ROWS = 200_000  # a curve has a few thousand points; cap pathological files
ALLOWED_EXT = {".csv", ".txt", ".xlsx"}

st.set_page_config(page_title="Stress-Strain Curve Analyser", page_icon="📈", layout="wide")

st.title("Stress-Strain Curve Analyser")
st.caption(
    "Elastic modulus, yield point, peak strength and a rule-based "
    "brittle / semi-brittle / ductile classifier, calibrated against "
    "published geomechanics datasets."
)

# --------------------------------------------------------------------------- #
# Sidebar: pick an input                                                      #
# --------------------------------------------------------------------------- #
samples = list_sample_datasets()

with st.sidebar:
    st.header("Input")
    source = st.radio("Data source", ["Bundled sample", "Upload CSV / XLSX"])

    mode = st.radio(
        "Data type",
        ["Stress-strain", "Load-displacement"],
        help="Load-displacement data is converted to stress-strain using the "
        "specimen geometry below.",
    )
    area = gauge = None
    if mode == "Load-displacement":
        area = st.number_input("Cross-section area (mm²)", min_value=0.01, value=707.0)
        gauge = st.number_input("Gauge length (mm)", min_value=0.01, value=100.0)

    smooth = st.checkbox("Pre-smooth curve", value=True)

    uploaded = None
    sample_key = None
    if source == "Bundled sample":
        sample_key = st.selectbox("Sample", sorted(samples))
        label = sample_key.replace("_", " ").title() if sample_key else "Sample"
    else:
        uploaded = st.file_uploader("File", type=["csv", "txt", "xlsx"])
        label = st.text_input("Label", value="My sample")

is_ld = mode == "Load-displacement"


def _read(src):
    """src is a filepath; return (strain, stress)."""
    if is_ld:
        return load_load_displacement(src, area, gauge)
    return load_stress_strain(src)


def _read_upload(file):
    """The loaders key off the path extension, so stage the upload on disk."""
    ext = os.path.splitext(os.path.basename(file.name))[1].lower()
    if ext not in ALLOWED_EXT:
        raise ValueError(f"Unsupported file type: {ext or '(none)'}")
    tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    try:
        tmp.write(file.getvalue())
        tmp.close()
        return _read(tmp.name)
    finally:
        os.unlink(tmp.name)


# --------------------------------------------------------------------------- #
# Run                                                                         #
# --------------------------------------------------------------------------- #
if source == "Bundled sample" and not samples:
    st.error("No bundled sample datasets found.")
    st.stop()

if source == "Upload CSV / XLSX":
    if uploaded is None:
        st.info("Upload a CSV/XLSX with `strain,stress` columns (or `load,displacement` in load-displacement mode).")
        st.stop()
    if uploaded.size > MAX_UPLOAD_BYTES:
        st.error(f"File is too large (limit {MAX_UPLOAD_BYTES // 1_000_000} MB).")
        st.stop()

try:
    if source == "Bundled sample":
        strain, stress = _read(samples[sample_key])
    else:
        strain, stress = _read_upload(uploaded)
except Exception as exc:  # noqa: BLE001 - surface any loader error to the user
    st.error(f"Could not read the data: {exc}")
    st.stop()

if len(strain) > MAX_UPLOAD_ROWS:
    st.error(f"Too many rows ({len(strain):,}); limit is {MAX_UPLOAD_ROWS:,}.")
    st.stop()

try:
    if smooth:
        stress = smooth_curve(stress, window=5)
    strain, stress = trim_post_fracture(strain, stress)
    params = extract_all_parameters(strain, stress)
    classification = BrittleDuctileClassifier().classify(strain, stress, params)
except Exception as exc:  # noqa: BLE001 - degenerate curves can break the fitters
    st.error(f"Could not analyse this curve: {exc}")
    st.stop()

regime = classification["regime"]
st.subheader(f"{label}: {regime.upper()}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Elastic modulus", f"{params['elastic_modulus_MPa'] / 1000:.2f} GPa")
c2.metric("Peak strength", f"{params['peak_stress_MPa']:.1f} MPa")
c3.metric("Failure strain", f"{params['failure_strain'] * 100:.2f} %")
c4.metric("Fracture energy", f"{classification['energy_to_fracture_MPa']:.2f} MPa")

left, right = st.columns(2)
with left:
    st.pyplot(plot_stress_strain(strain, stress, params, classification, label=label))
with right:
    st.pyplot(plot_energy_diagram(strain, stress, params, classification, label=label))

with st.expander("All extracted parameters"):
    rows = {**params, **classification}
    flat = {k: v for k, v in rows.items() if not isinstance(v, (dict, list, np.ndarray))}
    st.dataframe(
        pd.DataFrame({"parameter": list(flat), "value": list(flat.values())}),
        use_container_width=True,
        hide_index=True,
    )
    if isinstance(classification.get("feature_breakdown"), dict):
        st.json(classification["feature_breakdown"])
