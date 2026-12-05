"""RetinaVision-X demo.  Run from the repo root:  streamlit run app/streamlit_app.py

The image-quality check is REAL (it runs on your image). The disease predictions
are SIMULATED (no trained model yet) so the uncertainty -> conformal -> triage
pipeline can be demonstrated. Replace `simulate_ensemble` with real model
inference once the ensemble is trained.
"""
import os
import sys

import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.conformal.split import SplitConformal
from src.conformal.triage import triage
from src.quality.gate import assess_quality
from src.report.generator import generate_report
from src.uncertainty.calibration import softmax
from src.uncertainty.decompose import decompose

CLASSES = ["Normal", "DR", "Glaucoma", "PDR"]
URGENT = ["PDR", "Glaucoma"]
M = 5  # ensemble size

SCENARIOS = {
    "Clear normal retina": "normal",
    "Clear mild diabetic retinopathy": "dr",
    "Clear proliferative DR (sight-threatening)": "pdr",
    "Noisy / ambiguous evidence (data problem)": "noisy",
    "Unfamiliar pattern (ensemble members disagree)": "unfamiliar",
}


def simulate_ensemble(scenario, rng):
    """Return (M, 1, C) simulated softmax outputs for the chosen scenario."""
    C = len(CLASSES)
    logits = np.zeros((M, 1, C))
    if scenario in ("normal", "dr", "pdr"):
        k = {"normal": 0, "dr": 1, "pdr": 3}[scenario]
        logits[:, 0, k] = 5.0
    elif scenario == "noisy":
        logits[:, 0, :] = np.array([1.0, 0.8, 0.7, 0.9])
    elif scenario == "unfamiliar":
        for m in range(M):
            logits[m, 0, m % C] = 5.0
    logits += rng.normal(0, 0.3, logits.shape)
    return softmax(logits)


@st.cache_resource
def make_conformal():
    """Calibrate on synthetic data (demo only). Real use: a held-out real split."""
    rng = np.random.default_rng(0)
    n, C = 4000, len(CLASSES)
    y = rng.integers(0, C, n)
    z = rng.normal(0, 1.0, (n, C))
    z[np.arange(n), y] += 5.0
    probs = softmax(z)
    alpha_pc = {CLASSES.index(c): 0.02 for c in URGENT}
    return SplitConformal(alpha=0.10, class_conditional=True,
                          alpha_per_class=alpha_pc).fit(probs, y)


def sample_image(kind):
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:256, :256]
    circle = (yy - 128) ** 2 + (xx - 128) ** 2 < 120 ** 2
    img = np.zeros((256, 256, 3))
    base = np.array([150.0, 70.0, 40.0])
    if kind == "sharp":
        img[circle] = base + rng.normal(0, 25, (circle.sum(), 3))
    else:
        img[circle] = base
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- UI
st.set_page_config(page_title="RetinaVision-X", page_icon="👁️", layout="wide")
st.title("RetinaVision-X: quality-aware retinal screening")
st.warning("DEMO MODE: the image-quality check is real, but disease predictions are "
           "**simulated** because no model has been trained yet. Not for clinical use.")

with st.sidebar:
    st.header("Controls")
    source = st.radio("Image source", ["Sample: sharp", "Sample: blurry", "Upload my own"])
    scenario_name = st.selectbox("Simulated model scenario", list(SCENARIOS))
    seed = st.number_input("Random seed", 0, 9999, 0)
    st.caption("Thresholds: aleatoric 0.35, epistemic 0.15, conformal alpha 0.10 "
               "(0.02 for urgent classes).")

img = None
if source == "Upload my own":
    f = st.file_uploader("Upload a fundus image", type=["png", "jpg", "jpeg"])
    if f:
        img = np.array(Image.open(f).convert("RGB"))
else:
    img = sample_image("sharp" if source.endswith("sharp") else "blurry")

if img is None:
    st.info("Upload an image or choose a sample in the sidebar.")
    st.stop()

q = assess_quality(img)
rng = np.random.default_rng(int(seed))
probs_m = simulate_ensemble(SCENARIOS[scenario_name], rng)
u = decompose(probs_m)
mean_p = u["mean_probs"][0]
aleatoric, epistemic = float(u["aleatoric"][0]), float(u["epistemic"][0])
pred_set = make_conformal().predict_sets(u["mean_probs"])[0]
tier, reason = triage(q.passed, aleatoric, epistemic, pred_set, CLASSES, URGENT, "Normal")

left, right = st.columns([1, 1])
with left:
    st.subheader("1. Image + quality gate (real)")
    st.image(img, width=360)
    st.write("**Quality:**", "PASS ✅" if q.passed else "FAIL ❌", q.reasons or "")
    st.caption(f"sharpness {q.sharpness:.1f} | brightness {q.brightness:.0f} | "
               f"field of view {q.fov_ratio:.2f}")
with right:
    st.subheader("2. Uncertainty (simulated ensemble)")
    c1, c2 = st.columns(2)
    c1.metric("Aleatoric (data noise)", f"{aleatoric:.2f}")
    c2.metric("Epistemic (model disagreement)", f"{epistemic:.2f}")
    st.bar_chart({c: float(p) for c, p in zip(CLASSES, mean_p)})
    st.write("**Conformal prediction set:**",
             "{" + ", ".join(c for c, f in zip(CLASSES, pred_set) if f) + "}")

st.subheader("3. Recommended action")
msg = f"**{tier.value}**: {reason}"
{"Urgent referral": st.error, "Routine referral": st.warning,
 "Re-capture image": st.info, "Rescreen in 12 months": st.success}[tier.value](msg)

st.subheader("4. Auto-generated report")
st.code(generate_report(tier, reason, q, mean_p, CLASSES, aleatoric, epistemic, pred_set))
