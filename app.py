"""Interactive demo: streamlit run app.py"""
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from ccp.data import SCMConfig, generate  # noqa: E402
from ccp.metrics import _corr, intervention_target_accuracy, mcc, r2_linear  # noqa: E402
from ccp.models import MODELS  # noqa: E402

SETTINGS = {
    "default (assumptions hold)": {},
    "two targets per intervention": {"targets_per_intervention": 2},
    "one latent never intervened": {"skip_nodes": 1},
    "nonlinear causal mechanisms": {"nonlinear_scm": True},
    "soft interventions": {"intervention": "soft"},
    "autocorrelated noise (AR 0.9)": {"ar_coef": 0.9},
}

st.set_page_config(page_title="Causal change points", layout="wide")
st.title("Change points as interventions")
st.caption("Can a representation learner recover hidden causal variables from interventions at change points?")

with st.sidebar:
    setting = st.selectbox("Setting", list(SETTINGS))
    seed = st.number_input("Seed", 0, 99, 0)
    d = st.slider("Hidden causal variables (d)", 2, 6, 4)
    steps = st.select_slider("Training steps (neural methods)", [500, 2000, 5000, 10000], value=2000)
    models = st.multiselect("Methods", list(MODELS), default=list(MODELS))
    run = st.button("Run", type="primary")


@st.cache_data(show_spinner=False)
def get_data(setting, seed, d):
    return generate(SCMConfig(seed=seed, d=d, **SETTINGS[setting]))


@st.cache_data(show_spinner=False)
def fit(name, setting, seed, d, steps):
    data = get_data(setting, seed, d)
    kw = {"seed": seed} if name == "pca" else {"seed": seed, "steps": steps}
    t0 = time.time()
    h = MODELS[name](d, **kw).fit(data["x"], data["env"]).transform(data["x"])
    return h, time.time() - t0


data = get_data(setting, seed, d)
z, x, env = data["z"], data["x"], data["env"]

st.subheader("1. The data")
c1, c2 = st.columns([2, 1])
with c1:
    fig, ax = plt.subplots(figsize=(10, 3))
    step = max(1, len(x) // 3000)
    ax.plot(x[::step, :5], lw=0.5)
    for cp in data["change_points"]:
        ax.axvline(cp // step, color="k", ls="--", lw=0.6)
    for k, e in enumerate(data["segments"]):
        mid = (k + 0.5) * len(x) / len(data["segments"]) / step
        ax.text(mid, ax.get_ylim()[1] * 0.9, "obs" if e == 0 else f"do{data['targets'][e]}",
                ha="center", fontsize=7)
    ax.set_title("First 5 of 20 observed channels; dashed lines = change points (interventions)")
    ax.set_xticks([])
    st.pyplot(fig)
with c2:
    B = data["B"]
    st.markdown("**True causal graph** (z_i → z_j, weight)")
    edges = [f"z{i} → z{j}  ({B[j, i]:+.2f})" for j in range(d) for i in range(d) if B[j, i] != 0]
    st.code("\n".join(edges) or "no edges")

if run and models:
    st.subheader("2. How well each method recovers the hidden variables")
    rows, reps = [], {}
    for name in models:
        with st.spinner(f"Training {name}..."):
            h, sec = fit(name, setting, seed, d, steps)
        reps[name] = h
        rows.append({"method": name, "MCC": round(mcc(z, h)[0], 3), "R²": round(r2_linear(z, h), 3),
                     "target accuracy": round(intervention_target_accuracy(z, h, env, data["targets"]), 2),
                     "seconds": round(sec, 1)})
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption("MCC = 1 means each hidden variable is recovered by exactly one learned coordinate (up to scale).")

    st.subheader("3. True vs. learned variables")
    cols = st.columns(len(models))
    for col, name in zip(cols, models):
        h = reps[name]
        _, perm = mcc(z, h)
        C = np.abs(_corr(z, h[:, perm]))
        fig, ax = plt.subplots(figsize=(3.2, 3))
        im = ax.imshow(C, vmin=0, vmax=1, cmap="viridis")
        ax.set_xlabel("learned (matched)")
        ax.set_ylabel("true")
        ax.set_title(name)
        for i in range(d):
            for j in range(d):
                ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="w" if C[i, j] < 0.6 else "k")
        fig.colorbar(im, ax=ax, fraction=0.046)
        col.pyplot(fig)
    st.caption("A bright diagonal means each true variable maps to one learned coordinate.")
elif not run:
    st.info("Pick a setting and press **Run**. PCA is instant; the neural methods take a few seconds per 1,000 steps.")
