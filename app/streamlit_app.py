"""Explainable PSX volatility app.

Predicts whether a stock's realised volatility over the next 21 trading days will be HIGH,
and explains the prediction with SHAP and LIME. It only LOADS saved artifacts; it never trains.

Run from the repo root:   streamlit run app/streamlit_app.py
"""
import hashlib
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.artifacts import load_all, load_samples  # noqa: E402
from src.explain import explain_row, validate_inputs  # noqa: E402

st.set_page_config(page_title="PSX volatility explainer", page_icon="📈", layout="wide")

UP, DOWN = "#c2410c", "#1d4ed8"      # bar colours; direction is also clear from the bar side


# --------------------------------------------------------------------------- loading
def code_version() -> str:
    """Changes whenever the loading code or the artifacts change.

    Used as the cache key below, so after a redeploy the app never keeps serving an old
    model or explainer from the cache (Streamlit keys the cache on the function's own
    source only, not on the modules and files it uses).
    """
    h = hashlib.sha256()
    for p in (ROOT / "src" / "artifacts.py", ROOT / "src" / "explain.py",
              ROOT / "artifacts" / "metadata.json", ROOT / "artifacts" / "feature_schema.json"):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


@st.cache_resource(show_spinner="Loading the model and explainers...")
def get_bundle(version: str):
    return load_all()


@st.cache_data
def get_samples():
    return load_samples()


bundle, samples = get_bundle(code_version()), get_samples()
schema, meta = bundle["schema"], bundle["metadata"]
FEATS, INFO = schema["feature_order"], schema["features"]


def fmt(v: float) -> str:
    return f"{v:.3g}"


def step_for(f: str) -> float:
    span = max(INFO[f]["train_p99"] - INFO[f]["train_p1"], 1e-9)
    return float(10 ** math.floor(math.log10(span / 50)))


# --------------------------------------------------------------------------- header
st.title("Will this stock's volatility be high over the next 21 trading days?")
st.caption(
    f"Pakistan Stock Exchange, prices as of {meta['data']['prices_as_of']} (frozen snapshot, no live data). "
    "**Educational project, not investment advice.**")

with st.expander("About the model and the question", expanded=False):
    tm = meta["test_metrics"]
    st.markdown(
        f"""
**The question.** For one stock on one day, will its *realised volatility* (the spread of its daily
returns) over the next 21 trading days be **high**? "High" means above
**{meta['label_threshold']:.4f}**, the 67th percentile of volatility in the training years, so about
one stock-period in three counts as high in the training data.

**The model.** {meta['model'].upper()} (a gradient-boosted tree model, a "black box") using
{len(FEATS)} features known at the close of the day. It says "high" when its probability is at least
**{meta['cutoff']:.2f}**, a cutoff picked on validation data to balance catching high-volatility cases
against false alarms.

**How good is it?** On held-out test data (July 2024 to October 2026), ROC-AUC {tm['roc_auc']:.3f}
and PR-AUC {tm['pr_auc']:.3f}, against a test base rate of {tm['base_rate']:.1%} high.
That is useful but modest: a simple rule that assumes volatility stays at its recent level does almost as well.
Volatility is persistent, so most of the signal comes from the stock's own recent volatility.
"""
    )

# --------------------------------------------------------------------------- inputs
st.header("1. Choose an observation")

mode = st.radio(
    "Start from",
    ["A stock and date from the bundled test sample", "Typical values (training medians)"],
    horizontal=True)

recorded = None          # the real outcome, known only for sample rows
if mode.startswith("A stock"):
    symbols = sorted(samples["symbol"].unique())
    c1, c2 = st.columns(2)
    sym = c1.selectbox("Stock", symbols, index=symbols.index("OGDC") if "OGDC" in symbols else 0)
    dates = sorted(samples.loc[samples["symbol"] == sym, "date"])
    date = c2.selectbox("Date", dates, index=len(dates) // 2)
    row = samples[(samples["symbol"] == sym) & (samples["date"] == date)].iloc[0]
    defaults = {f: float(row[f]) for f in FEATS}
    source_id, source_label = f"s|{sym}|{date}", f"{sym} on {date}"
    recorded = int(row["y_high"])
else:
    defaults = {f: float(INFO[f]["train_median"]) for f in FEATS}
    source_id, source_label = "median", "typical values"

st.markdown(
    "**2. Check or edit the inputs.** They are pre-filled; change any of them to explore "
    "\"what if\". Inputs are validated before the model runs.")

with st.form("inputs"):
    values = {}
    for group in schema["groups"]:
        with st.expander(group, expanded=(group == "Own volatility")):
            cols = st.columns(2)
            for k, f in enumerate([g for g in FEATS if INFO[g]["group"] == group]):
                info = INFO[f]
                values[f] = cols[k % 2].number_input(
                    info["label"], value=defaults[f],
                    min_value=None if info["hard_min"] is None else float(info["hard_min"]),
                    max_value=None if info["hard_max"] is None else float(info["hard_max"]),
                    step=step_for(f), format="%.6f", key=f"{source_id}|{f}",
                    help=f"{info['description']} Typical range in the training data: "
                         f"{fmt(info['train_p1'])} to {fmt(info['train_p99'])}.")
    submitted = st.form_submit_button("Predict and explain", type="primary")

if submitted:
    errors, warns = validate_inputs(values, schema)
    if errors:
        st.session_state.pop("result", None)
        st.error("Please fix these inputs:\n\n" + "\n".join(f"- {e}" for e in errors))
    else:
        with st.spinner("Computing the prediction and both explanations..."):
            result = explain_row(bundle, values)
        same_as_record = recorded is not None and all(
            abs(values[f] - defaults[f]) < 5e-7 + 1e-6 * abs(defaults[f]) for f in FEATS)
        st.session_state["result"] = {
            "res": result, "warnings": warns, "source": source_label,
            "recorded": recorded if same_as_record else None}

# --------------------------------------------------------------------------- results
state = st.session_state.get("result")
if state is None:
    st.info("Press **Predict and explain** to see the prediction and its explanations.")
    st.stop()

res, warns = state["res"], state["warnings"]
labels = [f"{INFO[f]['label']} = {fmt(res['x'][f])}" for f in FEATS]
sv, lw = res["shap_values"], res["lime_weights"]
agr = res["agreement"]

st.divider()
st.header(f"Result for {state['source']}")

for w in warns:
    st.warning(w)

# ---- 1) prediction ---------------------------------------------------------
m1, m2, m3 = st.columns(3)
m1.metric("Probability of HIGH volatility", f"{res['p_high']:.1%}")
m2.metric("Probability of NOT high", f"{res['p_calm']:.1%}")
m3.metric("Alert cutoff", f"{res['cutoff']:.1%}")
if res["flagged_high"]:
    st.error(f"**Verdict: HIGH volatility expected.** The probability is at or above the {res['cutoff']:.0%} cutoff.")
else:
    st.success(f"**Verdict: not flagged as high.** The probability is below the {res['cutoff']:.0%} cutoff.")
if state["recorded"] is not None:
    st.caption("What actually happened over the following 21 trading days: "
               + ("**high volatility**." if state["recorded"] == 1 else "**not high**."))
else:
    st.caption("Outcome not known: these are hand-edited or typical values, not a recorded stock-day.")

# ---- 2) plain-language reasons ----------------------------------------------
st.subheader("In plain language")
order = np.argsort(-np.abs(sv))[:3]
reasons = []
for i in order:
    pts = sv[i] * 100
    reasons.append(
        f"- **{INFO[FEATS[i]]['label']}** is {fmt(res['x'][FEATS[i]])}, which "
        f"{'raises' if pts > 0 else 'lowers'} the chance of high volatility by about {abs(pts):.1f} percentage points.")
st.markdown(
    f"The model puts the chance of high volatility at **{res['p_high']:.0%}**. "
    f"For a typical stock-day it would say about {res['shap_baseline']:.0%}. "
    "The three inputs that moved it most (from SHAP):\n\n" + "\n".join(reasons))
st.caption("These describe what the model relies on. They are not proof of what causes volatility.")

# ---- 3) charts ---------------------------------------------------------------
st.subheader("Why: SHAP and LIME")


def contribution_chart(vals, title, xlabel, top=10):
    idx = np.argsort(-np.abs(vals))[:top][::-1]
    pts = vals[idx] * 100
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.barh([labels[i] for i in idx], pts, color=[UP if v > 0 else DOWN for v in pts])
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, fontsize=9)
    ax.tick_params(labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


c1, c2 = st.columns(2)
with c1:
    fig = contribution_chart(sv, "SHAP", "Effect on P(high volatility), percentage points")
    st.pyplot(fig)
    plt.close(fig)
with c2:
    fig = contribution_chart(lw, "LIME", "Local weight on P(high volatility), percentage points")
    st.pyplot(fig)
    plt.close(fig)
st.caption("Top 10 of 19 inputs by size. Bars to the right push the probability of high volatility up "
           "(orange); bars to the left push it down (blue).")

# ---- 4) diagnostics -----------------------------------------------------------
st.subheader("Diagnostics")
st.markdown(
    f"**Scale:** every number here is on the **probability** scale: the model's predicted "
    f"probability of high volatility (`predict_proba`). SHAP and LIME explain this same output, "
    "and each maps back to the {0} original inputs.".format(len(FEATS)))
d1, d2 = st.columns(2)
with d1:
    st.markdown("**LIME (local surrogate)**")
    st.metric("Local weighted fidelity (R²)", f"{res['lime_r2']:.3f}")
    st.write(f"Surrogate model's prediction: **{res['lime_prediction']:.4f}**")
    st.write(f"Black-box model's prediction: **{res['blackbox_prediction']:.4f}**")
    if res["lime_r2"] < 0.5:
        st.caption("Low R² means the simple local model only roughly mimics the real model here. "
                   "Treat LIME's weights as a rough guide; SHAP is exact for this model.")
with d2:
    st.markdown("**SHAP (exact for tree models)**")
    st.write(f"Baseline (expected value): **{res['shap_baseline']:.4f}**")
    st.write(f"Reconstructed output (baseline + sum of SHAP values): **{res['shap_reconstruction']:.4f}**")
    st.write(f"Model's predicted probability: **{res['p_high']:.4f}**")
    st.write(f"Absolute reconstruction error: **{res['shap_abs_error']:.2e}**")

# ---- 5) agreement ------------------------------------------------------------
st.subheader("Do SHAP and LIME agree?")
a1, a2, a3 = st.columns(3)
a1.metric("Top-3 agreement", f"{agr['overlap']:.2f}", help="Features in both top-3 lists, divided by 3.")
a2.metric("Shared features", f"{agr['n_shared']} of 3")
a3.metric("Direction agreement", "n/a" if agr["sign_agreement"] is None else f"{agr['sign_agreement']:.0%}",
          help="Among shared top-3 features, how many push the same way in both methods.")
st.write("SHAP top 3: " + ", ".join(INFO[f]["label"] for f in agr["top_shap"]))
st.write("LIME top 3: " + ", ".join(INFO[f]["label"] for f in agr["top_lime"]))
st.caption("Several volatility measures are highly correlated (for example 21-day volatility and "
           "high-low volatility), so the two methods can split credit between them differently.")

# ---- 6) limitations -----------------------------------------------------------
st.subheader("Limitations")
st.markdown(
    """
- **Not investment advice.** This is a classroom model with modest accuracy.
- **Explanations describe the model, not the market.** A feature that "raises" the probability is one the
  model leans on; it does not mean it causes volatility.
- **Correlated inputs share credit.** The same effect can show up under different names in SHAP and LIME.
- **LIME is an approximation.** Check its R². SHAP is exact for this model but depends on the background
  sample used as the "typical" reference.
- **Data limits.** Prices are a frozen snapshot to 30 Nov 2026 covering currently listed companies only
  (survivorship bias); cash dividends are not adjusted; small (about 10%) bonus issues may be missed.
- **Unusual inputs.** Values far outside the training range get a warning; the model is then extrapolating.
""")
st.caption(f"Model: {meta['model']} | artifacts built {meta['created_utc'][:10]} | "
           f"data hash {meta['data']['modelling_features_sha256'][:10]} | LIME: {bundle['lime_source']}")
