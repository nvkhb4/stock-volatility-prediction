"""Save the explanation evaluation (notebook 05) as files a reader can open.

Run from the repo root:   python src/explanation_eval.py

Writes
  experiments/explanation_eval.csv        one row per evaluated test observation (30 rows),
                                          with a `case` column marking the three case studies
  experiments/explanation_seed_check.csv  LIME run for 5 seeds on one observation
  experiments/explanation_eval.json       the summary numbers quoted in the report

It applies notebook 05's rules (same 30 rows: seed 42; same case rules; same seed-check row)
through the app's own code (src/explain.py), so it also shows the app reproduces the notebook.
Nothing is trained.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.artifacts import load_all          # noqa: E402
from src.explain import explain_row          # noqa: E402

EXP = ROOT / "experiments"
EVAL_SEED, N_ROWS, SEEDS = 42, 30, [0, 1, 2, 3, 4]


def main():
    warnings.filterwarnings("ignore")
    bundle = load_all()
    feats = bundle["features"]
    data = pd.read_parquet(ROOT / "data" / "processed" / "modelling_features.parquet")
    test = data[data["split"] == "test"]
    sample = test.sample(N_ROWS, random_state=EVAL_SEED)

    rows = []
    for _, r in sample.iterrows():
        e = explain_row(bundle, r[feats].to_dict())
        ag, sv, w = e["agreement"], e["shap_values"], e["lime_weights"]
        rho = pd.Series(np.abs(sv)).corr(pd.Series(np.abs(w)), method="spearman")
        rows.append({
            "symbol": r["symbol"], "date": r["date"].date(), "y_high": int(r["y_high"]),
            "p_high": e["p_high"], "flagged_high": bool(e["flagged_high"]),
            "shap_recon_err": e["shap_abs_error"],
            "lime_r2": e["lime_r2"], "lime_pred": e["lime_prediction"],
            "lime_gap": abs(e["lime_prediction"] - e["p_high"]),
            "top3_overlap": ag["overlap"], "sign_agree": ag["sign_agreement"], "rank_corr": rho,
            "shap_top3": " | ".join(ag["top_shap"]), "lime_top3": " | ".join(ag["top_lime"]),
        })
    ev = pd.DataFrame(rows)

    # three cases, chosen by the same rule as notebook 05
    strong = ev[ev["top3_overlap"] == ev["top3_overlap"].max()]
    c1 = strong["lime_r2"].idxmax()
    c2 = ev["lime_r2"].idxmin()
    rest = ev.drop(index=[c1, c2])
    low = rest[rest["top3_overlap"] == rest["top3_overlap"].min()]
    c3 = low["rank_corr"].idxmin()
    ev["case"] = ""
    ev.loc[c1, "case"] = "1 high fidelity + agreement"
    ev.loc[c2, "case"] = "2 lowest LIME fidelity"
    ev.loc[c3, "case"] = "3 lowest agreement"

    # seed stability on the row with the median LIME R^2
    seed_idx = (ev["lime_r2"] - ev["lime_r2"].median()).abs().idxmin()
    x = sample.iloc[seed_idx]
    runs = [explain_row(bundle, x[feats].to_dict(), lime_seed=s) for s in SEEDS]
    W = np.array([r["lime_weights"] for r in runs])
    tops = [set(np.argsort(-np.abs(w))[:3]) for w in W]
    jac = [len(tops[a] & tops[b]) / len(tops[a] | tops[b]) for a in range(5) for b in range(a + 1, 5)]
    seed_df = pd.DataFrame({
        "seed": SEEDS, "symbol": x["symbol"], "date": x["date"].date(),
        "lime_r2": [r["lime_r2"] for r in runs],
        "top3": [" | ".join(feats[j] for j in np.argsort(-np.abs(w))[:3]) for w in W]})
    spread = pd.DataFrame({"mean_weight": W.mean(0), "std_weight": W.std(0)}, index=feats)

    ev.to_csv(EXP / "explanation_eval.csv", index=False)
    seed_df.to_csv(EXP / "explanation_seed_check.csv", index=False)
    cols = ["lime_r2", "lime_gap", "shap_recon_err", "top3_overlap", "sign_agree", "rank_corr"]
    summary = {
        "n_rows": N_ROWS, "eval_seed": EVAL_SEED, "scale": "probability of high volatility",
        "metrics": {c: {"mean": float(ev[c].mean()), "min": float(ev[c].min()), "max": float(ev[c].max())}
                    for c in cols},
        "top3_overlap_counts": {str(k): int(v) for k, v in ev["top3_overlap"].round(2).value_counts().sort_index().items()},
        "cases": {ev.loc[i, "case"]: f"{ev.loc[i, 'symbol']} {ev.loc[i, 'date']}" for i in (c1, c2, c3)},
        "seed_check": {"row": f"{x['symbol']} {x['date'].date()}", "seeds": SEEDS,
                       "runs_with_identical_top3": int(sum(t == tops[0] for t in tops)),
                       "mean_pairwise_jaccard": float(np.mean(jac)),
                       "max_weight_std": float(spread["std_weight"].max())},
    }
    (EXP / "explanation_eval.json").write_text(json.dumps(summary, indent=2))

    print(ev[cols].agg(["mean", "min", "max"]).round(3).to_string())
    print("overlap counts:", summary["top3_overlap_counts"])
    print("cases:", summary["cases"])
    print("seed check:", summary["seed_check"])


if __name__ == "__main__":
    main()
