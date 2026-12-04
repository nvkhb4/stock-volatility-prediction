# Project plan: explainable PSX volatility prediction

**Final, 1 Dec 2026.** Only the data checks in section 2 can reopen it. Due **11 Dec 2026, 11:55 PM**. Internal deadline: 10 Dec.

Question: will a PSX stock's realised volatility over the next 21 trading days be high, i.e. above the training set's 67th percentile?

## 1. Data: what to use

The unit of prediction is one **individual stock on one date**. The KSE-100 is neither the target nor the stock list.

| Role | Source | Use |
|---|---|---|
| **Primary prices** | [shessols/psx-market-data-platform](https://github.com/shessols/psx-market-data-platform), `dataset/prices/*.parquet` | All stock features and the target |
| **Sectors** | `dataset/stocks.csv`, same repo | EDA |
| **Cross-check and event dates** | Yahoo Finance, `SYMBOL.KA` | Split/bonus events; second opinion on prices |
| **Macro** | Yahoo: `PKR=X`, `BZ=F` | USD/PKR and Brent features |
| **Market context** | Average of the eligible stocks' own returns | Three input features only |
| **Fallbacks** | Kaggle 2017–2025; Yahoo | If the primary fails section 2 |

Why this primary: its metadata states 923,077 daily rows, 683 symbols, **15 Nov 2016 to 30 Nov 2026**, collected with `psxdata` and updated daily. It is about 20 MB in 121 monthly files. Prices are **raw (unadjusted)**.

Its weakness: the author says only currently listed companies are included, so there is **survivorship bias**. Report it as a limitation. **Contents not yet verified;** section 2 is the test.

### All sources considered

| Source | What I found on 1 Dec | Decision |
|---|---|---|
| Kaggle fayaznoor10, 2017–2025 | CC BY 4.0, 840,330 rows, single CSV; described as including delisted firms | Fallback: ends 24 Oct 2025 |
| Yahoo `.KA` | Tested 14 stocks in depth (`ENGRO` failed) and 49 more for coverage. 47 of the 49 returned data to 27 Nov 2026, most from 2008. Has faults, see below | **Cross-check / fallback** |
| [Kaggle 2001–2022](https://www.kaggle.com/datasets/armanmehdikazmi/pakistan-stock-exchange-psx-data-2001-2022) | Apache 2.0, 127 MB, 613 companies, columns undocumented | Reserve |
| [Kaggle 2018–2022](https://www.kaggle.com/datasets/mirfanazam/pakistan-stock-exchange-complete) | CC BY 4.0, 314 stocks, one CSV each | Too short |
| [Kaggle 2020–26 + economics](https://www.kaggle.com/datasets/ahsanneural/pakistan-stock-exchange-complete-database-2020-26) | CC BY-SA 4.0, 76,214 rows, precomputed indicators | Avoid: the indicators would need a full leakage audit |
| [GitHub, 105 KSE-100 stocks](https://github.com/Muhammad-Wasif/PSX-Stock-Market-Dataset) | MIT, 239,461 rows, 2016–2026 | Reserve; KSE-100 members only, so survivorship bias |
| [GitHub shessols](https://github.com/shessols/psx-market-data-platform) | MIT, 923,077 rows, 683 symbols, to 30 Nov 2026, built with `psxdata` | **Primary** |
| [GitHub PSXpert](https://github.com/MuHamzaSheikh/PSXpert) | 475,244 rows, 2002–2026, **no licence** | Avoid |
| [Kaggle KSE-100 index](https://www.kaggle.com/datasets/aleemaher/psx-kse100-20-years) | CC0, 2004 to Aug 2024 | Optional EDA check of our market factor |
| [Kaggle 5-minute](https://www.kaggle.com/datasets/wasiqaliyasir/psx-pakistan-stock-exchange-dataset) | Three days only | Unusable |
| PSX portal via [`psxdata`](https://github.com/psxdata/psxdata) | Maintained and current; portal terms prohibit automated retrieval without permission | Not used: the primary already holds its output |
| `psx-data-reader` | README says no longer maintained; also scrapes PSX | Avoid |
| `pypsx` | Proprietary, API key | Avoid |

### Yahoo faults to guard against (measured)

- **Broken split adjustment.** LUCK jumps from 1,456 to 292 on 26 Feb 2025, back to 1,413 on 3 Mar, then to 320 on 10 Apr. SYS has similar breaks in Apr–May 2025. Uncorrected, these create false high-volatility labels.
- **Holiday rows.** About 12–17 zero-volume days a year in 2011–2023 on liquid stocks, usually with high = low. Yahoo fills Monday–Friday holidays with stale prices. Drop them, or volatility is understated.
- **2008–2010 is poor.** 192 of 261 OGDC rows in 2009 have zero volume. Start no earlier than 2011 (2017 for our use).
- **Missing names.** `ENGRO`, `ENGROH` and `PSMC` return nothing. Some null closes in 2024–2026.
- **No KSE-100** under `^KSE`, `^KSE100` or `KSE100.KA`.

### What "keep raw prices out of GitHub" means

Raw prices = the downloaded open/high/low/close/volume files. PSX treats that data as its property, and an uploader's MIT or CC BY label does not settle that (the primary repo's own README says redistribution needs PSX's permission). So:

- **Do not commit** `data/raw/` to your repo (one line in `.gitignore`).
- **Do commit** the code, the pinned source commit, a README download step, the model, the explainers, and a small computed-feature sample for the app.

The spec's GitHub list does not name the raw dataset.

## 2. Day 1–2: get and check the data

Steps: download the 121 monthly Parquet files **at commit `47af5f91761f02c05bb205c72a9401336722a730`** ("PSX update 2026-11-30"; the repo changes daily, so do not use `main`) → `data/raw/` (git-ignored) → record commit, SHA-256, date, URL in `data/SOURCES.md` → never edit raw files. The download notebook lives in the repo; clear any output that prints price tables before committing.

**Go / no-go checks**

| # | Check | Pass if |
|---|---|---|
| 1 | Rows, date range, columns | Match `metadata.json` |
| 2 | Duplicate (`SYMBOL`, `DATE`) | None, or exact copies that can be dropped |
| 3 | High ≥ max(open, close), low ≤ min(open, close), prices > 0 | > 99% of traded rows |
| 4 | Trading calendar | About 245–250 dates a year; no month missing |
| 5 | What the symbols are | Can separate ordinary shares from futures, rights, preference shares, ETFs, debt |
| 6 | Survivorship | Count stocks entering and leaving by year; state the bias |
| 7 | Coverage by year | Enough liquid stocks in 2017; no symbol starts late without a cause such as an IPO |
| 8 | Returns vs Yahoo, 20 liquid stocks | Median daily-return correlation > 0.95 outside known Yahoo faults |
| 9 | Corporate actions (below) | Every known event handled |
| 10 | Rows after sampling | 25,000–50,000 (estimate about 45,000) |

Test events for check 9, from Yahoo's event list: SYS 2:1 (31 Mar 2022), MEBL 110:100 (22 Aug 2022), LUCK 5:1 (21 Apr 2025), SYS 5:1 (29 May 2025). Yahoo's dates may be off, so look ±10 trading days.

If 1–5 or 10 fail, switch to a fallback the same evening: Kaggle first, then Yahoo. With Yahoo, roughly 100 stocks × 400 weekly rows is about 40,000, so the spec is still met.

### Cleaning rules, in order

1. Keep ordinary shares; merge confirmed ticker renames.
2. Drop non-trading rows (zero volume). Do not forward-fill prices into returns.
3. Compute `r_t = ln(close_t / close_{t-1})` after adjusting for splits and bonuses. The repo's `adjust_prices.py` is a useful reference, but it treats the whole move on an action day as the adjustment and applies one 10% limit to every year. Use confirmed event ratios where available.
4. Review every |r| > 15%. PSX daily price limits make such a move on a liquid stock likely to be a corporate action, suspension or error. Confirm the limit history when writing this up. Fix or remove **with a logged reason**; never winsorise real moves in the target.
5. Adjust volume by the inverse split ratio (volume ratios would otherwise jump). Compute traded value from **raw** close × **raw** volume.
6. Keep cash dividends unadjusted. State as a limitation: ex-dividend drops slightly inflate volatility.
7. Point-in-time universe: on each sampled date, require trading on ≥ 90% of the trailing 63 market days, then keep the **top 100 stocks by median traded value over those 63 days**. Never choose stocks using today's index list or full-period liquidity.
8. Invalidate any feature or target window that spans a suspension (> 10 consecutive market days without trading).

## 3. EDA: each chart must settle a decision

| Question | View | Decides |
|---|---|---|
| Who trades, and when? | Stocks per date; share of zero-volume days | Whether 100 stocks per date is feasible in every year |
| Are prices sane? | Largest 100 returns, checked against events | Cleaning log |
| What does volatility look like? | Distribution of 21-day RV, raw and log | Log-transforms |
| Does volatility persist? | RV now vs next-21-day RV; autocorrelation | How strong the naive baseline is |
| Do regimes shift? | Market RV over time, with split boundaries | Whether splits are fair |
| **How far does the class rate move?** | High-volatility rate by split and by month | Whether the global threshold is workable |
| Is it just stock identity? | High rate per stock; between- vs within-stock variance | Whether to report within-stock AUC |
| Sector differences? | Median RV by sector (metadata needed; optional) | Discussion only |
| Which features are redundant? | Spearman heatmap, **training data only** | Drop one of each pair with \|ρ\| > 0.9 |
| Are features useful? | Decile of feature vs high-volatility rate, training only | Final feature list |

EDA that informs modelling uses training data. Validation and test get only data-quality checks and the class-rate report.

## 4. Target, rows and splits

- `RV = std(r_{t+1}…r_{t+21}, ddof=1)`, daily scale. Require all 21 returns, using the stock's traded days, and the window must end within 25 market days.
- Label = RV > training-set 67th percentile. Freeze that number in the artifacts.
- **Size: 25,000–50,000 rows**, reached by two rules fixed before modelling: **every fifth market day** (same dates for all stocks) × **top 100 stocks** on that date. Daily rows share 20 of 21 target days, so little information is lost.
- Estimate: about 455 dates × 100 = **45,000 rows**; train about 26,500, validation about 7,000, test about 11,500. The spec's 25,000 applies to the dataset; this also puts train above it.
- **Order matters:** clean → compute features, market averages and targets on the **full daily data** → then keep sampled dates and stocks. Thinning first would break every rolling window.
- Market averages use all stocks passing the 90% trading rule, not only the top 100.
- If train falls under 25,000, use the top 105. If still short, use more stocks while total stays under 50,000. Do not randomly delete rows.

| Split | Feature dates | Note |
|---|---|---|
| Train | Jul 2017 – Dec 2022 | Nov 2016 to Jun 2017 is warm-up |
| Validation | Jan 2023 – Jun 2024 | Model choice and probability cutoff |
| Test | Jul 2024 – late Oct 2026 | Opened once; ends 21 trading days before 30 Nov |

Drop rows whose target window crosses a split boundary. Never split randomly: the same days would sit on both sides. If EDA shows a class rate below 10% or above 70% in validation or test, keep the global threshold (your chosen design), report it openly, and add the cross-sectional label as a short sensitivity check.

## 5. Features: 20, all known at the close of day t

| Group | Features |
|---|---|
| Own volatility (6) | RV 5d, 21d, 63d; RV 5d/63d ratio; Parkinson high–low volatility 21d; downside semi-deviation 21d |
| Returns (4) | Return 5d, 21d, 63d; largest absolute daily return 21d |
| Trend (2) | Distance from 126d high; close vs 50d average |
| Liquidity (3) | Log median traded value 21d; volume 5d vs 63d; Amihud illiquidity 21d |
| Market (3) | Market RV 21d; market return 21d; share of stocks above their 50d average |
| Macro (2) | USD/PKR 21d change; Brent RV 21d |

- Market factor = equal-weighted mean return of that day's stocks passing the 90% trading rule.
- Macro series come from other time zones: **lag them one day**.
- Spec needs more than 15 useful features; 20 leaves room to drop near-duplicates. Keep at least 17.
- No ticker or date inputs. All numeric, so LIME and SHAP map straight to original features.
- Leakage test: recompute features with all data after day t deleted; values must be identical.

## 6. Models

1. **Naive persistence:** score = current RV 21d. Not in the spec, but volatility persists, so without this we cannot claim the models learned anything.
2. Logistic regression (log-transform skewed inputs, scale, L2): the interpretable baseline.
3. Random Forest.
4. XGBoost.

- **Tuning:** expanding-window CV inside train (4 date-based folds, 21-day purge, label threshold recomputed per fold). Randomised search, about 40 trials for RF and XGBoost, a grid on `C` for LR. Optimise PR-AUC. Log every trial to `experiments/` (CSV, or MLflow locally).
- **Choice:** validation PR-AUC, then ROC-AUC, recall and F1. XGBoost is preferred only if validation supports it, since the app must deploy a black box.
- **Cutoff:** maximise F1 on validation; freeze.
- **Do not refit on train + validation**, so the cutoff stays valid.
- **Test report:** accuracy, precision, recall, F1, ROC-AUC, PR-AUC (next to the base rate), Brier score, confusion matrix, per-year results. Bootstrap confidence intervals by **date block**, because rows on the same date are not independent.
- **Trade-off section:** black-box gain over LR with its interval. "The gain is small and LR would do" is an acceptable finding.

## 7. Explainability

Explain **P(high volatility)** for the deployed model only. That resolves the conflict in the ideas document in favour of its "Additions" section.

- **SHAP:** `TreeExplainer`, interventional, `model_output="probability"`, 200 fixed training rows as background. Reconstruction = baseline + sum of SHAP values; error = |reconstruction − predicted probability|. If the chosen versions reject this mode, use the model-agnostic explainer on `predict_proba`, so the scale still matches LIME.
- **LIME:** tabular, fixed seed, discretised, **all** features returned, 5,000 samples. Report `score` (weighted R²), the surrogate's prediction, and the black-box prediction.
- **Agreement:** top-3 overlap ÷ 3; sign match among the shared features ("n/a" if none).
- **Sample:** 30 random test rows, fixed seed (confirmed).
- **Three cases:** chosen by rule, not by eye: highest fidelity with 3/3 agreement; lowest fidelity; lowest agreement. Explore causes: near the cutoff, outlying values, correlated features.
- **Seed check:** one row, five seeds; report top-3 sets, mean Jaccard overlap, and coefficient spread.
- **Bonus only if done by 8 Dec:** similar-observation stability; Random Forest comparison.

## 8. App and MLOps

**Data is frozen at 30 Nov 2026.** No live fetch and no refresh script. The app shows "Prices as of 30 Nov 2026". Predictions for dates after late October are labelled "outcome not yet known".

- **Input:** choose a stock and date from a bundled sample to pre-fill, or enter values by hand in grouped fields. Nobody can type 20 raw features unaided.
- **Validation:** type, required, hard limits (e.g. volatility ≥ 0); **warn** when outside the training 1st–99th percentile.
- **Output order:** probability and verdict → plain-language reasons → SHAP and LIME charts → diagnostics (R², both predictions, baseline, reconstruction, error, **scale label**) → agreement → limitations, including "not investment advice".
- **Artifacts:** model, SHAP background/explainer, LIME explainer (`dill`), feature schema, cutoff and label threshold, `metadata.json` with data hash, git commit, metrics. Loaded once with `st.cache_resource`; no training at run time.
- **Environment:** Python 3.12 locally and on Streamlit Cloud with pinned versions. This machine defaults to 3.14 (Python 3.12 and 3.13 folders are also on PATH), so create a separate environment and test the SHAP/LIME/XGBoost set on day 1.
- **Tests:** leakage test, target arithmetic, input validation, artifact loading, SHAP reconstruction tolerance.

```
data/{raw,processed}/  SOURCES.md      src/  (ingest, clean, features, target, train, explain)
experiments/  artifacts/  reports/     app/streamlit_app.py  tests/
requirements.txt  README.md
```

Notebooks: `01_get_data`, `02_data_check_eda`, `03_modelling`, `04_explanations`.

## 9. Schedule

| Date | Must finish | In parallel |
|---|---|---|
| 1 Dec | Download the pinned snapshot | Repo, environment |
| 2 Dec | Go/no-go checks, fallback decided | App skeleton |
| 3 Dec | Cleaning log, EDA, target | Data section of report |
| 4 Dec | Features, splits frozen, leakage test; LR + naive | **Deploy a dummy app** to surface hosting issues early |
| 5 Dec | RF and XGBoost, tuning | SHAP/LIME functions on a draft model |
| 6 Dec | Model and cutoff chosen; **open test once** | App input and validation |
| 7 Dec | 30-row evaluation, seed check | Case analysis, explainability section |
| 8 Dec | Full app deployed | Bonus, if on time |
| 9 Dec | Report complete | Fresh-clone reproduction test |
| 10 Dec | **Submit** | Everyone explains every part aloud |
| 11 Dec | Buffer | |

Suggested ownership: **A** data, features, target; **B** models, tuning, evaluation; **C** explanations, app. Teams of two: B also takes explanations, A takes the app. Everyone writes their own section and reviews one other.

**If behind, cut in this order:** bonus stability → macro features → sector EDA → MLflow (use CSV).

## 10. Main risks

| Risk | Response |
|---|---|
| Primary data fails checks | Kaggle or Yahoo fallback, decided 2 Dec |
| Survivorship bias (currently listed only) | Disclose; compare with the Kaggle file if time allows |
| Corporate actions create false labels | Event tests, review of all large returns |
| Class rate drifts | Report by split and year; PR-AUC against base rate |
| Model only ranks always-volatile stocks | Within-stock AUC, naive baseline |
| Correlated volatility features make LIME and SHAP disagree | Drop \|ρ\| > 0.9; discuss what remains |
| Low LIME R² | Expected for trees; report honestly, it is one of the required cases |

## 11. Settled

- Evaluate 30 observations.
- Engineered features count towards the 15-feature rule.
- Individual stocks, not the KSE-100.
- Data: the GitHub dataset, frozen at 30 Nov 2026; no real-time component.
- 25,000–50,000 rows: every fifth market day × top 100 stocks by trailing liquidity.
- Weekly sampling, naive baseline, purged time splits, point-in-time liquidity, probability-scale explanations, deployed model only.
