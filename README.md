# AdTech Causal Uplift & Marketing Budget Optimizer

[![CI](https://github.com/KabeerKabeerKabeer/adtech-causal-uplift-optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/KabeerKabeerKabeer/adtech-causal-uplift-optimizer/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-9ACD32)
![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-RTB%20API-009688?logo=fastapi&logoColor=white)
![Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64)

End-to-end **Causal Uplift Modeling**, **Zero-Leakage Marketing Budget Optimization**, and **Real-Time Bidding (RTB) Scoring Service** built on a stratified `1,000,000`-row slice of the **Criteo Uplift Modeling v2.1** randomized controlled trial (`13.98M` records, `85/15` treatment/control).

Instead of blindly targeting blanket audiences where ad cost exceeds average incremental lift (`ATE = +0.115 pp` vs. `0.160 pp` breakeven), this system estimates individual Conditional Average Treatment Effects ($\tau(x) = P(Y=1 \mid X=x, W=1) - P(Y=1 \mid X=x, W=0)$), selects the optimal targeting cutoff $b^*$ strictly on validation data, verifies out-of-sample profit with **1,000-resample bootstrap 95% confidence intervals**, and serves calibrated max-bid decisions over **FastAPI**.

![Zero-Leakage Net Profit & ROI vs Targeting Budget](./reports/figures/net_roi_vs_budget.png)

---

## Executive Impact (Held-Out Test Set, `N = 200,000`)

All metrics below are generated directly from local executed artifacts ([reports/audit_summary.json](./reports/audit_summary.json), [reports/metrics.json](./reports/metrics.json), [reports/budget_sensitivity.csv](./reports/budget_sensitivity.csv)) on `M = 1,000,000` campaign volume (`c_ad = $0.08`, `v_conv = $50.00`). Model selection and optimal spend cutoff `b*` were frozen strictly on the **validation split (`200K`)** and evaluated once on the **held-out test split (`200K`)**.

| Metric | Blanket Targeting (`100%`) | `X-Learner` Targeted (`Val b* = 18%`) | Lift / Impact |
| :--- | :---: | :---: | :---: |
| **Audience Targeted / Spend** | `1,000,000` (`$80,000`) | `180,000` (`$14,400`) | **`-82%` Ad Spend Saved** |
| **Held-Out Net Profit (USD)** | `-$22,254.90` | **`+$29,278.16`** *(95% CI: `[$299.60, $56,355.60]`)* | **`+$51,533.06`** *(95% CI: `[$42,767, $61,432]`)* |
| **Held-Out Net ROI (%)** | `-27.8%` | **`+203.3%`** *(95% CI: `[+2.1%, +391.4%]`)* | **`+231.1 pp` ROI Swing** |
| **CATE Calibration Error (Deciles)** | — | **RMSE `0.0531 pp`** (`MAE 0.0332 pp`) | Calibrated for RTB bid shading |

---

## Verified Model Benchmark (Fair Early-Stopping Parity)

Every estimator trains on an identical stratified `600K / 200K / 200K` split with validation early stopping (`30` rounds) and is tracked in **MLflow** (`sqlite:///mlflow.db`, `8` runs across `conversion` and `16x` denser `visit`):

| Model | Target | Val AUQC | Test AUQC | Test AUUC | Test Uplift@10% | Test Uplift@20% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **X-Learner** *(Val Winner)* | `conversion` | **0.2113** | **0.1540** | **0.1532** | +0.843 pp | +0.455 pp |
| **T-Learner** | `conversion` | 0.1720 | 0.1398 | 0.1388 | +0.817 pp | +0.458 pp |
| **LightGBM Uplift (`Z_TO`)** | `conversion` | 0.1307 | 0.1275 | 0.1271 | +0.753 pp | +0.413 pp |
| **Propensity Baseline `P(Y=1\|X)`** | `conversion` | 0.1847 | 0.2036 | 0.2026 | +0.934 pp | +0.503 pp |
| **LightGBM Uplift (`Z_TO`)** | `visit` | **0.1103** | **0.0691** | **0.0700** | +5.292 pp | +3.481 pp |
| **X-Learner** | `visit` | 0.0876 | 0.0592 | 0.0600 | +4.878 pp | +3.044 pp |
| **T-Learner** | `visit` | 0.0893 | 0.0457 | 0.0464 | +4.614 pp | +2.901 pp |
| **Propensity Baseline `P(Y=1\|X)`** | `visit` | 0.0944 | 0.0823 | 0.0838 | +5.379 pp | +3.697 pp |

### Key Scientific Takeaways

1. **Why `X-Learner` Wins Among Causal Estimators:** Under Criteo's `85/15` imbalance, control response models train on `5.67x` fewer rows (`~90K` vs `~510K`). With fair early stopping across both Stage-1 and Stage-2, `X-Learner` weights $\hat{\tau}_0$ by $\hat{e}(x) \approx 0.85$ and outperforms `T-Learner` (`+0.0142` Test AUQC on `conversion`, `+0.0135` on `visit`).
2. **Honest Benchmark vs. Propensity Baseline `P(Y=1|X)`:** On Criteo v2.1, conversion is ultra-rare (`0.292%`) and treatment effect is strongly multiplicative with baseline purchase intent (`+59%` relative lift, minimal Sleeping Dogs). As a result, a non-causal `PropensityBaseline` achieves strong Qini ranking (`Test AUQC = 0.2036`, `$33,500.83` at `b* = 18%`, overlapping `X-Learner`'s 95% CI). **Crucially, however, propensity cannot set RTB bids:** it predicts $P(Y=1 \mid X)$ rather than calibrated incremental lift $\hat{\tau}(x)$, overstating true incrementality by `2.5x–3x`. `X-Learner` provides calibrated CATE (`RMSE = 0.0531 pp`) directly usable for $\text{MaxBid}(x) = v_{\text{conv}} \cdot \hat{\tau}(x)$.
3. **ITT vs. Ad Exposure (Wald LATE & CPM Concentration):** Although `85%` of users are assigned to `treatment = 1`, only **`3.59%`** actually receive an impression (`exposure = 1`), yielding a **Wald LATE of `+3.22 pp`** among exposed users. Moreover, top-`18%` persuadables exhibit a **`12.50%` exposure rate (`3.5x` average)**—showing that under impression-realized CPM pricing (`$2.25`/exposed user), spend concentrates heavily in high-intent deciles and requires CPM `< $1.81`/exposed user to break even (still cutting blanket loss by `70%`: `-$6,940` vs. `-$23,017`).

---

## Diagnostic & Causal Visuals

![Multi-Model Qini Curves vs Propensity Baseline](./reports/figures/qini_curves.png)

![Held-Out Uplift by Decile & CATE Calibration](./reports/figures/uplift_by_decile.png)

![Causal Feature Importance (Qini Permutation)](./reports/figures/causal_feature_importance.png)

![RCT Covariate Balance Audit](./reports/figures/covariate_balance_smd.png)

*Full 12-scenario unit-economics sensitivity matrix (`ad_cost` $\in [\$0.03, \$0.12]$, `conversion_value` $\in [\$30, \$80]$) is tracked in [reports/budget_sensitivity.csv](./reports/budget_sensitivity.csv).*

---

## Quickstart

### 1. Run the Full Pipeline (`uv` + Python 3.12)

```bash
cp .env.example .env
uv sync --group dev

# 1. Stream 13.98M Criteo v2.1 rows into 1M stratified float32/int8 Parquet (< 150 MB Peak RSS)
uv run python -m src.adtech_uplift.data.download
uv run python -m src.adtech_uplift.data.ingest
uv run python -m src.adtech_uplift.data.audit

# 2. Train Propensity Baseline + T/X/LightGBM Uplift (8 MLflow runs + permutation importance)
uv run python -m src.adtech_uplift.models.train

# 3. Zero-leakage Val -> Test budget optimization, 1,000-bootstrap CIs & 300-DPI figures
uv run python -m src.adtech_uplift.optimization.charts

# 4. Run quality gate (lint, format, zero-warning offline test suite, artifact summary)
uv run ruff check src tests scripts
uv run pytest -W error -v
uv run python -m scripts.verify_and_summarize
```

### 2. Real-Time Bidding Scoring API (`FastAPI` / Docker)

```bash
uv run uvicorn src.adtech_uplift.serving.api:app --host 0.0.0.0 --port 8000
```

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"users":[{"f0":19.6,"f1":10.1,"f2":8.4,"f3":4.2,"f4":10.3,"f5":4.0,"f6":-4.1,"f7":5.1,"f8":3.9,"f9":16.0,"f10":5.3,"f11":-0.17}]}'
```

Inspect logged MLflow experiments locally:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## Documentation

- **[Causal Methodology & Experimental Design](./docs/methodology.md):** Identification, Austin SMD audit, fair early-stopping meta-learners, Propensity vs. CATE RTB analysis, zero-leakage bootstrap CIs, and ITT vs. Wald LATE.
- **[System Architecture & Engineering Design](./docs/architecture.md):** Two-pass `250K`-chunk streaming memory proof (`<= 2.5 GB` RSS), repository layout, FastAPI `/score` contract, Dockerfile, and GitHub Actions CI.
