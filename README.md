# AdTech Causal Uplift & Marketing Budget Optimizer

> **Project Category:** Causal Inference / AdTech Growth ML & Spend Optimization  
> **Target Audience:** TensorOps Data Science & Applied ML Hiring Team  
> **Author:** Kabeer Ali (`github.com/kabeerkabeerkabeer`)  
> **Hardware Baseline:** Windows 11 · Intel Core i7-10510U (4C/8T) · 15.8 GB RAM · CPU-only (Zero GPU Required)

`Python 3.12` · `uv 0.12.13` · `LightGBM 4.7` · `scikit-learn 1.9` · `MLflow 3.18` · `PyArrow` · `Criteo Uplift v2.1`

---

## Executive Summary — Solving the AdTech Profit Leak

Conventional conversion-propensity models predict who is likely to buy (`P(Y = 1 | X = x)`), which causes AdTech campaigns to overspend on **Sure Things** (users who convert organically without seeing an ad) and accidentally target **Sleeping Dogs** (users whose purchase probability drops when exposed to an ad). Neither group generates incremental revenue, yet both consume impression spend.

This project implements a production-grade **Causal Uplift & Marketing Budget Optimization** pipeline on the **Criteo Uplift Modeling v2.1** randomized controlled trial (`13,979,592` rows, `16` columns, `~85%` treatment / `~15%` control, `~4.70%` visit rate, `~0.292%` conversion rate). Rather than predicting raw conversion probability, the pipeline estimates individual Conditional Average Treatment Effects (CATE):

```text
tau(x) = P(Y = 1 | X = x, W = 1) - P(Y = 1 | X = x, W = 0)
```

Using a stratified `1,000,000`-row CPU slice (`~49.59 MiB` in `float32`/`int8`), three complementary causal estimators—**T-Learner**, **X-Learner** (Künzel et al., 2019), and **LightGBM Uplift** (Athey–Imbens Transformed Outcome + IPW Class Transformation)—are trained across both `conversion` and `visit` targets, tracked in **MLflow** (`sqlite:///mlflow.db`), and passed into a **Unit-Economics Budget Optimizer** that identifies the profit-maximizing targeting cutoff `b*` across audience spend fractions `b in [5%, 100%]`.

---

## Blueprint Navigation Hub

Follow this blueprint strictly in milestone order (`M0` through `M4`). Each guide includes exact Windows 11 PowerShell 5.1 commands, complete Python specifications, verification gates, and side-by-side Git/GitHub commits.

| Milestone | Guide | Scope & Deliverables | Git Checkpoint |
| :---: | :--- | :--- | :--- |
| **Orientation** | [START_HERE.md](./START_HERE.md) | Hardware/RAM budget (`<= 2.5 GB`), full repository tree, M0–M4 checklist, PS 5.1 pitfall card | Overview |
| **M0** | [docs/00_prerequisites_and_git_setup.md](./docs/00_prerequisites_and_git_setup.md) | `Git.Git`, `GitHub.cli`, `Microsoft.VCRedist.2015+.x64` (`winget`), PATH refresh, `uv sync`, scaffold BOM checks | `chore(m0): initialize scaffold` |
| **M1** | [docs/01_criteo_ingestion_and_stratified_slice.md](./docs/01_criteo_ingestion_and_stratified_slice.md) | Hugging Face Criteo v2.1 stream (`311.4 MB`), 250K chunked `float32`/`int8` 1M Parquet slice, SMD & ATE audit | `feat(m1): ingestion and audit` |
| **M2** | [docs/02_causal_uplift_models_and_mlflow.md](./docs/02_causal_uplift_models_and_mlflow.md) | Stratified 60/20/20 split, `TLearner`, `XLearner`, `LightGBMUplift`, Qini/AUQC/AUUC, MLflow SQLite (`conversion` & `visit`) | `feat(m2): uplift models & mlflow` |
| **M3** | [docs/03_roi_charts_and_budget_optimizer.md](./docs/03_roi_charts_and_budget_optimizer.md) | Net Profit/ROI budget optimizer (`b*`), 12-cell sensitivity grid, 3 Matplotlib/Seaborn `300 DPI` executive charts | `feat(m3): roi charts & optimizer` |
| **M4** | [docs/04_executive_readme_and_portfolio_polish.md](./docs/04_executive_readme_and_portfolio_polish.md) | `tests/test_uplift.py`, `ruff` + `pytest` gate, zero-fabrication `README.md` population, TensorOps talking points, `v1.0.0` tag | `docs(m4): portfolio polish & v1.0.0` |

---

## System & Causal Pipeline Architecture

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│  1. Data Acquisition & Two-Pass Streaming Ingestion (Peak RSS < 150 MB)     │
│  Hugging Face Criteo v2.1 (.csv.gz, 311,422,618 bytes, 13,979,592 rows)     │
│       │                                                                     │
│       ▼  250K-row chunked float32/int8 stream (Pass 1 strata -> Pass 2)     │
│  data/processed/criteo_uplift_1m.parquet (~49.59 MiB RAM, 52 bytes/row)     │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  2. RCT Randomization & Balance Audit                                       │
│  Austin Pooled |SMD| < 0.05 across f0..f11 · Baseline ATE & 95% Neyman CI   │
│  Outputs: reports/audit_summary.json + reports/figures/covariate_balance_smd│
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  3. Stratified 60/20/20 Split & Causal Uplift Modeling (MLflow 3.18 SQLite) │
│  Train (600K) · Val (200K) · Test (200K) stratified on (treatment, conv.)   │
│   ├── TLearner        : Dual LGBMClassifier (mu1 - mu0)                     │
│   ├── XLearner        : OOF mu0/mu1 + imputed residuals + clipped e(x)      │
│   └── LightGBMUplift  : Athey-Imbens Transformed Outcome (+ IPW-CT mode)    │
│  Logged to sqlite:///mlflow.db across [conversion, visit] -> metrics.json   │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  4. Executive ROI Charts & Marketing Budget Optimizer                       │
│  IncrConv(b) = (Q(k) / N_T) * (b * M) -> Maximize NetProfit(b) = Rev - Cost │
│   ├── reports/figures/qini_curves.png          (Multi-model vs Random/Oracle│
│   ├── reports/figures/uplift_by_decile.png     (D1..D10 with 95% SE bars)   │
│   ├── reports/figures/net_roi_vs_budget.png    (Net Profit & ROI vs b*)     │
│   └── reports/budget_sensitivity.csv           (12-cell cost/value matrix)  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Verified Dataset & Causal Modeling Methodology

| Component | Verified Specification & Rationale |
| :--- | :--- |
| **Authoritative Source** | Hugging Face `criteo-research-uplift-v2.1.csv.gz` (`311,422,618` bytes / `297 MiB`, `13,979,592` rows). Legacy `go.criteo.net` and `scikit-uplift` S3 URLs return `HTTP 404` and are intentionally avoided. |
| **Exact 16-Col Schema** | `f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11` (`float32`), plus `treatment, conversion, visit, exposure` (`int8`) — `52 bytes/row` (`-59.38%` RAM vs default `float64`/`int64`). |
| **RCT Baseline Facts** | `~85%` treatment / `~15%` control allocation; `~4.70%` visit rate; `~0.292%` conversion rate. Dual-target training guards against sparse-conversion variance. |
| **`TLearner`** | Independent `LGBMClassifier` response models `mu1(x)` and `mu0(x)` with validation early stopping; clean baseline despite Criteo's 5.67x treated-to-control imbalance. |
| **`XLearner`** | 3-fold out-of-fold Stage-1 response models impute counterfactual residuals (`D1 = Y1 - mu0(X1)`, `D0 = mu1(X0) - Y0`), weighted by clipped OOF propensity `e(x) in [0.01, 0.99]`. |
| **`LightGBMUplift`** | Single-model direct CATE estimation via Athey–Imbens `transformed_outcome` (`Z_TO`, unbiased mean equal to ATE) plus IPW-weighted `class_transformation` avoiding the `-0.70` naive bias at `p = 0.85`. |

---

## Verified Empirical Results & Budget Optimization Impact

> **Zero-Fabrication Policy:** All run metrics below remain marked `Pending local run (Milestone 4)` until you execute Milestones `M1`–`M3` locally and populate exact values from `reports/audit_summary.json`, `reports/metrics.json`, and `reports/budget_sensitivity.csv` using [docs/04_executive_readme_and_portfolio_polish.md](./docs/04_executive_readme_and_portfolio_polish.md).

### Model Leaderboard & Budget Cutoff Summary

| Model | Target | Normalized AUQC | AUUC | Uplift@20% | Peak Net Profit (USD) | Optimal Budget (`b*`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **T-Learner** | `conversion` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` |
| **X-Learner** | `conversion` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` |
| **LightGBM Uplift (`Z_TO`)** | `conversion` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` |
| **T-Learner** | `visit` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` | — | — |
| **X-Learner** | `visit` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` | — | — |
| **LightGBM Uplift (`Z_TO`)** | `visit` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` | `Pending local run (Milestone 4)` | — | — |

### Executive ROI Visuals (Generated in Milestone 3)

After executing Milestone 3, the following `300 DPI` Matplotlib/Seaborn figures are saved under `reports/figures/` and embedded here in Milestone 4:

1. **Multi-Model Qini Curves (`reports/figures/qini_curves.png`):** Compares `T-Learner`, `X-Learner`, and `LightGBM Uplift` against `Random Targeting` and the `Theoretical Oracle` across `0%`–`100%` targeted population.
2. **Uplift by Decile (`reports/figures/uplift_by_decile.png`):** Validates monotonic lift ordering from top-decile Persuadables (`D1`) down to non-incremental / Sleeping Dog segments (`D10`) with exact `95%` Neyman standard-error bars.
3. **Net Profit & Net ROI vs. Ad Budget (`reports/figures/net_roi_vs_budget.png`):** Dual-panel executive chart pinpointing the profit-maximizing audience cutoff `b*` and quantifying ad spend saved relative to 100% blanket targeting.

---

## Quickstart (Windows 11 PowerShell 5.1 & `uv`)

Complete Milestone `M0` in [docs/00_prerequisites_and_git_setup.md](./docs/00_prerequisites_and_git_setup.md) first, then run the pipeline step by step in Windows PowerShell 5.1 (one command per line—do not use `&&`):

```powershell
Set-Location C:\Users\clain\Desktop\AdTech-Causal-Uplift-Optimizer
Copy-Item .env.example .env
uv sync
uv run python -m src.adtech_uplift.data.download
uv run python -m src.adtech_uplift.data.ingest
uv run python -m src.adtech_uplift.data.audit
uv run python -m src.adtech_uplift.models.train
uv run python -m src.adtech_uplift.optimization.charts
uv run pytest -v
```

To inspect MLflow runs locally after Milestone 2:

```powershell
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## Engineering Standards & Project Layout

- **Bounded CPU Memory (`<= 2.5 GB` Peak RSS):** Two-pass `250,000`-row streaming ingestion (`float32`/`int8`) holds peak ingestion RAM below `150 MB` and the `1,000,000`-row slice at `~49.59 MiB`.
- **Zero-Division & Tie-Breaking Guards:** `qini_curve`, `compute_uplift_metrics`, and `compute_uplift_by_decile` explicitly guard `N_C == 0`, `N_T == 0`, constant-prediction ties, and `pd.qcut` duplicate bin edges via `rank(method="first", ascending=False)`.
- **Windows 11 Compatibility:** Handles VC++ OpenMP preload (`import sklearn` before `lightgbm`), UTF-8 no-BOM scaffolds, `sqlite:///mlflow.db` URIs, and strict PowerShell 5.1 syntax.
- **Reproducible Quality Gate:** Enforced via `ruff` (`E, F, W, I, UP, B, SIM, S`) and offline synthetic RCT unit/E2E tests in `tests/test_uplift.py` (`pytest -W error`).

See [START_HERE.md](./START_HERE.md) for the complete repository tree and milestone checklist.
