# System Architecture & Engineering Design

This repository is structured as a modular, CPU-efficient Python 3.12 ML system engineered to stream, train, evaluate, and serve causal uplift models under strict memory (`<= 2.5 GB` Peak RSS) and reproducibility constraints.

---

## 1. End-to-End Pipeline Architecture

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. Bounded-Memory Streaming Ingestion (< 150 MB Peak RSS)                   │
│    Hugging Face Criteo v2.1 (.csv.gz, 311.4 MB, 13,979,592 rows)            │
│      ├─ Pass 1: 250K-row int8 scan of (treatment, conversion) -> keep_mask  │
│      └─ Pass 2: 250K-row float32/int8 stream -> zstd ParquetWriter          │
│    Output: data/processed/criteo_uplift_1m.parquet (49.59 MiB RAM, 9.75 MB) │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. RCT Balance & Identification Audit (src/adtech_uplift/data/audit.py)     │
│    Austin Pooled |SMD| < 0.05 across f0..f11 · Neyman ATE & 95% CI          │
│    Outputs: reports/audit_summary.json, figures/covariate_balance_smd.png   │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. Multi-Target Uplift Training & MLflow Tracking (models/train.py)         │
│    Stratified 60/20/20 split (600K train / 200K val / 200K test)            │
│      ├─ PropensityBaseline : LGBMClassifier P(Y=1|X) (non-causal baseline)  │
│      ├─ TLearner           : Dual early-stopped LGBMClassifier (mu1 - mu0)  │
│      ├─ XLearner           : 3-fold OOF Stage-1 + early-stopped Stage-2     │
│      └─ LightGBMUplift     : Athey-Imbens Transformed Outcome (+ IPW-CT)    │
│    Outputs: 8 MLflow runs (sqlite:///mlflow.db), val & test Parquet preds,  │
│             models/*.joblib, Qini permutation feature importance            │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 4. Zero-Leakage Budget Optimizer & Executive Figures (optimization/)        │
│    Select (best_model, b*, tau*) on Val -> Evaluate on Test + 1K Bootstrap  │
│    Outputs: qini_curves.png, uplift_by_decile.png, net_roi_vs_budget.png,   │
│             causal_feature_importance.png, budget_sensitivity.csv           │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 5. Real-Time Bidding Inference Service (serving/api.py + Dockerfile)        │
│    FastAPI /health & /score -> CATE, should_target, max_profitable_bid_usd  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Memory Budget Proof (`<= 2.5 GB` Peak RSS)

Loading `13,979,592` Criteo rows in default `float64`/`int64` (`128 bytes/row`) requires `1.79 GB` raw arrays plus `2.5–4.0 GB` CSV parser overhead. Two-pass chunked streaming with explicit Arrow schema downcasting eliminates that bottleneck:

| Stage | Layout & Chunking | Peak RAM |
| :--- | :--- | :---: |
| Raw HTTPS Download | `1 MiB` streaming buffers + atomic `.part` swap + byte & gzip verification | `< 20 MB` |
| Pass 1 (Stratum Index) | Reads only `treatment` + `conversion` (`int8`) in `250K` chunks (`0.48 MiB/chunk`) | `< 95 MB` |
| Pass 2 (Filtered Parquet) | Streams `250K` `float32`/`int8` chunks (`12.40 MiB/chunk`) directly to `zstd` `ParquetWriter` | `< 150 MB` |
| `1,000,000`-Row Slice | `12 x float32` (`48 B`) + `4 x int8` (`4 B`) = `52 B/row` (`-59.38%` vs `128 B/row`) | `49.59 MiB` |
| Training & Permutation | `600K` train (`~29.8 MiB`) `float32` NumPy arrays, `N_JOBS=4`, bounded `max_depth <= 5` | `< 1.5 GB` |

---

## 3. Repository Layout

```text
├── .github/workflows/ci.yml              # Automated ruff + pytest -W error CI on push/PR
├── Dockerfile                            # Slim Python 3.12 + uv + libgomp1 serving container
├── pyproject.toml / uv.lock              # Pinned Python 3.12 dependencies & ruff/pytest config
├── src/adtech_uplift/
│   ├── config.py                         # Centralized schema, unit-economics & path config
│   ├── data/                             # download.py, ingest.py, audit.py
│   ├── models/                           # learners.py, metrics.py, train.py
│   ├── optimization/                     # budget.py (bootstrap CI & CPM), charts.py
│   └── serving/                          # api.py (FastAPI /health & /score RTB service)
├── scripts/verify_and_summarize.py       # Artifact validator & zero-fabrication summary printer
├── tests/test_uplift.py                  # Offline synthetic RCT, metric, API & MLflow tests
├── reports/                              # Tracked JSON/CSV audit outputs & 300-DPI PNG figures
└── docs/                                 # methodology.md & architecture.md
```

---

## 4. Serving API Contract (`FastAPI`)

Launch locally after training:

```bash
uv run uvicorn src.adtech_uplift.serving.api:app --host 0.0.0.0 --port 8000
```

- **`GET /health`:** Returns active model name, frozen validation-selected `optimal_budget_fraction` (`b*`), `tau_threshold`, `ad_cost_usd`, and `conversion_value_usd`.
- **`POST /score`:** Validates `1–10,000` user payloads (`f0`–`f11`) via Pydantic and returns per-user `predicted_uplift`, `should_target`, `max_profitable_bid_usd = max(0, v_conv * tau_hat)`, `expected_net_value_usd`, and end-to-end `latency_ms`.

---

## 5. Quality Gate & CI

Every commit is validated locally and via GitHub Actions (`.github/workflows/ci.yml`):
- `uv run ruff check src tests scripts` (`E, F, W, I, UP, B, SIM, S` security/bugbear rules)
- `uv run ruff format --check src tests scripts`
- `uv run pytest -W error -v` (offline synthetic RCT unit tests, zero-division & tie-breaking guards, bootstrap CI & CPM checks, FastAPI `TestClient` tests, and SQLite MLflow smoke test)
