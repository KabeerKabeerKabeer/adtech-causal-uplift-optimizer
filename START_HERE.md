[README](./README.md) · **START_HERE** · [Begin at M0 →](./docs/00_prerequisites_and_git_setup.md)

# START HERE — Environment Orientation, Memory Budget & Milestone Tracker

> **Project:** `AdTech-Causal-Uplift-Optimizer`  
> **Depends On:** Windows 11 PowerShell `5.1` · `Python 3.12.10` · `uv 0.12.13`  
> **Hardware Baseline:** Intel Core i7-10510U (4 Cores / 8 Threads, CPU-only) · `15.8 GB` RAM (`~4.5 GB` free under typical desktop load)  
> **Pipeline RAM Cap:** `<= 2.5 GB` Peak RSS across ingestion, training, and chart rendering

Build strictly milestone-by-milestone (`M0` -> `M1` -> `M2` -> `M3` -> `M4`). **Never move to Milestone `N+1` until every Definition of Done check and Git checkpoint in Milestone `N` passes cleanly.**

---

## 1. Workstation Inventory & Prerequisite Status

| Component | Verified Status on Target Machine | Action Required |
| :--- | :--- | :--- |
| **OS & Shell** | Windows 11 Pro (`10.0.26200`), Windows PowerShell `5.1.26100.9818` (`pwsh` absent) | Follow PowerShell 5.1 rules in Section 5 |
| **CPU & RAM** | Intel Core i7-10510U (4C/8T, no GPU), `15.79 GiB` RAM (`~4.46 GB` typical free) | Use `N_JOBS=4`, `float32`/`int8` downcasting, `250K` streaming |
| **Python & `uv`** | `Python 3.12.10` and `uv 0.12.13` preinstalled | Pin `3.12.10` and run `uv sync` in Milestone 0 |
| **Git & GitHub CLI** | Not yet installed | Install `Git.Git` and `GitHub.cli` via `winget` in Milestone 0 |
| **VC++ Runtime (for LightGBM)** | System `vcomp140.dll` / `msvcp140.dll` absent | Install `Microsoft.VCRedist.2015+.x64` in Milestone 0 AND always `import sklearn` before `lightgbm` |
| **Dataset (`criteo-uplift-v2.1`)** | Not yet downloaded (`311,422,618` bytes / `297 MiB` `.csv.gz`) | Stream from Hugging Face in Milestone 1 (legacy Criteo/S3 URLs are dead HTTP 404) |

---

## 2. Memory Budget Proof (`<= 2.5 GB` Peak RSS)

Loading all `13,979,592` Criteo rows in default `float64`/`int64` (`128 bytes/row`) consumes `1.79 GB` raw array memory plus `~2.5–4.0 GB` CSV parser overhead, risking swap thrashing or OOM on a `15.8 GB` laptop with `~4.5 GB` free RAM. This blueprint eliminates that risk:

| Pipeline Stage | Memory Math | Expected Peak RAM |
| :--- | :--- | :---: |
| **Raw `.csv.gz` Download** | Streamed directly to disk in `1 MiB` HTTP buffers | `< 20 MB` |
| **Pass 1 (Stratum Scan)** | Reads only `treatment` + `conversion` (`int8`) in `250K` chunks (`0.48 MiB/chunk`); stores `13.98M` `int8` strata (`13.33 MiB`) | `< 95 MB` |
| **Pass 2 (Parquet Stream)** | Streams `250K` chunks in `float32`/`int8` (`12.40 MiB/chunk`) + `keep_mask` (`13.33 MiB`) -> `ParquetWriter` (`zstd`) | `< 150 MB` |
| **1,000,000-Row Slice** | `12 x float32` (`48 B`) + `4 x int8` (`4 B`) = `52 bytes/row` (`-59.38%` vs `128 B/row`) | `49.59 MiB` (`~52 MB`) |
| **60/20/20 Splits** | `600K` train (`~29.8 MiB`) / `200K` val (`~9.9 MiB`) / `200K` test (`~9.9 MiB`) | `< 60 MB` |
| **LightGBM & X-Learner Training** | `4` threads (`N_JOBS=4`), `float32` NumPy arrays, bounded `max_depth <= 5` | `< 1.5 GB` |

---

## 3. Complete Target Repository Tree

```text
C:\Users\clain\Desktop\AdTech-Causal-Uplift-Optimizer\
├── README.md                                       # [Blueprint] Executive Portfolio Showcase + Navigation Hub
├── START_HERE.md                                   # [Blueprint] Orientation, RAM Budget & Milestone Tracker
├── pyproject.toml                                  # [Blueprint] Python >=3.12,<3.13, uv package=false, pinned wheels
├── .gitignore                                      # [Blueprint] Excludes data/, *.parquet, mlflow.db*, models/, .venv/
├── .env.example                                    # [Blueprint] Environment & unit-economics template
├── docs\
│   ├── 00_prerequisites_and_git_setup.md           # [Blueprint] M0: winget tools, PS 5.1 rules, uv sync, GitHub init
│   ├── 01_criteo_ingestion_and_stratified_slice.md # [Blueprint] M1: HF download, 1M Parquet slice, SMD & ATE audit
│   ├── 02_causal_uplift_models_and_mlflow.md       # [Blueprint] M2: T/X/LGBM Uplift, Qini/AUQC, MLflow SQLite
│   ├── 03_roi_charts_and_budget_optimizer.md       # [Blueprint] M3: Net Profit/ROI optimizer & 3 executive PNGs
│   └── 04_executive_readme_and_portfolio_polish.md # [Blueprint] M4: pytest/ruff gate, README metrics & v1.0.0 tag
├── src\                                            # [Created in M1–M3]
│   ├── __init__.py
│   └── adtech_uplift\
│       ├── __init__.py
│       ├── config.py
│       ├── data\
│       │   ├── __init__.py
│       │   ├── download.py
│       │   ├── ingest.py
│       │   └── audit.py
│       ├── models\
│       │   ├── __init__.py
│       │   ├── learners.py
│       │   ├── metrics.py
│       │   └── train.py
│       └── optimization\
│           ├── __init__.py
│           ├── budget.py
│           └── charts.py
├── scripts\                                        # [Created in M4]
│   └── verify_and_summarize.py
├── tests\                                          # [Created in M4]
│   └── test_uplift.py
├── data\                                           # [Ignored by Git — Created in M1–M2]
│   ├── raw\criteo-research-uplift-v2.1.csv.gz
│   └── processed\
│       ├── criteo_uplift_1m.parquet
│       ├── test_predictions_conversion.parquet
│       └── test_predictions_visit.parquet
├── reports\                                        # [Tracked in Git — Created in M1–M3]
│   ├── figures\
│   │   ├── covariate_balance_smd.png
│   │   ├── qini_curves.png
│   │   ├── uplift_by_decile.png
│   │   └── net_roi_vs_budget.png
│   ├── audit_summary.json
│   ├── budget_sensitivity.csv
│   └── metrics.json
├── models\                                         # [Ignored by Git — Created in M2]
├── mlflow.db                                       # [Ignored by Git — Created in M2]
└── .venv\                                          # [Ignored by Git — Created in M0]
```

---

## 4. Milestone M0–M4 Execution Checklist

- [x] **Milestone M0 — Environment, PowerShell 5.1, Git/GitHub & `uv` Bootstrap** ([docs/00_prerequisites_and_git_setup.md](./docs/00_prerequisites_and_git_setup.md))
  - Install `Git.Git`, `GitHub.cli`, and `Microsoft.VCRedist.2015+.x64`; refresh PATH; configure `git` and `gh auth login`; verify UTF-8 no-BOM scaffolds; run `uv sync`; push initial `main` commit.
- [x] **Milestone M1 — Criteo v2.1 Ingestion, 1M Stratified Slice & Randomization Audit** ([docs/01_criteo_ingestion_and_stratified_slice.md](./docs/01_criteo_ingestion_and_stratified_slice.md))
  - Create `src/adtech_uplift/config.py` and `data/` modules; download `criteo-research-uplift-v2.1.csv.gz` from Hugging Face; stream `1,000,000`-row Parquet; verify `max(|SMD|) < 0.05` and baseline ATE; commit & push.
- [x] **Milestone M2 — Causal Uplift Models (`TLearner`, `XLearner`, `LightGBMUplift`) & MLflow** ([docs/02_causal_uplift_models_and_mlflow.md](./docs/02_causal_uplift_models_and_mlflow.md))
  - Create `models/` modules; run stratified 60/20/20 split; train all 3 estimators on `conversion` and `visit`; log 6 runs to `sqlite:///mlflow.db`; save `reports/metrics.json`; commit & push.
- [x] **Milestone M3 — Executive ROI Charts & Marketing Budget Optimizer** ([docs/03_roi_charts_and_budget_optimizer.md](./docs/03_roi_charts_and_budget_optimizer.md))
  - Create `optimization/` modules; compute optimal spend cutoff `b*` and 12-cell sensitivity CSV; render `qini_curves.png`, `uplift_by_decile.png`, and `net_roi_vs_budget.png` (`300 DPI`); commit & push.
- [x] **Milestone M4 — Tests, Quality Gate & Portfolio Polish** ([docs/04_executive_readme_and_portfolio_polish.md](./docs/04_executive_readme_and_portfolio_polish.md))
  - Create `tests/test_uplift.py` and `scripts/verify_and_summarize.py`; pass `ruff check`, `ruff format --check`, and `pytest -W error`; populate `README.md` strictly from local verified outputs; tag `v1.0.0` & push.

---

## 5. Windows PowerShell 5.1 Pitfall Quick-Reference Card

| Pitfall in Windows PowerShell 5.1 | Error / Failure Mode | Mandatory Rule in This Blueprint |
| :--- | :--- | :--- |
| Chaining commands with `&&` | `Invalid token '&&' in statement` | Put each command on its own line, use `;`, or guard with `if ($LASTEXITCODE -eq 0)` |
| Using bare `curl` for downloads | `curl` is an alias for `Invoke-WebRequest` | Use `curl.exe -L -o ...`, `Invoke-WebRequest -UseBasicParsing`, or `python -m ...` |
| Running `.venv\Scripts\Activate.ps1` | Blocked by default `Restricted` ExecutionPolicy | Prefix commands with `uv run ...` (zero `.ps1` activation needed) or set `RemoteSigned` |
| Writing files via `Set-Content -Encoding utf8` | Prepends 3-byte UTF-8 BOM (`EF BB BF`) breaking `.gitignore` / TOML | Always use `[System.IO.File]::WriteAllText($path, $text, [System.Text.UTF8Encoding]::new($false))` |
| Importing `lightgbm` first on Windows | `FileNotFoundError` for `lib_lightgbm.dll` if VC++ Redist missing | Install `Microsoft.VCRedist.2015+.x64` AND always `import sklearn` before `import lightgbm` |
| Windows MLflow file paths | `C:\...` fails URI parsing in MLflow tracking | Always use `sqlite:///mlflow.db` |

---

[🏠 README](./README.md) · **START_HERE** · [Begin at M0: Prerequisites & Git Setup →](./docs/00_prerequisites_and_git_setup.md)
