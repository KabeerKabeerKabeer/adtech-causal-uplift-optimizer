[🏠 README](../README.md) · [🧭 START_HERE](../START_HERE.md) · [← Prev: M3 ROI & Optimizer](./03_roi_charts_and_budget_optimizer.md) · **M4 Portfolio Polish**

# Milestone 4 — Test Suite, Zero-Fabrication README Population & Portfolio Polish

> **Milestone:** M4 — Offline `pytest` / `ruff` Quality Gate, Verified README Metrics & `v1.0.0` Release  
> **Depends On:** Milestones M0–M3 (`reports/audit_summary.json`, `reports/metrics.json`, `reports/budget_sensitivity.csv`, and 4 PNG figures)  
> **Produces:** `tests/test_uplift.py`, `scripts/verify_and_summarize.py`, populated `README.md`, Git release tag `v1.0.0`  
> **Peak RAM Budget:** `< 0.5 GB` (offline synthetic RCT unit/E2E tests & JSON/CSV summarization)

---

## 1. Create the Offline Unit & Synthetic E2E Test Suite

Create `tests/test_uplift.py` covering chunked ingestion, SMD balance, all 4 estimator modes (`TLearner`, `XLearner`, `LightGBMUplift` `transformed_outcome` and `class_transformation`), Qini `N_C == 0` and constant-prediction tie guards, decile `rank(method="first")` stability, budget optimization, 300-DPI PNG output, and MLflow SQLite logging.

### `tests/test_uplift.py`

```python
"""Unit and synthetic E2E smoke tests for src.adtech_uplift (offline, CPU-only)."""

from __future__ import annotations

import gzip
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

import sklearn  # noqa: I001  # Preload vcomp140.dll/msvcp140.dll before lightgbm on Windows
from src.adtech_uplift.config import ALL_COLS, BINARY_COLS, FEATURE_COLS, ProjectPaths
from src.adtech_uplift.data.audit import compute_ate_summary, compute_covariate_balance
from src.adtech_uplift.data.ingest import load_processed_slice, stream_stratified_slice
from src.adtech_uplift.models.learners import LightGBMUplift, TLearner, XLearner
from src.adtech_uplift.models.metrics import (
    compute_uplift_by_decile,
    compute_uplift_metrics,
    qini_curve,
)
from src.adtech_uplift.models.train import stratified_60_20_20_split, train_and_evaluate_all
from src.adtech_uplift.optimization.budget import find_optimal_budget, simulate_budget_curve
from src.adtech_uplift.optimization.charts import generate_all_charts


def _make_synthetic_rct_df(n_rows: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic 16-column RCT DataFrame with heterogeneous CATE on f0."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_rows, len(FEATURE_COLS))).astype(np.float32)
    w = rng.binomial(1, 0.85, size=n_rows).astype(np.int8)

    base_logit = -2.8 + 0.4 * x[:, 1]
    cate_logit = 1.4 * x[:, 0]
    p_conv = 1.0 / (1.0 + np.exp(-(base_logit + w * cate_logit)))
    conv = rng.binomial(1, p_conv).astype(np.int8)

    p_visit = 1.0 / (1.0 + np.exp(-(-1.8 + 0.6 * w * np.maximum(x[:, 0], 0.0))))
    visit = np.maximum(conv, rng.binomial(1, p_visit).astype(np.int8)).astype(np.int8)
    exposure = (w & rng.binomial(1, 0.7, size=n_rows)).astype(np.int8)

    data: dict[str, np.ndarray] = {col: x[:, i] for i, col in enumerate(FEATURE_COLS)}
    data["treatment"] = w
    data["conversion"] = conv
    data["visit"] = visit
    data["exposure"] = exposure
    return pd.DataFrame(data)[ALL_COLS]


@pytest.fixture()
def synthetic_rct_df() -> pd.DataFrame:
    return _make_synthetic_rct_df(n_rows=3000, seed=42)


def test_chunked_ingestion_and_parquet_schema(tmp_path: Path) -> None:
    raw_df = _make_synthetic_rct_df(n_rows=2500, seed=7)
    gz_path = tmp_path / "criteo_synth.csv.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as handle:
        raw_df.to_csv(handle, index=False)

    out_parquet = tmp_path / "slice_1k.parquet"
    summary = stream_stratified_slice(
        raw_csv_gz=gz_path,
        out_parquet=out_parquet,
        target_rows=1000,
        chunk_size=600,
        seed=42,
    )
    assert summary["rows_written"] == 1000
    loaded = load_processed_slice(out_parquet)
    assert len(loaded) == 1000
    assert list(loaded.columns) == ALL_COLS
    for col in FEATURE_COLS:
        assert loaded[col].dtype == np.float32
    for col in BINARY_COLS:
        assert loaded[col].dtype == np.int8
    assert abs(float(loaded["treatment"].mean()) - float(raw_df["treatment"].mean())) < 0.02


def test_covariate_balance_smd_and_ate(synthetic_rct_df: pd.DataFrame) -> None:
    balance_df = compute_covariate_balance(synthetic_rct_df)
    assert len(balance_df) == 12
    assert float(balance_df["abs_smd"].max()) < 0.15

    ate_summary = compute_ate_summary(synthetic_rct_df, "conversion")
    assert ate_summary["ci95_low"] < ate_summary["ate"] < ate_summary["ci95_high"]
    assert 0.80 <= float(synthetic_rct_df["treatment"].mean()) <= 0.90


def test_uplift_learners_fit_and_predict_signal(synthetic_rct_df: pd.DataFrame) -> None:
    train_df, val_df, test_df = stratified_60_20_20_split(synthetic_rct_df, seed=42)
    assert len(train_df) + len(val_df) + len(test_df) == len(synthetic_rct_df)

    x_tr = train_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_tr = train_df["conversion"].to_numpy(dtype=np.int8)
    w_tr = train_df["treatment"].to_numpy(dtype=np.int8)
    x_va = val_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_va = val_df["conversion"].to_numpy(dtype=np.int8)
    w_va = val_df["treatment"].to_numpy(dtype=np.int8)
    x_te = test_df[FEATURE_COLS].to_numpy(dtype=np.float32)

    estimators = [
        TLearner(n_estimators=40, min_child_samples=20, n_jobs=2, random_state=42),
        XLearner(n_estimators=40, min_child_samples=20, n_splits=2, n_jobs=2, random_state=42),
        LightGBMUplift(
            mode="transformed_outcome",
            n_estimators=40,
            min_child_samples=20,
            n_splits=2,
            n_jobs=2,
            random_state=42,
        ),
        LightGBMUplift(
            mode="class_transformation",
            n_estimators=40,
            min_child_samples=20,
            n_splits=2,
            n_jobs=2,
            random_state=42,
        ),
    ]

    pos_mask = test_df["f0"].to_numpy() > 0.5
    neg_mask = test_df["f0"].to_numpy() < -0.5

    for est in estimators:
        est.fit(x_tr, y_tr, w_tr, X_val=x_va, y_val=y_va, w_val=w_va)
        preds = est.predict(x_te)
        assert preds.shape == (len(x_te),)
        assert np.all(np.isfinite(preds))
        assert float(np.mean(preds[pos_mask])) > float(np.mean(preds[neg_mask]))


def test_qini_zero_division_guard_and_deciles() -> None:
    y_true = np.array([1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.int8)
    treatment = np.array(
        [1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0],
        dtype=np.int8,
    )
    uplift_pred = np.linspace(1.0, -0.5, num=20)

    x_q, q_vals = qini_curve(y_true, uplift_pred, treatment)
    assert q_vals[0] == 0.0
    assert np.all(np.isfinite(q_vals))
    assert np.all(np.isfinite(x_q))
    # First 5 sorted samples have n_c == 0, so Qini must safely remain 0.0
    assert np.all(q_vals[:6] == 0.0)

    metrics = compute_uplift_metrics(y_true, uplift_pred, treatment)
    for val in metrics.values():
        assert np.isfinite(val)

    decile_df = compute_uplift_by_decile(y_true, uplift_pred, treatment, n_bins=10)
    assert len(decile_df) == 10
    assert np.all(np.isfinite(decile_df["uplift"]))
    assert np.all(np.isfinite(decile_df["se"]))


def test_constant_prediction_ties_and_single_arm_guard() -> None:
    # Even when rows are sorted with positive treated outcomes first, constant predictions
    # must break ties neutrally rather than inheriting input row order as fake AUQC = 1.0.
    y_sorted = np.array([1] * 25 + [0] * 25 + [0] * 25 + [1] * 25, dtype=np.int8)
    w_sorted = np.array([1] * 50 + [0] * 50, dtype=np.int8)
    const_pred = np.ones(100, dtype=np.float64) * 0.05

    metrics = compute_uplift_metrics(y_sorted, const_pred, w_sorted)
    assert abs(metrics["auqc"]) < 0.50

    deciles = compute_uplift_by_decile(y_sorted, const_pred, w_sorted, n_bins=10)
    assert len(deciles) == 10
    assert np.all(np.isfinite(deciles["uplift"]))

    # Single-arm guard (N_C == 0 everywhere) must return finite zeros
    all_treated_metrics = compute_uplift_metrics(
        np.ones(20, dtype=np.int8),
        np.linspace(0.1, 0.9, num=20),
        np.ones(20, dtype=np.int8),
    )
    assert all(val == 0.0 for val in all_treated_metrics.values())


def test_budget_optimizer_and_chart_outputs(tmp_path: Path, synthetic_rct_df: pd.DataFrame) -> None:
    paths = ProjectPaths.from_root(tmp_path)
    paths.ensure_dirs()

    rng = np.random.default_rng(42)
    preds = synthetic_rct_df["f0"].to_numpy(dtype=np.float64) * 0.02 + rng.normal(
        0.0, 0.001, size=len(synthetic_rct_df)
    )
    pred_df = pd.DataFrame(
        {
            "treatment": synthetic_rct_df["treatment"].to_numpy(dtype=np.int8),
            "conversion": synthetic_rct_df["conversion"].to_numpy(dtype=np.int8),
            "t_learner": preds * 0.9,
            "x_learner": preds,
            "lightgbm_uplift": preds * 0.85,
        }
    )

    budget_df = simulate_budget_curve(
        y_true=pred_df["conversion"].to_numpy(),
        uplift_pred=pred_df["x_learner"].to_numpy(),
        treatment=pred_df["treatment"].to_numpy(),
        campaign_size=100_000,
        ad_cost_per_user=0.50,
        conversion_value=50.0,
    )
    opt = find_optimal_budget(budget_df)
    assert 0.05 <= opt["b_star"] <= 1.0
    assert np.isfinite(opt["roi_at_b_star_pct"])

    generate_all_charts(
        pred_df=pred_df,
        paths=paths,
        target="conversion",
        campaign_size=100_000,
        ad_cost_per_user=0.50,
        conversion_value=50.0,
    )

    for png_name in ("qini_curves.png", "uplift_by_decile.png", "net_roi_vs_budget.png"):
        png_path = paths.figures_dir / png_name
        assert png_path.exists()
        assert png_path.stat().st_size > 10_000
    assert paths.sensitivity_csv.exists()
    assert paths.metrics_json.exists()


def test_mlflow_sqlite_training_smoke(
    tmp_path: Path,
    synthetic_rct_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    paths = ProjectPaths.from_root(tmp_path)
    paths.ensure_dirs()
    synthetic_rct_df.to_parquet(paths.processed_parquet, index=False)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    results = train_and_evaluate_all(
        parquet_path=paths.processed_parquet,
        paths=paths,
        targets=("conversion",),
        tracking_uri=tracking_uri,
        experiment_name="test-uplift-smoke",
        seed=42,
        n_jobs=2,
    )
    assert "conversion" in results["targets"]
    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(experiment_names=["test-uplift-smoke"])
    assert len(runs) == 3
```

---

## 2. Run the Lint, Format & Zero-Warning `pytest` Quality Gate

Execute all three quality checks in Windows PowerShell `5.1` (treat Python warnings as hard errors with `-W error`):

```powershell
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pytest -W error -v
```

If `ruff` reports formatting diffs, run `uv run ruff format src tests scripts` and re-run `uv run ruff check src tests scripts`.

---

## 3. Zero-Fabrication Metric Extraction & `README.md` Population

Create `scripts/verify_and_summarize.py` to verify all local artifacts and print an exact Markdown summary directly from `reports/audit_summary.json`, `reports/metrics.json`, and `reports/budget_sensitivity.csv`:

### `scripts/verify_and_summarize.py`

```python
"""Verify local pipeline artifacts and print zero-fabrication README summary tables."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.adtech_uplift.config import ProjectPaths


def summarize_verified_artifacts(root: Path | None = None) -> str:
    """Validate outputs from Milestones 1-3 and format Markdown tables."""
    paths = ProjectPaths.from_root(root)
    if not paths.audit_json.exists():
        raise FileNotFoundError(f"Missing M1 audit report: {paths.audit_json}")
    if not paths.metrics_json.exists():
        raise FileNotFoundError(f"Missing M2/M3 metrics report: {paths.metrics_json}")
    if not paths.sensitivity_csv.exists():
        raise FileNotFoundError(f"Missing M3 sensitivity table: {paths.sensitivity_csv}")

    expected_figs = (
        "covariate_balance_smd.png",
        "qini_curves.png",
        "uplift_by_decile.png",
        "net_roi_vs_budget.png",
    )
    for fig_name in expected_figs:
        fig_path = paths.figures_dir / fig_name
        if not fig_path.exists() or fig_path.stat().st_size < 10_000:
            raise FileNotFoundError(f"Missing or incomplete figure: {fig_path}")

    audit = json.loads(paths.audit_json.read_text(encoding="utf-8"))
    metrics = json.loads(paths.metrics_json.read_text(encoding="utf-8"))
    sensitivity = pd.read_csv(paths.sensitivity_csv)

    if float(audit["max_abs_smd"]) >= 0.05:
        raise ValueError(f"Covariate balance failed threshold: {audit['max_abs_smd']:.5f}")

    opt = metrics["budget_optimization"]["optimal_cutoff"]
    best_model = metrics["budget_optimization"]["best_model"]

    lines = [
        f"Verified Audit: rows={audit['n_rows']:,}, "
        f"treatment_ratio={audit['treatment_ratio']:.4f}, "
        f"max_abs_smd={audit['max_abs_smd']:.5f}",
        "",
        "| Model | Target | Normalized AUQC | AUUC | Uplift@20% | "
        "Peak Net Profit (USD) | Optimal Budget (`b*`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    display_names = {
        "t_learner": "T-Learner",
        "x_learner": "X-Learner",
        "lightgbm_uplift": "LightGBM Uplift (`Z_TO`)",
    }

    for target in ("conversion", "visit"):
        target_dict = metrics["targets"].get(target, {})
        for key in ("t_learner", "x_learner", "lightgbm_uplift"):
            row = target_dict.get(key)
            if row is None:
                continue
            label = display_names.get(key, key)
            if target == "conversion" and key == best_model:
                profit_str = f"${opt['max_net_profit_usd']:,.2f}"
                b_star_str = f"{opt['b_star_pct']:.0f}%"
            else:
                profit_str = "—"
                b_star_str = "—"
            lines.append(
                f"| **{label}** | `{target}` | {row['auqc']:.4f} | {row['auuc']:.4f} | "
                f"{row['uplift_at_20']:.5f} | {profit_str} | {b_star_str} |"
            )

    lines.extend(
        [
            "",
            "Budget Optimization Takeaway:",
            f"- Best conversion uplift model: {metrics['budget_optimization']['best_model_label']}",
            f"- Optimal targeting cutoff b*: {opt['b_star_pct']:.0f}% "
            f"(saves {opt['spend_saved_vs_blanket_pct']:.0f}% spend vs. blanket targeting)",
            f"- Peak Net Profit: ${opt['max_net_profit_usd']:,.2f} "
            f"(ROI = {opt['roi_at_b_star_pct']:+.1f}%, "
            f"lift vs. blanket = +${opt['profit_lift_vs_blanket_usd']:,.2f})",
            "",
            "Sensitivity Grid Preview:",
            sensitivity.to_string(index=False),
        ]
    )
    return "\n".join(lines)


def main() -> None:
    print(summarize_verified_artifacts())


if __name__ == "__main__":
    main()
```

Run the verifier in PowerShell `5.1`:

```powershell
uv run python -m scripts.verify_and_summarize
```

### Update `README.md` with Verified Numbers & Embedded Charts

1. Open `README.md` and replace the `Pending local run (Milestone 4)` leaderboard rows strictly with the exact table printed by `scripts.verify_and_summarize`.
2. Replace the backticked list under `### Executive ROI Visuals` with embedded relative chart links (now valid because Milestone 3 created the PNGs):

```markdown
### Executive ROI Visuals

![Multi-Model Qini Curves](./reports/figures/qini_curves.png)

![Uplift by Decile with 95% Neyman SE](./reports/figures/uplift_by_decile.png)

![Net Profit and Net ROI vs Ad Budget](./reports/figures/net_roi_vs_budget.png)
```

3. Verify that zero `Pending local run` strings remain in `README.md` and re-run `uv run ruff check src tests scripts` and `uv run pytest -W error -v`.

---

## 4. TensorOps Portfolio & Interview Talking Points

- **Why `X-Learner` & Propensity Clipping Matter on Criteo's 85/15 RCT:** Standard `T-Learner` leaves control model `mu0` with `5.67x` fewer training rows (`~90K` vs `~510K`). `X-Learner` weights `tau0` (which relies on the dense `510K`-row `mu1` model) by `e(x) ~ 0.85`, reducing variance on sparse outcomes.
- **Why Naive Class Transformation Fails at `p = 0.85`:** Unweighted `Z = Y*W + (1-Y)*(1-W)` assumes `50/50` treatment balance and collapses to a `-0.70` bias at `85/15`; Athey–Imbens Transformed Outcome (`Z_TO`) and IPW-weighted Class Transformation recover unbiased CATE estimates.
- **Why Dual-Target Evaluation (`conversion` + `visit`) Is Essential:** At `~0.292%` conversion rate, `200K` test rows contain only `~88` control conversions. Validating model ranking on `visit` (`~4.70%`, `16x` denser signal) confirms real behavioral lift rather than conversion noise.
- **Why Qini/AUQC Beats ROC-AUC for Marketing Spend:** ROC-AUC rewards targeting **Sure Things** who would convert organically; Qini/AUQC directly measures incremental conversions above control per dollar spent.
- **Laptop-Scale Systems Discipline:** Downcasting to `float32`/`int8` (`52 B/row`), two-pass `250K` streaming (`< 150 MB` peak RSS), and `sqlite:///mlflow.db` keep the entire pipeline reproducible under `1.5 GB` RSS on a 4-core Windows laptop.

---

## 5. Milestone 4 Checklist & Definition of Done

### Checklist
- [ ] `tests/test_uplift.py` and `scripts/verify_and_summarize.py` created and passing `ruff` + `pytest -W error`.
- [ ] `README.md` populated strictly with verified local metrics and all 3 embedded ROI figures.
- [ ] `.gitignore` confirmed active via `git status --ignored` (`data/`, `mlflow.db*`, `mlruns/`, `models/`, `.venv/`, `.env` excluded).

### Milestone 4 Definition of Done (Verification Checks)

```powershell
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pytest -W error -v
uv run python -m scripts.verify_and_summarize
```

---

## 6. Final Milestone 4 Git Commit, `v1.0.0` Tag & GitHub Release Push

```powershell
Set-Location C:\Users\clain\Desktop\AdTech-Causal-Uplift-Optimizer
git status
# Confirm data/, mlflow.db*, mlruns/, models/, .venv/, and .env are NOT tracked

git add README.md START_HERE.md docs/ tests/test_uplift.py scripts/verify_and_summarize.py reports/
git status
git commit -m "docs(m4): populate executive TensorOps README with verified Criteo uplift metrics and ROI charts"
git tag -a v1.0.0 -m "Release v1.0.0: Verified Criteo v2.1 Causal Uplift & Marketing Budget Optimizer"
git push origin main --tags
git log -n 3 --oneline
gh repo view kabeerkabeerkabeer/adtech-causal-uplift-optimizer --web
```

---

[🏠 README](../README.md) · [🧭 START_HERE](../START_HERE.md) · [← Prev: M3 ROI & Optimizer](./03_roi_charts_and_budget_optimizer.md) · **M4 Portfolio Polish**
