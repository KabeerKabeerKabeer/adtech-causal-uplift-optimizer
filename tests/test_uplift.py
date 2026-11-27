"""Unit, causal-metric, serving-API, and synthetic E2E tests (offline, CPU-only)."""

from __future__ import annotations

import gzip
from pathlib import Path

import sklearn  # noqa: F401, I001  # isort: skip  # Preload VC++ DLLs before lightgbm on Windows
import mlflow
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.adtech_uplift.config import ALL_COLS, BINARY_COLS, FEATURE_COLS, ProjectPaths
from src.adtech_uplift.data.audit import compute_ate_summary, compute_covariate_balance
from src.adtech_uplift.data.ingest import load_processed_slice, stream_stratified_slice
from src.adtech_uplift.models.learners import (
    LightGBMUplift,
    PropensityBaseline,
    TLearner,
    XLearner,
)
from src.adtech_uplift.models.metrics import (
    compute_calibration_error,
    compute_late_and_exposure_summary,
    compute_qini_permutation_importance,
    compute_uplift_by_decile,
    compute_uplift_metrics,
    qini_curve,
)
from src.adtech_uplift.models.train import stratified_60_20_20_split, train_and_evaluate_all
from src.adtech_uplift.optimization.budget import (
    evaluate_frozen_policy_with_bootstrap,
    find_optimal_budget,
    simulate_budget_curve,
)
from src.adtech_uplift.optimization.charts import generate_all_charts
from src.adtech_uplift.serving.api import ServingPolicy, create_app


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
    exposure = (w & rng.binomial(1, 0.35, size=n_rows)).astype(np.int8)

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

    late = compute_late_and_exposure_summary(
        synthetic_rct_df["conversion"].to_numpy(),
        synthetic_rct_df["treatment"].to_numpy(),
        synthetic_rct_df["exposure"].to_numpy(),
    )
    assert late["exposure_rate_ctrl"] == 0.0
    assert 0.25 <= late["compliance_first_stage"] <= 0.45
    assert abs(late["wald_late"] - (late["itt_ate"] / late["compliance_first_stage"])) < 1e-12


def test_uplift_learners_and_propensity_baseline(synthetic_rct_df: pd.DataFrame) -> None:
    train_df, val_df, test_df = stratified_60_20_20_split(synthetic_rct_df, seed=42)
    assert len(train_df) + len(val_df) + len(test_df) == len(synthetic_rct_df)

    x_tr = train_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_tr = train_df["conversion"].to_numpy(dtype=np.int8)
    w_tr = train_df["treatment"].to_numpy(dtype=np.int8)
    x_va = val_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_va = val_df["conversion"].to_numpy(dtype=np.int8)
    w_va = val_df["treatment"].to_numpy(dtype=np.int8)
    x_te = test_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_te = test_df["conversion"].to_numpy(dtype=np.int8)
    w_te = test_df["treatment"].to_numpy(dtype=np.int8)

    prop = PropensityBaseline(n_estimators=40, min_child_samples=20, n_jobs=2, random_state=42)
    prop.fit(x_tr, y_tr, w_tr, X_val=x_va, y_val=y_va, w_val=w_va)
    prop_preds = prop.predict(x_te)
    assert prop_preds.shape == (len(x_te),)
    assert np.all((prop_preds >= 0.0) & (prop_preds <= 1.0))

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

    imp_df = compute_qini_permutation_importance(
        estimator=estimators[0],
        X=x_te,
        y_true=y_te,
        treatment=w_te,
        feature_names=FEATURE_COLS,
        n_repeats=2,
        seed=42,
    )
    assert len(imp_df) == 12
    assert imp_df.iloc[0]["feature"] == "f0"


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
    assert np.all(q_vals[:6] == 0.0)

    metrics = compute_uplift_metrics(y_true, uplift_pred, treatment)
    for val in metrics.values():
        assert np.isfinite(val)

    decile_df = compute_uplift_by_decile(y_true, uplift_pred, treatment, n_bins=10)
    assert len(decile_df) == 10
    assert np.all(np.isfinite(decile_df["uplift"]))
    assert np.all(np.isfinite(decile_df["se"]))
    cal = compute_calibration_error(decile_df)
    assert cal["decile_calibration_rmse"] >= 0.0


def test_constant_prediction_ties_and_single_arm_guard() -> None:
    y_sorted = np.array([1] * 25 + [0] * 25 + [0] * 25 + [1] * 25, dtype=np.int8)
    w_sorted = np.array([1] * 50 + [0] * 50, dtype=np.int8)
    const_pred = np.ones(100, dtype=np.float64) * 0.05

    metrics = compute_uplift_metrics(y_sorted, const_pred, w_sorted)
    assert abs(metrics["auqc"]) < 0.50

    deciles = compute_uplift_by_decile(y_sorted, const_pred, w_sorted, n_bins=10)
    assert len(deciles) == 10
    assert np.all(np.isfinite(deciles["uplift"]))

    all_treated_metrics = compute_uplift_metrics(
        np.ones(20, dtype=np.int8),
        np.linspace(0.1, 0.9, num=20),
        np.ones(20, dtype=np.int8),
    )
    assert all(val == 0.0 for val in all_treated_metrics.values())


def test_zero_leakage_budget_optimizer_bootstrap_and_charts(
    tmp_path: Path,
    synthetic_rct_df: pd.DataFrame,
) -> None:
    paths = ProjectPaths.from_root(tmp_path)
    paths.ensure_dirs()

    rng = np.random.default_rng(42)
    preds = synthetic_rct_df["f0"].to_numpy(dtype=np.float64) * 0.02 + rng.normal(
        0.0, 0.001, size=len(synthetic_rct_df)
    )
    pred_df = pd.DataFrame(
        {
            "treatment": synthetic_rct_df["treatment"].to_numpy(dtype=np.int8),
            "exposure": synthetic_rct_df["exposure"].to_numpy(dtype=np.int8),
            "conversion": synthetic_rct_df["conversion"].to_numpy(dtype=np.int8),
            "propensity_baseline": np.clip(preds + 0.1, 0.0, 1.0),
            "t_learner": preds * 0.9,
            "x_learner": preds,
            "lightgbm_uplift": preds * 0.85,
        }
    )
    val_df = pred_df.iloc[:1500].reset_index(drop=True)
    test_df = pred_df.iloc[1500:].reset_index(drop=True)

    budget_df = simulate_budget_curve(
        y_true=val_df["conversion"].to_numpy(),
        uplift_pred=val_df["x_learner"].to_numpy(),
        treatment=val_df["treatment"].to_numpy(),
        exposure=val_df["exposure"].to_numpy(),
        campaign_size=100_000,
        ad_cost_per_user=0.50,
        conversion_value=50.0,
    )
    opt = find_optimal_budget(budget_df)
    assert 0.05 <= opt["b_star"] <= 1.0
    assert "cpm_net_profit_usd" in budget_df.columns

    boot = evaluate_frozen_policy_with_bootstrap(
        y_true=test_df["conversion"].to_numpy(),
        uplift_pred=test_df["x_learner"].to_numpy(),
        treatment=test_df["treatment"].to_numpy(),
        exposure=test_df["exposure"].to_numpy(),
        b_star=opt["b_star"],
        campaign_size=100_000,
        ad_cost_per_user=0.50,
        conversion_value=50.0,
        n_bootstrap=200,
    )
    assert boot["net_profit_ci95_low_usd"] <= boot["max_net_profit_usd"]
    assert boot["max_net_profit_usd"] <= boot["net_profit_ci95_high_usd"]
    assert "cpm_net_profit_at_b_star_usd" in boot

    summary = generate_all_charts(
        pred_df=test_df,
        val_pred_df=val_df,
        paths=paths,
        target="conversion",
        campaign_size=100_000,
        ad_cost_per_user=0.50,
        conversion_value=50.0,
    )
    assert summary["selection_split"] == "validation"

    for png_name in ("qini_curves.png", "uplift_by_decile.png", "net_roi_vs_budget.png"):
        png_path = paths.figures_dir / png_name
        assert png_path.exists()
        assert png_path.stat().st_size > 10_000
    assert paths.sensitivity_csv.exists()
    assert paths.metrics_json.exists()


def test_fastapi_bidding_service(synthetic_rct_df: pd.DataFrame) -> None:
    x = synthetic_rct_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = synthetic_rct_df["conversion"].to_numpy(dtype=np.int8)
    w = synthetic_rct_df["treatment"].to_numpy(dtype=np.int8)
    model = TLearner(n_estimators=20, min_child_samples=20, n_jobs=2, random_state=42).fit(x, y, w)

    policy = ServingPolicy(
        model_name="T-Learner",
        optimal_budget_fraction=0.10,
        tau_threshold=0.002,
        ad_cost_usd=0.08,
        conversion_value_usd=50.0,
    )
    client = TestClient(create_app(model=model, policy=policy))

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    assert health_data["model_name"] == "T-Learner"

    payload = {
        "users": [
            {col: float(x[0, i]) for i, col in enumerate(FEATURE_COLS)},
            {col: float(x[1, i]) for i, col in enumerate(FEATURE_COLS)},
        ]
    }
    score_resp = client.post("/score", json=payload)
    assert score_resp.status_code == 200
    body = score_resp.json()
    assert body["n_users"] == 2
    assert len(body["decisions"]) == 2
    assert body["latency_ms"] >= 0.0
    for dec in body["decisions"]:
        assert dec["max_profitable_bid_usd"] >= 0.0
        assert isinstance(dec["should_target"], bool)


@pytest.mark.filterwarnings(
    "ignore:The ``noload`` loader strategy is deprecated:sqlalchemy.exc.SADeprecationWarning"
)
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
        compute_importance=True,
    )
    assert "conversion" in results["targets"]
    assert paths.val_predictions_parquet("conversion").exists()
    assert paths.test_predictions_parquet("conversion").exists()
    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(experiment_names=["test-uplift-smoke"])
    assert len(runs) == 4
