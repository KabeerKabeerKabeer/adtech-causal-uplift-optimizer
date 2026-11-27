"""Stratified 60/20/20 split, multi-target model training, and MLflow 3.18.0 logging."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.adtech_uplift.config import (
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_MLFLOW_URI,
    DEFAULT_N_JOBS,
    DEFAULT_SEED,
    FEATURE_COLS,
    ProjectPaths,
)
from src.adtech_uplift.data.ingest import load_processed_slice
from src.adtech_uplift.models.learners import LightGBMUplift, TLearner, XLearner
from src.adtech_uplift.models.metrics import compute_uplift_metrics


def stratified_60_20_20_split(
    df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into 60% train / 20% val / 20% test preserving (treatment, conversion)."""
    strat = (df["treatment"].to_numpy(dtype=np.int8) * 2) + df["conversion"].to_numpy(dtype=np.int8)
    _, counts = np.unique(strat, return_counts=True)
    strat_arg = strat if np.all(counts >= 5) else df["treatment"].to_numpy(dtype=np.int8)

    train_df, temp_df = train_test_split(
        df,
        test_size=0.40,
        stratify=strat_arg,
        random_state=seed,
    )

    temp_strat = (temp_df["treatment"].to_numpy(dtype=np.int8) * 2) + temp_df[
        "conversion"
    ].to_numpy(dtype=np.int8)
    _, temp_counts = np.unique(temp_strat, return_counts=True)
    temp_strat_arg = (
        temp_strat if np.all(temp_counts >= 2) else temp_df["treatment"].to_numpy(dtype=np.int8)
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_strat_arg,
        random_state=seed,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def build_estimators(
    seed: int = DEFAULT_SEED,
    n_jobs: int = DEFAULT_N_JOBS,
) -> dict[str, TLearner | XLearner | LightGBMUplift]:
    """Instantiate the three causal uplift estimators."""
    return {
        "t_learner": TLearner(n_jobs=n_jobs, random_state=seed),
        "x_learner": XLearner(n_jobs=n_jobs, random_state=seed),
        "lightgbm_uplift": LightGBMUplift(
            mode="transformed_outcome",
            n_jobs=n_jobs,
            random_state=seed,
        ),
    }


def train_and_evaluate_all(
    parquet_path: Path,
    paths: ProjectPaths,
    targets: Sequence[str] = ("conversion", "visit"),
    tracking_uri: str = DEFAULT_MLFLOW_URI,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    seed: int = DEFAULT_SEED,
    n_jobs: int = DEFAULT_N_JOBS,
) -> dict[str, object]:
    """Train all 3 uplift models on conversion and visit targets with MLflow tracking."""
    paths.ensure_dirs()
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    df = load_processed_slice(parquet_path)
    train_df, val_df, test_df = stratified_60_20_20_split(df, seed=seed)

    x_train = train_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    w_train = train_df["treatment"].to_numpy(dtype=np.int8)
    x_val = val_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    w_val = val_df["treatment"].to_numpy(dtype=np.int8)
    x_test = test_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    w_test = test_df["treatment"].to_numpy(dtype=np.int8)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    targets_results: dict[str, dict[str, dict[str, float | str]]] = {}

    for target in targets:
        y_train = train_df[target].to_numpy(dtype=np.int8)
        y_val = val_df[target].to_numpy(dtype=np.int8)
        y_test = test_df[target].to_numpy(dtype=np.int8)

        pred_df = pd.DataFrame(
            {
                "treatment": w_test,
                target: y_test,
            }
        )
        target_metrics: dict[str, dict[str, float | str]] = {}

        for model_key, estimator in build_estimators(seed=seed, n_jobs=n_jobs).items():
            with mlflow.start_run(run_name=f"{target}__{model_key}") as run:
                t0 = time.perf_counter()
                estimator.fit(x_train, y_train, w_train, X_val=x_val, y_val=y_val, w_val=w_val)
                train_seconds = time.perf_counter() - t0

                t1 = time.perf_counter()
                preds = estimator.predict(x_test)
                predict_seconds = time.perf_counter() - t1

                metrics = compute_uplift_metrics(y_test, preds, w_test)
                metrics["train_seconds"] = round(train_seconds, 3)
                metrics["predict_seconds"] = round(predict_seconds, 3)

                params = estimator.get_params()
                params.update(
                    {
                        "target": target,
                        "train_rows": len(train_df),
                        "val_rows": len(val_df),
                        "test_rows": len(test_df),
                        "n_features": len(FEATURE_COLS),
                        "seed": seed,
                    }
                )
                mlflow.log_params(params)
                mlflow.log_metrics(metrics)

                model_artifact = paths.models_dir / f"{target}_{model_key}.joblib"
                joblib.dump(estimator, model_artifact)
                mlflow.log_artifact(str(model_artifact), artifact_path="models")

                pred_df[model_key] = preds.astype(np.float64)
                target_metrics[model_key] = {
                    **metrics,
                    "mlflow_run_id": run.info.run_id,
                }
                print(
                    f"[{target} | {model_key}] AUQC={metrics['auqc']:.4f} | "
                    f"Uplift@10%={metrics['uplift_at_10']:.5f} | {train_seconds:.1f}s"
                )

        pred_out = paths.test_predictions_parquet(target)
        pred_df.to_parquet(pred_out, index=False, compression="zstd")
        targets_results[target] = target_metrics

    all_results: dict[str, object] = {
        "split_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "targets": targets_results,
    }
    paths.metrics_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train causal uplift models and log to MLflow.")
    parser.add_argument("--parquet", type=Path, default=None)
    parser.add_argument("--tracking-uri", type=str, default=DEFAULT_MLFLOW_URI)
    parser.add_argument("--experiment", type=str, default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-jobs", type=int, default=DEFAULT_N_JOBS)
    args = parser.parse_args()

    paths = ProjectPaths.from_root()
    train_and_evaluate_all(
        parquet_path=args.parquet or paths.processed_parquet,
        paths=paths,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )


if __name__ == "__main__":
    main()
