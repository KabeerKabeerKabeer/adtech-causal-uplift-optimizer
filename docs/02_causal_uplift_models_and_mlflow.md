[🏠 README](../README.md) · [🧭 START_HERE](../START_HERE.md) · [← Prev: M1 Ingestion & Audit](./01_criteo_ingestion_and_stratified_slice.md) · **M2 Causal Uplift** · [Next: M3 ROI & Optimizer →](./03_roi_charts_and_budget_optimizer.md)

# Milestone 2 — Causal Uplift Models (`TLearner`, `XLearner`, `LightGBMUplift`) & MLflow Tracking

> **Milestone:** M2 — Stratified 60/20/20 Split, Meta-Learners, Qini/AUQC & MLflow SQLite Logging  
> **Depends On:** Milestone M1 (`data/processed/criteo_uplift_1m.parquet` and verified SMD audit)  
> **Produces:** `src/adtech_uplift/models/{__init__,learners,metrics,train}.py`, `mlflow.db`, `models/*.joblib`, `data/processed/test_predictions_{conversion,visit}.parquet`, `reports/metrics.json`  
> **Peak RAM Budget:** `< 1.5 GB` (`600K` train / `200K` val / `200K` test in `float32`, `N_JOBS=4`)

---

## 1. Causal Modeling Strategy Under 85/15 RCT Imbalance

Criteo Uplift v2.1 assigns `~85%` of users to treatment (`W = 1`) and `~15%` to control (`W = 0`), with sparse conversions (`~0.292%`) and denser visits (`~4.70%`). To benchmark model families rigorously without data leakage:

1. **Stratified 60/20/20 Split (`600K / 200K / 200K`):** Stratified jointly on `(treatment, conversion)` (`seed = 42`) so treatment share and rare conversion counts stay identical across train, validation, and test splits.
2. **`TLearner`:** Fits independent `LGBMClassifier` response models `mu1(x)` on treated and `mu0(x)` on control with validation early stopping (`30` rounds). Serves as the intuitive baseline, though `mu0` trains on `5.67x` fewer rows (`~90K` vs `~510K`).
3. **`XLearner` (Künzel et al., 2019):** Cross-fits 3-fold out-of-fold Stage-1 `LGBMClassifier` models (`mu1_oof`, `mu0_oof`) to impute counterfactual residuals `D1 = Y1 - mu0_oof(X1)` and `D0 = mu1_oof(X0) - Y0`, fits regularized Stage-2 `LGBMRegressor` CATE estimators (`tau1`, `tau0`), and combines them via 3-fold OOF `LogisticRegression` propensity `e(x)` clipped to `[0.01, 0.99]`:
   ```text
   tau(x) = e(x) * tau0(x) + (1 - e(x)) * tau1(x)
   ```
   Under `e(x) ~ 0.85`, `85%` weight flows to `tau0(x)` (which regresses `mu1(X0) - Y0` using the abundant `510K`-row `mu1` model), directly neutralizing the 85/15 sample imbalance.
4. **`LightGBMUplift` (Athey–Imbens Transformed Outcome & IPW Class Transformation):**
   - **Default (`mode="transformed_outcome"`):** Regresses on the Horvitz–Thompson transformed outcome `Y* = Y * (W - e(X)) / (e(X) * (1 - e(X)))`, whose conditional expectation equals exact CATE `tau(x)` with unbiased mean equal to the ATE.
   - **Supported (`mode="class_transformation"`):** Uses inverse-propensity sample weights `w_i = W_i / e(X_i) + (1 - W_i) / (1 - e(X_i))` on `Z = Y*W + (1 - Y)*(1 - W)` so `tau(x) = 2 * P_w(Z = 1 | X = x) - 1`.
   - **Why Naive Class Transformation Fails at `p = 0.85`:** Unweighted Jaskowski–Jaroszewicz Class Transformation assumes `P(W = 1 | X) = 0.50`. At Criteo's `p = 0.85` and `0.292%` conversion rate, `E[Z] = P(W=1)*P(Y=1|W=1) + P(W=0)*(1 - P(Y=1|W=0)) ~ 0.85*0.003 + 0.15*0.998 = 0.152`, producing `2 * E[Z] - 1 ~ -0.70` (a severe `-0.70` downward bias!). Propensity-adjusted `transformed_outcome` (and IPW-weighted `class_transformation`) eliminate that bias completely.

---

## 2. Live Windows & Python 3.12 API Safeguards

All modules below enforce verified compatibility rules for this environment:
- **LightGBM Windows DLL Preload:** Every file importing `lightgbm` executes `import sklearn` **before** `import lightgbm as lgb` so `sklearn\.libs\vcomp140.dll` and `msvcp140.dll` are preloaded even if system VC++ Redistributable is absent.
- **Zero Feature-Name Warnings:** All estimators receive `np.ndarray` (`float32`) consistently in both `.fit()` and `.predict()`/`.predict_proba()`.
- **NumPy 2.x Integration:** Uses `np.trapezoid` (never removed `np.trapz`).
- **scikit-learn 1.9+:** Calls `LogisticRegression(C=1.0, max_iter=1000, random_state=seed)` with no deprecated `penalty` or `n_jobs` arguments.
- **MLflow 3.18.0:** Logs metrics, params, and `.joblib` artifacts to `sqlite:///mlflow.db` via `mlflow.log_artifact(..., artifact_path="models")` (note: `mlflow.lightgbm.log_model` in MLflow 3.18 uses `name=` rather than deprecated `artifact_path=`).

---

## 3. Create Causal Model, Metric & Training Modules

### `src/adtech_uplift/models/__init__.py`

```python
"""Causal uplift estimators, Qini/AUQC evaluation metrics, and MLflow training."""
```

### `src/adtech_uplift/models/learners.py`

```python
"""Self-contained T-Learner, X-Learner, and LightGBM Transformed Outcome Uplift models."""

from __future__ import annotations

from typing import Literal

import sklearn  # noqa: I001  # Preload vcomp140.dll/msvcp140.dll before lightgbm on Windows
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _validate_inputs(
    X: np.ndarray,
    y: np.ndarray | None = None,
    w: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    x_arr = np.asarray(X, dtype=np.float32)
    if x_arr.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {x_arr.shape}")
    y_arr = np.asarray(y, dtype=np.float64).ravel() if y is not None else None
    w_arr = np.asarray(w, dtype=np.int8).ravel() if w is not None else None
    if y_arr is not None and len(y_arr) != len(x_arr):
        raise ValueError("X and y must have identical row counts.")
    if w_arr is not None:
        if len(w_arr) != len(x_arr):
            raise ValueError("X and w must have identical row counts.")
        unique_w = set(np.unique(w_arr).tolist())
        if not unique_w.issubset({0, 1}) or len(unique_w) < 2:
            raise ValueError(f"w must contain both 0 and 1, got {unique_w}")
    return x_arr, y_arr, w_arr


def _make_propensity_pipeline(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
        ]
    )


def _fit_oof_propensity(
    X: np.ndarray,
    w: np.ndarray,
    n_splits: int = 3,
    clip_min: float = 0.01,
    clip_max: float = 0.99,
    seed: int = 42,
) -> tuple[np.ndarray, Pipeline]:
    """Compute out-of-fold clipped propensity e(x)=P(W=1|X) and fit full model."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.empty(len(w), dtype=np.float64)
    for train_idx, val_idx in skf.split(X, w):
        pipe = _make_propensity_pipeline(seed)
        pipe.fit(X[train_idx], w[train_idx])
        oof[val_idx] = pipe.predict_proba(X[val_idx])[:, 1]
    oof = np.clip(oof, clip_min, clip_max)

    full_pipe = _make_propensity_pipeline(seed)
    full_pipe.fit(X, w)
    return oof, full_pipe


class TLearner:
    """Two-model T-Learner estimating tau(x) = P(Y=1|X,W=1) - P(Y=1|X,W=0)."""

    def __init__(
        self,
        n_estimators: int = 400,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        max_depth: int = 5,
        min_child_samples: int = 100,
        reg_lambda: float = 5.0,
        n_jobs: int = 4,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.reg_lambda = reg_lambda
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.mu1_: lgb.LGBMClassifier | None = None
        self.mu0_: lgb.LGBMClassifier | None = None

    def get_params(self) -> dict[str, int | float | str]:
        return {
            "model_type": "TLearner",
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "reg_lambda": self.reg_lambda,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
        }

    def _build_clf(self, seed_offset: int) -> lgb.LGBMClassifier:
        return lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=self.reg_lambda,
            n_jobs=self.n_jobs,
            random_state=self.random_state + seed_offset,
            verbose=-1,
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        w_val: np.ndarray | None = None,
    ) -> TLearner:
        x_arr, y_arr, w_arr = _validate_inputs(X, y, w)
        if y_arr is None or w_arr is None:
            raise ValueError("y and w must be provided to fit().")

        self.mu1_ = self._build_clf(0)
        self.mu0_ = self._build_clf(1)

        t_mask = w_arr == 1
        c_mask = w_arr == 0

        if X_val is not None and y_val is not None and w_val is not None:
            xv_arr, yv_arr, wv_arr = _validate_inputs(X_val, y_val, w_val)
            assert yv_arr is not None and wv_arr is not None
            tv_mask = wv_arr == 1
            cv_mask = wv_arr == 0
            if np.any(tv_mask) and np.sum(yv_arr[tv_mask]) > 0:
                self.mu1_.fit(
                    x_arr[t_mask],
                    y_arr[t_mask].astype(np.int8),
                    eval_set=[(xv_arr[tv_mask], yv_arr[tv_mask].astype(np.int8))],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
                self.mu1_.fit(x_arr[t_mask], y_arr[t_mask].astype(np.int8))

            if np.any(cv_mask) and np.sum(yv_arr[cv_mask]) > 0:
                self.mu0_.fit(
                    x_arr[c_mask],
                    y_arr[c_mask].astype(np.int8),
                    eval_set=[(xv_arr[cv_mask], yv_arr[cv_mask].astype(np.int8))],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
                self.mu0_.fit(x_arr[c_mask], y_arr[c_mask].astype(np.int8))
        else:
            self.mu1_.fit(x_arr[t_mask], y_arr[t_mask].astype(np.int8))
            self.mu0_.fit(x_arr[c_mask], y_arr[c_mask].astype(np.int8))

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.mu1_ is None or self.mu0_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        x_arr, _, _ = _validate_inputs(X)
        p1 = self.mu1_.predict_proba(x_arr)[:, 1]
        p0 = self.mu0_.predict_proba(x_arr)[:, 1]
        return (p1 - p0).astype(np.float64)


class XLearner:
    """Kunzel et al. (2019) X-Learner with OOF Stage-1 imputation and clipped propensity."""

    def __init__(
        self,
        n_estimators: int = 350,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        max_depth: int = 5,
        min_child_samples: int = 100,
        reg_lambda: float = 10.0,
        n_splits: int = 3,
        clip_min: float = 0.01,
        clip_max: float = 0.99,
        n_jobs: int = 4,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.reg_lambda = reg_lambda
        self.n_splits = n_splits
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.tau1_: lgb.LGBMRegressor | None = None
        self.tau0_: lgb.LGBMRegressor | None = None
        self.propensity_model_: Pipeline | None = None

    def get_params(self) -> dict[str, int | float | str]:
        return {
            "model_type": "XLearner",
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "reg_lambda": self.reg_lambda,
            "n_splits": self.n_splits,
            "clip_min": self.clip_min,
            "clip_max": self.clip_max,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
        }

    def _build_clf(self, seed_offset: int) -> lgb.LGBMClassifier:
        return lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=self.reg_lambda,
            n_jobs=self.n_jobs,
            random_state=self.random_state + seed_offset,
            verbose=-1,
        )

    def _build_reg(self, seed_offset: int) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=min(self.num_leaves, 15),
            max_depth=min(self.max_depth, 4),
            min_child_samples=max(self.min_child_samples, 150),
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=self.reg_lambda * 2.0,
            n_jobs=self.n_jobs,
            random_state=self.random_state + seed_offset,
            verbose=-1,
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        w_val: np.ndarray | None = None,
    ) -> XLearner:
        del X_val, y_val, w_val
        x_arr, y_arr, w_arr = _validate_inputs(X, y, w)
        if y_arr is None or w_arr is None:
            raise ValueError("y and w must be provided to fit().")

        _, self.propensity_model_ = _fit_oof_propensity(
            x_arr,
            w_arr,
            n_splits=self.n_splits,
            clip_min=self.clip_min,
            clip_max=self.clip_max,
            seed=self.random_state,
        )

        # Stage 1 (OOF cross-fitted): estimate mu0(X_treated) and mu1(X_control)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        strat = (w_arr.astype(np.int8) * 2) + y_arr.astype(np.int8)
        mu0_oof = np.zeros(len(x_arr), dtype=np.float64)
        mu1_oof = np.zeros(len(x_arr), dtype=np.float64)

        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(x_arr, strat)):
            x_tr, y_tr, w_tr = x_arr[tr_idx], y_arr[tr_idx], w_arr[tr_idx]
            x_va = x_arr[va_idx]

            clf1 = self._build_clf(10 + fold_idx)
            clf1.fit(x_tr[w_tr == 1], y_tr[w_tr == 1].astype(np.int8))
            mu1_oof[va_idx] = clf1.predict_proba(x_va)[:, 1]

            clf0 = self._build_clf(20 + fold_idx)
            clf0.fit(x_tr[w_tr == 0], y_tr[w_tr == 0].astype(np.int8))
            mu0_oof[va_idx] = clf0.predict_proba(x_va)[:, 1]

        # Stage 2: Impute counterfactual residuals and fit CATE regressors
        t_mask = w_arr == 1
        c_mask = w_arr == 0
        d1 = y_arr[t_mask] - mu0_oof[t_mask]
        d0 = mu1_oof[c_mask] - y_arr[c_mask]

        self.tau1_ = self._build_reg(30)
        self.tau0_ = self._build_reg(40)
        self.tau1_.fit(x_arr[t_mask], d1)
        self.tau0_.fit(x_arr[c_mask], d0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.tau1_ is None or self.tau0_ is None or self.propensity_model_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        x_arr, _, _ = _validate_inputs(X)
        e_hat = np.clip(
            self.propensity_model_.predict_proba(x_arr)[:, 1],
            self.clip_min,
            self.clip_max,
        )
        t1 = self.tau1_.predict(x_arr)
        t0 = self.tau0_.predict(x_arr)
        return (e_hat * t0 + (1.0 - e_hat) * t1).astype(np.float64)


class LightGBMUplift:
    """Single-model LightGBM Uplift via Transformed Outcome or IPW Class Transformation."""

    def __init__(
        self,
        mode: Literal["transformed_outcome", "class_transformation"] = "transformed_outcome",
        n_estimators: int = 400,
        learning_rate: float = 0.03,
        num_leaves: int = 15,
        max_depth: int = 4,
        min_child_samples: int = 200,
        reg_lambda: float = 20.0,
        n_splits: int = 3,
        clip_min: float = 0.01,
        clip_max: float = 0.99,
        n_jobs: int = 4,
        random_state: int = 42,
    ) -> None:
        if mode not in ("transformed_outcome", "class_transformation"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.reg_lambda = reg_lambda
        self.n_splits = n_splits
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.model_: lgb.LGBMRegressor | lgb.LGBMClassifier | None = None

    def get_params(self) -> dict[str, int | float | str]:
        return {
            "model_type": "LightGBMUplift",
            "mode": self.mode,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "reg_lambda": self.reg_lambda,
            "n_splits": self.n_splits,
            "clip_min": self.clip_min,
            "clip_max": self.clip_max,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
        }

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        w_val: np.ndarray | None = None,
    ) -> LightGBMUplift:
        del X_val, y_val, w_val
        x_arr, y_arr, w_arr = _validate_inputs(X, y, w)
        if y_arr is None or w_arr is None:
            raise ValueError("y and w must be provided to fit().")

        e_oof, _ = _fit_oof_propensity(
            x_arr,
            w_arr,
            n_splits=self.n_splits,
            clip_min=self.clip_min,
            clip_max=self.clip_max,
            seed=self.random_state,
        )

        if self.mode == "transformed_outcome":
            w_float = w_arr.astype(np.float64)
            y_star = y_arr * ((w_float - e_oof) / (e_oof * (1.0 - e_oof)))
            reg = lgb.LGBMRegressor(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                max_depth=self.max_depth,
                min_child_samples=self.min_child_samples,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=self.reg_lambda,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
                verbose=-1,
            )
            reg.fit(x_arr, y_star)
            self.model_ = reg
        else:
            # IPW-balanced Jaskowski-Jaroszewicz Class Transformation
            w_float = w_arr.astype(np.float64)
            z = ((y_arr * w_float) + ((1.0 - y_arr) * (1.0 - w_float))).astype(np.int8)
            sample_weight = np.where(w_arr == 1, 1.0 / (2.0 * e_oof), 1.0 / (2.0 * (1.0 - e_oof)))
            clf = lgb.LGBMClassifier(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                max_depth=self.max_depth,
                min_child_samples=self.min_child_samples,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=self.reg_lambda,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
                verbose=-1,
            )
            clf.fit(x_arr, z, sample_weight=sample_weight)
            self.model_ = clf
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        x_arr, _, _ = _validate_inputs(X)
        if self.mode == "transformed_outcome":
            return np.asarray(self.model_.predict(x_arr), dtype=np.float64)
        prob_z = self.model_.predict_proba(x_arr)[:, 1]
        return (2.0 * prob_z - 1.0).astype(np.float64)
```

### `src/adtech_uplift/models/metrics.py`

```python
"""Exact Qini, AUQC, AUUC, Uplift@k, and Decile Uplift metrics with 0-div and tie guards."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_metric_arrays(
    y_true: np.ndarray,
    uplift_pred: np.ndarray,
    treatment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    u = np.asarray(uplift_pred, dtype=np.float64).ravel()
    w = np.asarray(treatment, dtype=np.int8).ravel()
    if len(y) == 0 or not (len(y) == len(u) == len(w)):
        raise ValueError("y_true, uplift_pred, and treatment must have equal non-zero lengths.")
    if not np.all(np.isfinite(u)):
        raise ValueError("uplift_pred contains non-finite values.")
    return y, u, w


def _rank_order(u: np.ndarray, seed: int = 42) -> np.ndarray:
    """Sort indices descending by uplift, breaking fully constant predictions neutrally."""
    if len(u) > 1 and float(np.std(u)) < 1e-12:
        rng = np.random.default_rng(seed)
        return rng.permutation(len(u))
    return np.argsort(-u, kind="mergesort")


def qini_curve(
    y_true: np.ndarray,
    uplift_pred: np.ndarray,
    treatment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (x_fraction, qini_values) with zero-division and constant-tie guards."""
    y, u, w = _validate_metric_arrays(y_true, uplift_pred, treatment)
    order = _rank_order(u)
    y_s = y[order]
    w_s = w[order]

    n_t = np.cumsum(w_s, dtype=np.float64)
    n_c = np.cumsum(1 - w_s, dtype=np.float64)
    y_t = np.cumsum(y_s * w_s, dtype=np.float64)
    y_c = np.cumsum(y_s * (1 - w_s), dtype=np.float64)

    valid = (n_t > 0) & (n_c > 0)
    ratio = np.divide(n_t, n_c, out=np.zeros_like(n_t, dtype=np.float64), where=valid)
    q_vals = np.where(valid, y_t - (y_c * ratio), 0.0)

    n = len(y)
    x_frac = np.concatenate(([0.0], np.arange(1, n + 1, dtype=np.float64) / float(n)))
    q_curve = np.concatenate(([0.0], q_vals))
    return x_frac, q_curve


def perfect_qini_curve(
    y_true: np.ndarray,
    treatment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute theoretical Oracle Qini curve (negative_effect=True)."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    w = np.asarray(treatment, dtype=np.int8).ravel()
    oracle_score = (y * w) - (y * (1 - w))
    return qini_curve(y, oracle_score, w)


def uplift_curve(
    y_true: np.ndarray,
    uplift_pred: np.ndarray,
    treatment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cumulative Uplift curve (rate_t - rate_c) * (n_t + n_c)."""
    y, u, w = _validate_metric_arrays(y_true, uplift_pred, treatment)
    order = _rank_order(u)
    y_s = y[order]
    w_s = w[order]

    n_t = np.cumsum(w_s, dtype=np.float64)
    n_c = np.cumsum(1 - w_s, dtype=np.float64)
    y_t = np.cumsum(y_s * w_s, dtype=np.float64)
    y_c = np.cumsum(y_s * (1 - w_s), dtype=np.float64)

    rate_t = np.divide(y_t, n_t, out=np.zeros_like(y_t, dtype=np.float64), where=n_t > 0)
    rate_c = np.divide(y_c, n_c, out=np.zeros_like(y_c, dtype=np.float64), where=n_c > 0)
    valid = (n_t > 0) & (n_c > 0)
    u_vals = np.where(valid, (rate_t - rate_c) * (n_t + n_c), 0.0)

    n = len(y)
    x_frac = np.concatenate(([0.0], np.arange(1, n + 1, dtype=np.float64) / float(n)))
    u_curve = np.concatenate(([0.0], u_vals))
    return x_frac, u_curve


def uplift_at_k(
    y_true: np.ndarray,
    uplift_pred: np.ndarray,
    treatment: np.ndarray,
    k: float = 0.1,
) -> float:
    """Compute observed treatment-minus-control uplift in the top k fraction."""
    if not (0.0 < k <= 1.0):
        raise ValueError(f"k must be in (0, 1], got {k}")
    y, u, w = _validate_metric_arrays(y_true, uplift_pred, treatment)
    m = max(1, int(round(k * len(y))))
    top_idx = _rank_order(u)[:m]
    y_top = y[top_idx]
    w_top = w[top_idx]
    n_t = int(np.sum(w_top == 1))
    n_c = int(np.sum(w_top == 0))
    if n_t == 0 or n_c == 0:
        return 0.0
    return float(np.mean(y_top[w_top == 1]) - np.mean(y_top[w_top == 0]))


def compute_uplift_metrics(
    y_true: np.ndarray,
    uplift_pred: np.ndarray,
    treatment: np.ndarray,
) -> dict[str, float]:
    """Compute normalized AUQC, raw Qini excess AUC, normalized AUUC, and Uplift@k."""
    y, u, w = _validate_metric_arrays(y_true, uplift_pred, treatment)
    n_t = int(np.sum(w == 1))
    n_c = int(np.sum(w == 0))
    if n_t == 0 or n_c == 0:
        return {
            "auqc": 0.0,
            "qini_auc_raw": 0.0,
            "auuc": 0.0,
            "uplift_at_10": 0.0,
            "uplift_at_20": 0.0,
            "uplift_at_30": 0.0,
            "ate_test": 0.0,
        }

    x_q, q_m = qini_curve(y, u, w)
    x_p, q_p = perfect_qini_curve(y, w)

    area_model = float(np.trapezoid(q_m, x_q))
    area_random = 0.5 * float(q_m[-1])
    area_perfect = float(np.trapezoid(q_p, x_p))

    denom_q = area_perfect - area_random
    auqc = float((area_model - area_random) / denom_q) if abs(denom_q) >= 1e-12 else 0.0

    x_u, u_m = uplift_curve(y, u, w)
    oracle_score = (y * w) - (y * (1 - w))
    x_up, u_p = uplift_curve(y, oracle_score, w)
    area_u_model = float(np.trapezoid(u_m, x_u))
    area_u_random = 0.5 * float(u_m[-1])
    area_u_perfect = float(np.trapezoid(u_p, x_up))
    denom_u = area_u_perfect - area_u_random
    auuc = float((area_u_model - area_u_random) / denom_u) if abs(denom_u) >= 1e-12 else 0.0

    ate_test = float(np.mean(y[w == 1]) - np.mean(y[w == 0]))

    return {
        "auqc": auqc,
        "qini_auc_raw": float(area_model - area_random),
        "auuc": auuc,
        "uplift_at_10": uplift_at_k(y, u, w, k=0.10),
        "uplift_at_20": uplift_at_k(y, u, w, k=0.20),
        "uplift_at_30": uplift_at_k(y, u, w, k=0.30),
        "ate_test": ate_test,
    }


def compute_uplift_by_decile(
    y_true: np.ndarray,
    uplift_pred: np.ndarray,
    treatment: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute observed uplift and 95% Neyman SE per predicted uplift decile (1=highest)."""
    y, u, w = _validate_metric_arrays(y_true, uplift_pred, treatment)
    if len(y) < n_bins:
        raise ValueError(f"Need at least {n_bins} samples to form {n_bins} bins, got {len(y)}.")

    if float(np.std(u)) < 1e-12:
        rng = np.random.default_rng(42)
        tie_key = rng.random(len(u))
        ranks = pd.Series(tie_key).rank(method="first", ascending=False)
    else:
        ranks = pd.Series(u).rank(method="first", ascending=False)
    decile_labels = pd.qcut(ranks, q=n_bins, labels=False).to_numpy(dtype=np.int64) + 1

    records: list[dict[str, float | int]] = []
    for decile in range(1, n_bins + 1):
        mask = decile_labels == decile
        yb = y[mask]
        wb = w[mask]
        ub = u[mask]
        yt = yb[wb == 1]
        yc = yb[wb == 0]
        nt = int(len(yt))
        nc = int(len(yc))
        rate_t = float(np.mean(yt)) if nt > 0 else 0.0
        rate_c = float(np.mean(yc)) if nc > 0 else 0.0
        uplift = (rate_t - rate_c) if (nt > 0 and nc > 0) else 0.0
        var_t = float(np.var(yt, ddof=1)) if nt > 1 else 0.0
        var_c = float(np.var(yc, ddof=1)) if nc > 1 else 0.0
        se = float(np.sqrt((var_t / nt if nt > 0 else 0.0) + (var_c / nc if nc > 0 else 0.0)))
        records.append(
            {
                "decile": decile,
                "n_total": int(np.sum(mask)),
                "n_treat": nt,
                "n_ctrl": nc,
                "mean_pred_uplift": float(np.mean(ub)),
                "rate_treat": rate_t,
                "rate_ctrl": rate_c,
                "uplift": uplift,
                "se": se,
                "ci95": 1.96 * se,
            }
        )
    return pd.DataFrame(records)
```

### `src/adtech_uplift/models/train.py`

```python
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
    strat = (df["treatment"].to_numpy(dtype=np.int8) * 2) + df["conversion"].to_numpy(
        dtype=np.int8
    )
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
```

---

## 4. Execute Causal Model Training & Inspect MLflow Runs (PowerShell 5.1)

```powershell
uv run python -m src.adtech_uplift.models.train
```

Expect `6` logged runs (`3 models x 2 targets`) inside `mlflow.db` (`~2–4 minutes` on 4C/8T i7-10510U). Launch the optional local UI to inspect runs:

```powershell
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## 5. Milestone 2 Checklist & Definition of Done

### Checklist
- [ ] `src/adtech_uplift/models/{__init__,learners,metrics,train}.py` created cleanly with `import sklearn` before `import lightgbm`.
- [ ] Stratified `600K / 200K / 200K` split verified.
- [ ] All 6 MLflow runs logged to `sqlite:///mlflow.db` for `conversion` and `visit`.
- [ ] `data/processed/test_predictions_conversion.parquet`, `data/processed/test_predictions_visit.parquet`, and `reports/metrics.json` saved.

### Milestone 2 Definition of Done (Verification Checks)

```powershell
uv run python -c "import json, mlflow; m=json.load(open('reports/metrics.json')); assert set(m['targets'].keys())=={'conversion','visit'}; assert set(m['targets']['conversion'].keys())=={'t_learner','x_learner','lightgbm_uplift'}; mlflow.set_tracking_uri('sqlite:///mlflow.db'); runs=mlflow.search_runs(experiment_names=['criteo-causal-uplift']); assert len(runs) >= 6; print('M2_OK', len(runs), m['split_sizes'])"
```

---

## 6. Milestone 2 Git & GitHub Checkpoint (Side-by-Side)

Verify `mlflow.db*`, `mlruns/`, `models/`, and `data/` are ignored before committing:

```powershell
git status
# Confirm mlflow.db, mlruns/, models/, and data/ do NOT appear under Untracked files

git add src/adtech_uplift/models/ reports/metrics.json
git status
git commit -m "feat(m2): implement TLearner, XLearner, LightGBMUplift, Qini/AUQC metrics, and MLflow tracking"
git push origin main
git log -n 2 --oneline
```

---

[🏠 README](../README.md) · [🧭 START_HERE](../START_HERE.md) · [← Prev: M1 Ingestion & Audit](./01_criteo_ingestion_and_stratified_slice.md) · **M2 Causal Uplift** · [Next: M3 ROI & Optimizer →](./03_roi_charts_and_budget_optimizer.md)
