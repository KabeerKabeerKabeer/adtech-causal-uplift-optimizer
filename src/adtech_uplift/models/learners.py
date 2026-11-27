"""Causal uplift estimators (T-Learner, X-Learner, LightGBM Uplift) & Propensity Baseline."""

from __future__ import annotations

from typing import Literal

import sklearn  # noqa: F401, I001  # isort: skip  # Preload VC++ DLLs before lightgbm on Windows
import lightgbm as lgb  # isort: skip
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


class PropensityBaseline:
    """Conventional non-causal baseline predicting P(Y=1|X) ignoring treatment."""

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
        self.model_: lgb.LGBMClassifier | None = None

    def get_params(self) -> dict[str, int | float | str]:
        return {
            "model_type": "PropensityBaseline",
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "reg_lambda": self.reg_lambda,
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
    ) -> PropensityBaseline:
        del w_val
        x_arr, y_arr, _ = _validate_inputs(X, y, w)
        if y_arr is None:
            raise ValueError("y must be provided to fit().")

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
        if X_val is not None and y_val is not None:
            xv_arr, yv_arr, _ = _validate_inputs(X_val, y_val)
            assert yv_arr is not None
            if np.sum(yv_arr) > 0:
                clf.fit(
                    x_arr,
                    y_arr.astype(np.int8),
                    eval_X=xv_arr,
                    eval_y=yv_arr.astype(np.int8),
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
                clf.fit(x_arr, y_arr.astype(np.int8))
        else:
            clf.fit(x_arr, y_arr.astype(np.int8))

        self.model_ = clf
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        x_arr, _, _ = _validate_inputs(X)
        return self.model_.predict_proba(x_arr)[:, 1].astype(np.float64)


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
                    eval_X=xv_arr[tv_mask],
                    eval_y=yv_arr[tv_mask].astype(np.int8),
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
                self.mu1_.fit(x_arr[t_mask], y_arr[t_mask].astype(np.int8))

            if np.any(cv_mask) and np.sum(yv_arr[cv_mask]) > 0:
                self.mu0_.fit(
                    x_arr[c_mask],
                    y_arr[c_mask].astype(np.int8),
                    eval_X=xv_arr[cv_mask],
                    eval_y=yv_arr[cv_mask].astype(np.int8),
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
    """Kunzel et al. (2019) X-Learner with OOF Stage-1 imputation & validation early stopping."""

    def __init__(
        self,
        n_estimators: int = 400,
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
        x_arr, y_arr, w_arr = _validate_inputs(X, y, w)
        if y_arr is None or w_arr is None:
            raise ValueError("y and w must be provided to fit().")

        has_val = X_val is not None and y_val is not None and w_val is not None
        xv_arr: np.ndarray | None = None
        yv_arr: np.ndarray | None = None
        wv_arr: np.ndarray | None = None
        if has_val:
            xv_arr, yv_arr, wv_arr = _validate_inputs(X_val, y_val, w_val)

        _, self.propensity_model_ = _fit_oof_propensity(
            x_arr,
            w_arr,
            n_splits=self.n_splits,
            clip_min=self.clip_min,
            clip_max=self.clip_max,
            seed=self.random_state,
        )

        # Stage 1 (OOF cross-fitted with fair validation early stopping)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        strat = (w_arr.astype(np.int8) * 2) + y_arr.astype(np.int8)
        mu0_oof = np.zeros(len(x_arr), dtype=np.float64)
        mu1_oof = np.zeros(len(x_arr), dtype=np.float64)
        mu0_val_accum = np.zeros(len(xv_arr), dtype=np.float64) if xv_arr is not None else None
        mu1_val_accum = np.zeros(len(xv_arr), dtype=np.float64) if xv_arr is not None else None

        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(x_arr, strat)):
            x_tr, y_tr, w_tr = x_arr[tr_idx], y_arr[tr_idx], w_arr[tr_idx]
            x_va = x_arr[va_idx]

            clf1 = self._build_clf(10 + fold_idx)
            if (
                xv_arr is not None
                and yv_arr is not None
                and wv_arr is not None
                and np.any(wv_arr == 1)
                and np.sum(yv_arr[wv_arr == 1]) > 0
            ):
                clf1.fit(
                    x_tr[w_tr == 1],
                    y_tr[w_tr == 1].astype(np.int8),
                    eval_X=xv_arr[wv_arr == 1],
                    eval_y=yv_arr[wv_arr == 1].astype(np.int8),
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
                clf1.fit(x_tr[w_tr == 1], y_tr[w_tr == 1].astype(np.int8))
            mu1_oof[va_idx] = clf1.predict_proba(x_va)[:, 1]
            if mu1_val_accum is not None and xv_arr is not None:
                mu1_val_accum += clf1.predict_proba(xv_arr)[:, 1] / float(self.n_splits)

            clf0 = self._build_clf(20 + fold_idx)
            if (
                xv_arr is not None
                and yv_arr is not None
                and wv_arr is not None
                and np.any(wv_arr == 0)
                and np.sum(yv_arr[wv_arr == 0]) > 0
            ):
                clf0.fit(
                    x_tr[w_tr == 0],
                    y_tr[w_tr == 0].astype(np.int8),
                    eval_X=xv_arr[wv_arr == 0],
                    eval_y=yv_arr[wv_arr == 0].astype(np.int8),
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
                clf0.fit(x_tr[w_tr == 0], y_tr[w_tr == 0].astype(np.int8))
            mu0_oof[va_idx] = clf0.predict_proba(x_va)[:, 1]
            if mu0_val_accum is not None and xv_arr is not None:
                mu0_val_accum += clf0.predict_proba(xv_arr)[:, 1] / float(self.n_splits)

        # Stage 2: Impute counterfactual residuals and fit early-stopped CATE regressors
        t_mask = w_arr == 1
        c_mask = w_arr == 0
        d1 = y_arr[t_mask] - mu0_oof[t_mask]
        d0 = mu1_oof[c_mask] - y_arr[c_mask]

        self.tau1_ = self._build_reg(30)
        self.tau0_ = self._build_reg(40)

        if (
            xv_arr is not None
            and yv_arr is not None
            and wv_arr is not None
            and mu0_val_accum is not None
            and mu1_val_accum is not None
        ):
            tv_mask = wv_arr == 1
            cv_mask = wv_arr == 0
            d1_val = yv_arr[tv_mask] - mu0_val_accum[tv_mask]
            d0_val = mu1_val_accum[cv_mask] - yv_arr[cv_mask]

            if np.any(tv_mask):
                self.tau1_.fit(
                    x_arr[t_mask],
                    d1,
                    eval_X=xv_arr[tv_mask],
                    eval_y=d1_val,
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
                self.tau1_.fit(x_arr[t_mask], d1)

            if np.any(cv_mask):
                self.tau0_.fit(
                    x_arr[c_mask],
                    d0,
                    eval_X=xv_arr[cv_mask],
                    eval_y=d0_val,
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
                self.tau0_.fit(x_arr[c_mask], d0)
        else:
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
        x_arr, y_arr, w_arr = _validate_inputs(X, y, w)
        if y_arr is None or w_arr is None:
            raise ValueError("y and w must be provided to fit().")

        e_oof, prop_pipe = _fit_oof_propensity(
            x_arr,
            w_arr,
            n_splits=self.n_splits,
            clip_min=self.clip_min,
            clip_max=self.clip_max,
            seed=self.random_state,
        )

        has_val = X_val is not None and y_val is not None and w_val is not None
        xv_arr: np.ndarray | None = None
        yv_arr: np.ndarray | None = None
        wv_arr: np.ndarray | None = None
        e_val: np.ndarray | None = None
        if has_val:
            xv_arr, yv_arr, wv_arr = _validate_inputs(X_val, y_val, w_val)
            e_val = np.clip(
                prop_pipe.predict_proba(xv_arr)[:, 1],
                self.clip_min,
                self.clip_max,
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
            if (
                xv_arr is not None
                and yv_arr is not None
                and wv_arr is not None
                and e_val is not None
            ):
                wv_float = wv_arr.astype(np.float64)
                y_star_val = yv_arr * ((wv_float - e_val) / (e_val * (1.0 - e_val)))
                reg.fit(
                    x_arr,
                    y_star,
                    eval_X=xv_arr,
                    eval_y=y_star_val,
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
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
            if (
                xv_arr is not None
                and yv_arr is not None
                and wv_arr is not None
                and e_val is not None
            ):
                wv_float = wv_arr.astype(np.float64)
                z_val = ((yv_arr * wv_float) + ((1.0 - yv_arr) * (1.0 - wv_float))).astype(np.int8)
                sw_val = np.where(wv_arr == 1, 1.0 / (2.0 * e_val), 1.0 / (2.0 * (1.0 - e_val)))
                clf.fit(
                    x_arr,
                    z,
                    sample_weight=sample_weight,
                    eval_X=xv_arr,
                    eval_y=z_val,
                    eval_sample_weight=[sw_val],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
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
