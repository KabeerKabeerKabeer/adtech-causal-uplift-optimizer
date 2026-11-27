"""Exact Qini, AUQC, AUUC, Uplift@k, Decile Calibration, Wald LATE & Permutation Importance."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import pandas as pd


class _Predictable(Protocol):
    def predict(self, X: np.ndarray) -> np.ndarray: ...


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
    """Compute observed uplift, predicted mean uplift, and 95% Neyman SE per decile."""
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


def compute_calibration_error(decile_df: pd.DataFrame) -> dict[str, float]:
    """Compute decile-level RMSE and MAE between predicted CATE and observed uplift."""
    diffs = decile_df["mean_pred_uplift"].to_numpy(dtype=np.float64) - decile_df["uplift"].to_numpy(
        dtype=np.float64
    )
    return {
        "decile_calibration_rmse": float(np.sqrt(np.mean(diffs**2))),
        "decile_calibration_mae": float(np.mean(np.abs(diffs))),
    }


def compute_late_and_exposure_summary(
    y_true: np.ndarray,
    treatment: np.ndarray,
    exposure: np.ndarray,
) -> dict[str, float]:
    """Compute Intent-to-Treat (ITT) ATE vs. Wald LATE under one-sided noncompliance."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    w = np.asarray(treatment, dtype=np.int8).ravel()
    d = np.asarray(exposure, dtype=np.float64).ravel()
    if not (len(y) == len(w) == len(d)) or len(y) == 0:
        raise ValueError("y_true, treatment, and exposure must have equal non-zero lengths.")

    t_mask = w == 1
    c_mask = w == 0
    if not np.any(t_mask) or not np.any(c_mask):
        raise ValueError("Both treatment and control groups must be non-empty.")

    itt_ate = float(np.mean(y[t_mask]) - np.mean(y[c_mask]))
    first_stage = float(np.mean(d[t_mask]) - np.mean(d[c_mask]))
    exp_treat = float(np.mean(d[t_mask]))
    exp_ctrl = float(np.mean(d[c_mask]))
    wald_late = (itt_ate / first_stage) if abs(first_stage) > 1e-12 else 0.0

    return {
        "itt_ate": itt_ate,
        "exposure_rate_treat": exp_treat,
        "exposure_rate_ctrl": exp_ctrl,
        "compliance_first_stage": first_stage,
        "wald_late": wald_late,
    }


def compute_qini_permutation_importance(
    estimator: _Predictable,
    X: np.ndarray,
    y_true: np.ndarray,
    treatment: np.ndarray,
    feature_names: Sequence[str],
    n_repeats: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Measure each feature's causal contribution via AUQC drop under random permutation."""
    x_arr = np.asarray(X, dtype=np.float32)
    base_preds = estimator.predict(x_arr)
    base_auqc = compute_uplift_metrics(y_true, base_preds, treatment)["auqc"]

    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | str]] = []
    for col_idx, name in enumerate(feature_names):
        drops: list[float] = []
        for _ in range(n_repeats):
            x_perm = x_arr.copy()
            x_perm[:, col_idx] = rng.permutation(x_perm[:, col_idx])
            perm_preds = estimator.predict(x_perm)
            perm_auqc = compute_uplift_metrics(y_true, perm_preds, treatment)["auqc"]
            drops.append(base_auqc - perm_auqc)
        rows.append(
            {
                "feature": str(name),
                "auqc_drop_mean": float(np.mean(drops)),
                "auqc_drop_std": float(np.std(drops, ddof=1)) if len(drops) > 1 else 0.0,
                "baseline_auqc": base_auqc,
            }
        )
    return pd.DataFrame(rows).sort_values("auqc_drop_mean", ascending=False).reset_index(drop=True)
