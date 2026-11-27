"""Parametric unit-economics Net ROI budget optimizer, val->test bootstrap CI, & CPM realism."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.adtech_uplift.config import (
    DEFAULT_AD_COST_USD,
    DEFAULT_CAMPAIGN_SIZE,
    DEFAULT_CONVERSION_VALUE_USD,
    DEFAULT_IMPRESSION_COST_USD,
)
from src.adtech_uplift.models.metrics import _rank_order, qini_curve


def simulate_budget_curve(
    y_true: np.ndarray,
    uplift_pred: np.ndarray,
    treatment: np.ndarray,
    campaign_size: int = DEFAULT_CAMPAIGN_SIZE,
    ad_cost_per_user: float = DEFAULT_AD_COST_USD,
    conversion_value: float = DEFAULT_CONVERSION_VALUE_USD,
    min_budget: float = 0.05,
    max_budget: float = 1.00,
    step: float = 0.01,
    exposure: np.ndarray | None = None,
    impression_cost_per_exposed: float = DEFAULT_IMPRESSION_COST_USD,
) -> pd.DataFrame:
    """Simulate Net Profit, 95% CI bands, Net ROI (%), and optional CPM exposure economics."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    u = np.asarray(uplift_pred, dtype=np.float64).ravel()
    w = np.asarray(treatment, dtype=np.int8).ravel()
    exp_arr = np.asarray(exposure, dtype=np.float64).ravel() if exposure is not None else None

    n_test = len(y)
    n_t_total = int(np.sum(w == 1))
    n_c_total = int(np.sum(w == 0))
    if n_t_total == 0 or n_c_total == 0:
        raise ValueError("Both treatment and control samples are required for budget simulation.")

    order = _rank_order(u)
    w_sorted = w[order]
    y_sorted = y[order]
    exp_sorted = exp_arr[order] if exp_arr is not None else None

    n_t_cum = np.cumsum(w_sorted, dtype=np.int64)
    n_c_cum = np.cumsum(1 - w_sorted, dtype=np.int64)
    y_t_cum = np.cumsum(y_sorted * w_sorted, dtype=np.float64)
    y_c_cum = np.cumsum(y_sorted * (1 - w_sorted), dtype=np.float64)
    exp_t_cum = (
        np.cumsum(exp_sorted * w_sorted, dtype=np.float64) if exp_sorted is not None else None
    )

    _, q_vals = qini_curve(y, u, w)
    ate = float(np.mean(y[w == 1]) - np.mean(y[w == 0]))

    fractions = np.round(np.arange(min_budget, max_budget + step * 0.5, step), 4)
    fractions = np.clip(fractions, min_budget, 1.0)

    records: list[dict[str, float]] = []
    for b in fractions:
        k = max(1, min(n_test, int(round(float(b) * n_test))))
        n_t_k = int(n_t_cum[k - 1])
        n_c_k = int(n_c_cum[k - 1])
        q_k = float(q_vals[k])

        if n_t_k > 0 and n_c_k > 0:
            uplift_k = q_k / float(n_t_k)
            p_t_k = float(y_t_cum[k - 1]) / float(n_t_k)
            p_c_k = float(y_c_cum[k - 1]) / float(n_c_k)
            se_uplift_k = float(
                np.sqrt(
                    max(p_t_k * (1.0 - p_t_k), 0.0) / float(n_t_k)
                    + max(p_c_k * (1.0 - p_c_k), 0.0) / float(n_c_k)
                )
            )
            incr_conv_model = uplift_k * (float(b) * float(campaign_size))
            profit_se = se_uplift_k * (float(b) * float(campaign_size)) * conversion_value
        else:
            incr_conv_model = 0.0
            profit_se = 0.0

        spend_usd = float(b) * float(campaign_size) * ad_cost_per_user
        gross_value_model = incr_conv_model * conversion_value
        net_profit_model = gross_value_model - spend_usd
        net_roi_model = (net_profit_model / spend_usd * 100.0) if spend_usd > 0.0 else 0.0

        incr_conv_random = float(b) * ate * float(campaign_size)
        net_profit_random = (incr_conv_random * conversion_value) - spend_usd
        net_roi_random = (net_profit_random / spend_usd * 100.0) if spend_usd > 0.0 else 0.0

        row: dict[str, float] = {
            "budget_fraction": float(b),
            "budget_pct": float(b) * 100.0,
            "users_targeted": float(b) * float(campaign_size),
            "spend_usd": spend_usd,
            "incr_conversions_model": incr_conv_model,
            "gross_value_model_usd": gross_value_model,
            "net_profit_model_usd": net_profit_model,
            "net_profit_ci95_low_usd": net_profit_model - 1.96 * profit_se,
            "net_profit_ci95_high_usd": net_profit_model + 1.96 * profit_se,
            "net_roi_model_pct": net_roi_model,
            "incr_conversions_random": incr_conv_random,
            "net_profit_random_usd": net_profit_random,
            "net_roi_random_pct": net_roi_random,
        }

        if exp_t_cum is not None and n_t_k > 0:
            exp_rate_k = float(exp_t_cum[k - 1]) / float(n_t_k)
            exposed_users = float(b) * float(campaign_size) * exp_rate_k
            cpm_spend = exposed_users * impression_cost_per_exposed
            cpm_profit = gross_value_model - cpm_spend
            cpm_roi = (cpm_profit / cpm_spend * 100.0) if cpm_spend > 0.0 else 0.0
            row["exposure_rate_in_targeted"] = exp_rate_k
            row["exposed_users_projected"] = exposed_users
            row["cpm_spend_usd"] = cpm_spend
            row["cpm_net_profit_usd"] = cpm_profit
            row["cpm_net_roi_pct"] = cpm_roi

        records.append(row)
    return pd.DataFrame(records)


def find_optimal_budget(budget_df: pd.DataFrame) -> dict[str, float]:
    """Extract optimal targeting cutoff b* maximizing Net Profit."""
    if budget_df.empty:
        raise ValueError("budget_df cannot be empty.")
    idx_best = int(budget_df["net_profit_model_usd"].idxmax())
    best_row = budget_df.loc[idx_best]
    blanket_row = budget_df.iloc[-1]

    b_star = float(best_row["budget_fraction"])
    max_profit = float(best_row["net_profit_model_usd"])
    blanket_profit = float(blanket_row["net_profit_model_usd"])

    return {
        "b_star": b_star,
        "b_star_pct": float(best_row["budget_pct"]),
        "optimal_spend_usd": float(best_row["spend_usd"]),
        "incr_conversions_at_b_star": float(best_row["incr_conversions_model"]),
        "max_net_profit_usd": max_profit,
        "roi_at_b_star_pct": float(best_row["net_roi_model_pct"]),
        "blanket_spend_usd": float(blanket_row["spend_usd"]),
        "blanket_net_profit_usd": blanket_profit,
        "blanket_roi_pct": float(blanket_row["net_roi_model_pct"]),
        "profit_lift_vs_blanket_usd": max_profit - blanket_profit,
        "spend_saved_vs_blanket_pct": (1.0 - b_star) * 100.0,
    }


def evaluate_frozen_policy_with_bootstrap(
    y_true: np.ndarray,
    uplift_pred: np.ndarray,
    treatment: np.ndarray,
    b_star: float,
    campaign_size: int = DEFAULT_CAMPAIGN_SIZE,
    ad_cost_per_user: float = DEFAULT_AD_COST_USD,
    conversion_value: float = DEFAULT_CONVERSION_VALUE_USD,
    exposure: np.ndarray | None = None,
    impression_cost_per_exposed: float = DEFAULT_IMPRESSION_COST_USD,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate a frozen validation-selected cutoff b* on held-out test data with bootstrap CIs."""
    y = np.asarray(y_true, dtype=np.int8).ravel()
    u = np.asarray(uplift_pred, dtype=np.float64).ravel()
    w = np.asarray(treatment, dtype=np.int8).ravel()
    n = len(y)
    if n == 0 or not (0.0 < b_star <= 1.0):
        raise ValueError("Valid non-empty arrays and b_star in (0, 1] are required.")

    k = max(1, min(n, int(round(b_star * n))))
    order = _rank_order(u)
    targeted = np.zeros(n, dtype=bool)
    targeted[order[:k]] = True

    # 8 mutually exclusive strata: targeted (0/1) x treatment (0/1) x conversion (0/1)
    cell_id = (targeted.astype(np.int8) * 4) + (w * 2) + y
    counts = np.bincount(cell_id, minlength=8).astype(np.float64)
    probs = counts / float(n)

    def _eval_counts(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Targeted cells: 4=(T,W=0,Y=0), 5=(T,W=0,Y=1), 6=(T,W=1,Y=0), 7=(T,W=1,Y=1)
        nt_sel = c[..., 6] + c[..., 7]
        nc_sel = c[..., 4] + c[..., 5]
        yt_sel = c[..., 7]
        yc_sel = c[..., 5]

        nt_all = c[..., 2] + c[..., 3] + nt_sel
        nc_all = c[..., 0] + c[..., 1] + nc_sel
        yt_all = c[..., 3] + yt_sel
        yc_all = c[..., 1] + yc_sel

        rate_t_sel = np.divide(yt_sel, nt_sel, out=np.zeros_like(yt_sel), where=nt_sel > 0)
        rate_c_sel = np.divide(yc_sel, nc_sel, out=np.zeros_like(yc_sel), where=nc_sel > 0)
        uplift_sel = np.where((nt_sel > 0) & (nc_sel > 0), rate_t_sel - rate_c_sel, 0.0)

        rate_t_all = np.divide(yt_all, nt_all, out=np.zeros_like(yt_all), where=nt_all > 0)
        rate_c_all = np.divide(yc_all, nc_all, out=np.zeros_like(yc_all), where=nc_all > 0)
        ate_all = np.where((nt_all > 0) & (nc_all > 0), rate_t_all - rate_c_all, 0.0)

        spend = b_star * float(campaign_size) * ad_cost_per_user
        incr_conv = uplift_sel * b_star * float(campaign_size)
        net_profit = (incr_conv * conversion_value) - spend
        roi = (net_profit / spend * 100.0) if spend > 0.0 else np.zeros_like(net_profit)

        blanket_spend = float(campaign_size) * ad_cost_per_user
        blanket_profit = (ate_all * float(campaign_size) * conversion_value) - blanket_spend
        profit_lift = net_profit - blanket_profit
        return incr_conv, net_profit, roi, profit_lift

    pt_incr, pt_profit, pt_roi, pt_lift = _eval_counts(counts)

    rng = np.random.default_rng(seed)
    boot_counts = rng.multinomial(n, probs, size=n_bootstrap).astype(np.float64)
    b_incr, b_profit, b_roi, b_lift = _eval_counts(boot_counts)

    spend_usd = b_star * float(campaign_size) * ad_cost_per_user
    blanket_spend_usd = float(campaign_size) * ad_cost_per_user
    blanket_profit_usd = float(pt_profit - pt_lift)
    blanket_roi_pct = (blanket_profit_usd / blanket_spend_usd * 100.0) if blanket_spend_usd else 0.0

    result: dict[str, float] = {
        "b_star": float(b_star),
        "b_star_pct": float(b_star) * 100.0,
        "optimal_spend_usd": float(spend_usd),
        "incr_conversions_at_b_star": float(pt_incr),
        "incr_conversions_ci95_low": float(np.percentile(b_incr, 2.5)),
        "incr_conversions_ci95_high": float(np.percentile(b_incr, 97.5)),
        "max_net_profit_usd": float(pt_profit),
        "net_profit_ci95_low_usd": float(np.percentile(b_profit, 2.5)),
        "net_profit_ci95_high_usd": float(np.percentile(b_profit, 97.5)),
        "roi_at_b_star_pct": float(pt_roi),
        "roi_ci95_low_pct": float(np.percentile(b_roi, 2.5)),
        "roi_ci95_high_pct": float(np.percentile(b_roi, 97.5)),
        "blanket_spend_usd": float(blanket_spend_usd),
        "blanket_net_profit_usd": float(blanket_profit_usd),
        "blanket_roi_pct": float(blanket_roi_pct),
        "profit_lift_vs_blanket_usd": float(pt_lift),
        "profit_lift_ci95_low_usd": float(np.percentile(b_lift, 2.5)),
        "profit_lift_ci95_high_usd": float(np.percentile(b_lift, 97.5)),
        "spend_saved_vs_blanket_pct": (1.0 - float(b_star)) * 100.0,
        "n_bootstrap": float(n_bootstrap),
    }

    if exposure is not None:
        exp_arr = np.asarray(exposure, dtype=np.float64).ravel()
        sel_t_mask = targeted & (w == 1)
        exp_rate_sel = float(np.mean(exp_arr[sel_t_mask])) if np.any(sel_t_mask) else 0.0
        exp_rate_all = float(np.mean(exp_arr[w == 1])) if np.any(w == 1) else 0.0
        exposed_users_sel = b_star * float(campaign_size) * exp_rate_sel
        cpm_spend_sel = exposed_users_sel * impression_cost_per_exposed
        gross_val_sel = float(pt_incr) * conversion_value
        cpm_profit_sel = gross_val_sel - cpm_spend_sel
        cpm_roi_sel = (cpm_profit_sel / cpm_spend_sel * 100.0) if cpm_spend_sel > 0.0 else 0.0

        exposed_users_all = float(campaign_size) * exp_rate_all
        cpm_spend_all = exposed_users_all * impression_cost_per_exposed
        ate_all_val = float(np.mean(y[w == 1]) - np.mean(y[w == 0]))
        cpm_profit_all = (ate_all_val * float(campaign_size) * conversion_value) - cpm_spend_all
        cpm_roi_all = (cpm_profit_all / cpm_spend_all * 100.0) if cpm_spend_all > 0.0 else 0.0

        result.update(
            {
                "impression_cost_per_exposed_usd": float(impression_cost_per_exposed),
                "exposure_rate_in_top_b_star": exp_rate_sel,
                "exposure_rate_overall_treat": exp_rate_all,
                "exposed_users_at_b_star": exposed_users_sel,
                "cpm_spend_at_b_star_usd": cpm_spend_sel,
                "cpm_net_profit_at_b_star_usd": cpm_profit_sel,
                "cpm_roi_at_b_star_pct": cpm_roi_sel,
                "cpm_blanket_spend_usd": cpm_spend_all,
                "cpm_blanket_net_profit_usd": cpm_profit_all,
                "cpm_blanket_roi_pct": cpm_roi_all,
            }
        )

    return result


def compute_sensitivity_grid(
    y_true: np.ndarray,
    uplift_pred: np.ndarray,
    treatment: np.ndarray,
    campaign_size: int = DEFAULT_CAMPAIGN_SIZE,
    ad_costs: Sequence[float] = (0.03, 0.05, 0.08, 0.12),
    conv_values: Sequence[float] = (30.0, 50.0, 80.0),
) -> pd.DataFrame:
    """Run unit-economics sensitivity analysis over (ad_cost, conversion_value)."""
    rows: list[dict[str, float]] = []
    for cost in ad_costs:
        for val in conv_values:
            curve = simulate_budget_curve(
                y_true=y_true,
                uplift_pred=uplift_pred,
                treatment=treatment,
                campaign_size=campaign_size,
                ad_cost_per_user=cost,
                conversion_value=val,
            )
            opt = find_optimal_budget(curve)
            rows.append(
                {
                    "ad_cost_usd": cost,
                    "conversion_value_usd": val,
                    "breakeven_uplift_pct": (cost / val) * 100.0,
                    **opt,
                }
            )
    return pd.DataFrame(rows)
