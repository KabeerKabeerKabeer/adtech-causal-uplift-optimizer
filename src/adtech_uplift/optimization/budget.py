"""Parametric unit-economics Net ROI budget optimizer and sensitivity grid."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.adtech_uplift.config import (
    DEFAULT_AD_COST_USD,
    DEFAULT_CAMPAIGN_SIZE,
    DEFAULT_CONVERSION_VALUE_USD,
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
) -> pd.DataFrame:
    """Simulate Net Profit and Net ROI (%) across targeting budget fractions b."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    u = np.asarray(uplift_pred, dtype=np.float64).ravel()
    w = np.asarray(treatment, dtype=np.int8).ravel()

    n_test = len(y)
    n_t_total = int(np.sum(w == 1))
    n_c_total = int(np.sum(w == 0))
    if n_t_total == 0 or n_c_total == 0:
        raise ValueError("Both treatment and control samples are required for budget simulation.")

    order = _rank_order(u)
    w_sorted = w[order]
    n_t_cum = np.cumsum(w_sorted, dtype=np.int64)
    n_c_cum = np.cumsum(1 - w_sorted, dtype=np.int64)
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
            incr_conv_model = (q_k / float(n_t_k)) * (float(b) * float(campaign_size))
        else:
            incr_conv_model = 0.0

        spend_usd = float(b) * float(campaign_size) * ad_cost_per_user
        gross_value_model = incr_conv_model * conversion_value
        net_profit_model = gross_value_model - spend_usd
        net_roi_model = (net_profit_model / spend_usd * 100.0) if spend_usd > 0.0 else 0.0

        incr_conv_random = float(b) * ate * float(campaign_size)
        net_profit_random = (incr_conv_random * conversion_value) - spend_usd
        net_roi_random = (net_profit_random / spend_usd * 100.0) if spend_usd > 0.0 else 0.0

        records.append(
            {
                "budget_fraction": float(b),
                "budget_pct": float(b) * 100.0,
                "users_targeted": float(b) * float(campaign_size),
                "spend_usd": spend_usd,
                "incr_conversions_model": incr_conv_model,
                "gross_value_model_usd": gross_value_model,
                "net_profit_model_usd": net_profit_model,
                "net_roi_model_pct": net_roi_model,
                "incr_conversions_random": incr_conv_random,
                "net_profit_random_usd": net_profit_random,
                "net_roi_random_pct": net_roi_random,
            }
        )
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
