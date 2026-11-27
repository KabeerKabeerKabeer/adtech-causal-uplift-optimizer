"""Generate 300-DPI Matplotlib/Seaborn ROI figures and budget optimization reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.adtech_uplift.config import (
    DEFAULT_AD_COST_USD,
    DEFAULT_CAMPAIGN_SIZE,
    DEFAULT_CONVERSION_VALUE_USD,
    ProjectPaths,
)
from src.adtech_uplift.models.metrics import (
    compute_uplift_by_decile,
    compute_uplift_metrics,
    perfect_qini_curve,
    qini_curve,
)
from src.adtech_uplift.optimization.budget import (
    compute_sensitivity_grid,
    find_optimal_budget,
    simulate_budget_curve,
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "t_learner": "T-Learner",
    "x_learner": "X-Learner",
    "lightgbm_uplift": "LightGBM Uplift",
}
MODEL_COLORS: dict[str, str] = {
    "t_learner": "#1f77b4",
    "x_learner": "#2ca02c",
    "lightgbm_uplift": "#ff7f0e",
}


def plot_qini_curves(
    y_true: np.ndarray,
    treatment: np.ndarray,
    predictions: dict[str, np.ndarray],
    out_path: Path,
    target_label: str = "conversion",
) -> Path:
    """Plot multi-model Qini curves against Random and Theoretical Oracle baselines."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=300)

    n = len(y_true)
    step = max(1, n // 2000)

    x_oracle, q_oracle = perfect_qini_curve(y_true, treatment)
    ax.plot(
        x_oracle[::step] * 100.0,
        q_oracle[::step],
        linestyle=":",
        linewidth=1.5,
        color="#7f7f7f",
        label="Theoretical Oracle",
    )

    last_q = 0.0
    for key, preds in predictions.items():
        x_q, q_vals = qini_curve(y_true, preds, treatment)
        metrics = compute_uplift_metrics(y_true, preds, treatment)
        last_q = float(q_vals[-1])
        disp = MODEL_DISPLAY_NAMES.get(key, key)
        color = MODEL_COLORS.get(key, "#333333")
        ax.plot(
            x_q[::step] * 100.0,
            q_vals[::step],
            linewidth=2.2,
            color=color,
            label=f"{disp} (AUQC = {metrics['auqc']:.3f})",
        )

    ax.plot(
        [0.0, 100.0],
        [0.0, last_q],
        linestyle="--",
        linewidth=1.8,
        color="#222222",
        label="Random Targeting",
    )

    ax.set_xlabel("Population Targeted (%)")
    ax.set_ylabel(f"Cumulative Incremental {target_label.title()}s")
    ax.set_title(f"Causal Qini Curves ({target_label.title()} Target, N = {n:,} Test Users)")
    ax.legend(loc="lower right", frameon=True)
    ax.set_xlim(0.0, 100.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_uplift_by_decile(
    decile_df: pd.DataFrame,
    ate: float,
    model_label: str,
    out_path: Path,
    target_label: str = "conversion",
) -> Path:
    """Plot observed uplift per predicted decile with 95% Neyman SE error bars."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=300)

    x = decile_df["decile"].to_numpy()
    y_pct = decile_df["uplift"].to_numpy() * 100.0
    err_pct = decile_df["ci95"].to_numpy() * 100.0
    colors = ["#2ca02c" if v >= 0.0 else "#d62728" for v in y_pct]

    ax.bar(
        x,
        y_pct,
        yerr=err_pct,
        capsize=4,
        color=colors,
        edgecolor="#222222",
        alpha=0.88,
        error_kw={"elinewidth": 1.3, "ecolor": "#333333"},
    )
    ax.axhline(0.0, color="#111111", linewidth=1.0)
    ax.axhline(
        ate * 100.0,
        color="#1f77b4",
        linestyle="--",
        linewidth=1.6,
        label=f"Overall ATE = {ate * 100.0:+.3f} pp",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"D{int(d)}" for d in x])
    ax.set_xlabel("Predicted Uplift Decile (D1 = Top 10% Persuadables, D10 = Lowest)")
    ax.set_ylabel(f"Observed {target_label.title()} Uplift (percentage points)")
    ax.set_title(f"Uplift by Decile with 95% SE Bars — {model_label}")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_net_roi_vs_budget(
    budget_df: pd.DataFrame,
    optimal: dict[str, float],
    model_label: str,
    out_path: Path,
) -> Path:
    """Plot Net Profit ($) and Net ROI (%) vs % Audience Targeted with optimal b*."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=300)

    b_pct = budget_df["budget_pct"].to_numpy()
    b_star_pct = optimal["b_star_pct"]

    ax1.plot(
        b_pct,
        budget_df["net_profit_model_usd"],
        linewidth=2.4,
        color="#2ca02c",
        label=f"{model_label} Targeted",
    )
    ax1.plot(
        b_pct,
        budget_df["net_profit_random_usd"],
        linewidth=1.8,
        linestyle="--",
        color="#555555",
        label="Random / Blanket Spend",
    )
    ax1.axvline(b_star_pct, color="#d62728", linestyle=":", linewidth=1.8)
    ax1.scatter(
        [b_star_pct],
        [optimal["max_net_profit_usd"]],
        color="#d62728",
        s=75,
        zorder=5,
        label=f"Optimal b* = {b_star_pct:.0f}% (${optimal['max_net_profit_usd']:,.0f})",
    )
    ax1.axhline(0.0, color="#111111", linewidth=0.9)
    ax1.set_xlabel("Audience Targeted (% of Total Budget)")
    ax1.set_ylabel("Net Profit (USD)")
    ax1.set_title("Net Campaign Profit vs. Targeting Budget")
    ax1.legend(loc="lower left", fontsize=9)

    ax2.plot(
        b_pct,
        budget_df["net_roi_model_pct"],
        linewidth=2.4,
        color="#1f77b4",
        label=f"{model_label} ROI",
    )
    ax2.plot(
        b_pct,
        budget_df["net_roi_random_pct"],
        linewidth=1.8,
        linestyle="--",
        color="#555555",
        label="Random ROI",
    )
    ax2.axvline(b_star_pct, color="#d62728", linestyle=":", linewidth=1.8)
    ax2.scatter(
        [b_star_pct],
        [optimal["roi_at_b_star_pct"]],
        color="#d62728",
        s=75,
        zorder=5,
        label=f"ROI @ b* = {optimal['roi_at_b_star_pct']:+.1f}%",
    )
    ax2.axhline(0.0, color="#111111", linewidth=0.9, label="Breakeven (0% ROI)")
    ax2.set_xlabel("Audience Targeted (% of Total Budget)")
    ax2.set_ylabel("Net ROI (%)")
    ax2.set_title("Net Return on Ad Spend (%) vs. Budget")
    ax2.legend(loc="upper right", fontsize=9)

    fig.suptitle(
        f"Marketing Budget Optimizer — Save {optimal['spend_saved_vs_blanket_pct']:.0f}% "
        "Spend vs. Blanket Targeting",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_charts(
    pred_df: pd.DataFrame,
    paths: ProjectPaths,
    target: str = "conversion",
    campaign_size: int = DEFAULT_CAMPAIGN_SIZE,
    ad_cost_per_user: float = DEFAULT_AD_COST_USD,
    conversion_value: float = DEFAULT_CONVERSION_VALUE_USD,
) -> dict[str, object]:
    """Select top model by test AUQC, optimize budget, and generate all 3 ROI charts."""
    paths.ensure_dirs()
    y_true = pred_df[target].to_numpy(dtype=np.int8)
    treatment = pred_df["treatment"].to_numpy(dtype=np.int8)

    model_keys = [k for k in ("t_learner", "x_learner", "lightgbm_uplift") if k in pred_df.columns]
    if not model_keys:
        raise ValueError("Prediction DataFrame must contain at least one model prediction column.")

    predictions = {k: pred_df[k].to_numpy(dtype=np.float64) for k in model_keys}
    auqc_by_model = {
        k: compute_uplift_metrics(y_true, preds, treatment)["auqc"]
        for k, preds in predictions.items()
    }
    best_model = max(auqc_by_model, key=lambda k: auqc_by_model[k])
    best_label = MODEL_DISPLAY_NAMES.get(best_model, best_model)
    best_preds = predictions[best_model]

    plot_qini_curves(
        y_true=y_true,
        treatment=treatment,
        predictions=predictions,
        out_path=paths.figures_dir / "qini_curves.png",
        target_label=target,
    )

    decile_df = compute_uplift_by_decile(y_true, best_preds, treatment, n_bins=10)
    ate = compute_uplift_metrics(y_true, best_preds, treatment)["ate_test"]
    plot_uplift_by_decile(
        decile_df=decile_df,
        ate=ate,
        model_label=best_label,
        out_path=paths.figures_dir / "uplift_by_decile.png",
        target_label=target,
    )

    budget_df = simulate_budget_curve(
        y_true=y_true,
        uplift_pred=best_preds,
        treatment=treatment,
        campaign_size=campaign_size,
        ad_cost_per_user=ad_cost_per_user,
        conversion_value=conversion_value,
    )
    optimal = find_optimal_budget(budget_df)
    plot_net_roi_vs_budget(
        budget_df=budget_df,
        optimal=optimal,
        model_label=best_label,
        out_path=paths.figures_dir / "net_roi_vs_budget.png",
    )

    sensitivity_df = compute_sensitivity_grid(
        y_true=y_true,
        uplift_pred=best_preds,
        treatment=treatment,
        campaign_size=campaign_size,
    )
    sensitivity_df.to_csv(paths.sensitivity_csv, index=False)

    budget_summary: dict[str, object] = {
        "target": target,
        "best_model": best_model,
        "best_model_label": best_label,
        "campaign_size": campaign_size,
        "ad_cost_per_user_usd": ad_cost_per_user,
        "conversion_value_usd": conversion_value,
        "optimal_cutoff": optimal,
        "deciles": decile_df.to_dict(orient="records"),
    }

    existing: dict[str, object]
    if paths.metrics_json.exists():
        existing = json.loads(paths.metrics_json.read_text(encoding="utf-8"))
    else:
        existing = {}
    existing["budget_optimization"] = budget_summary
    paths.metrics_json.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return budget_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize budget and render 3 ROI charts.")
    parser.add_argument("--target", type=str, default="conversion")
    parser.add_argument("--campaign-size", type=int, default=DEFAULT_CAMPAIGN_SIZE)
    parser.add_argument("--ad-cost", type=float, default=DEFAULT_AD_COST_USD)
    parser.add_argument("--conv-value", type=float, default=DEFAULT_CONVERSION_VALUE_USD)
    args = parser.parse_args()

    paths = ProjectPaths.from_root()
    pred_path = paths.test_predictions_parquet(args.target)
    pred_df = pd.read_parquet(pred_path)
    summary = generate_all_charts(
        pred_df=pred_df,
        paths=paths,
        target=args.target,
        campaign_size=args.campaign_size,
        ad_cost_per_user=args.ad_cost,
        conversion_value=args.conv_value,
    )
    opt = summary["optimal_cutoff"]
    assert isinstance(opt, dict)
    print(
        f"Optimization complete | Best={summary['best_model_label']} | "
        f"b*={opt['b_star_pct']:.0f}% | MaxProfit=${opt['max_net_profit_usd']:,.2f} | "
        f"ROI={opt['roi_at_b_star_pct']:+.1f}%"
    )


if __name__ == "__main__":
    main()
