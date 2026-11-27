"""Generate 300-DPI Matplotlib/Seaborn executive ROI, calibration & importance figures."""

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
    DEFAULT_IMPRESSION_COST_USD,
    ProjectPaths,
)
from src.adtech_uplift.models.metrics import (
    compute_calibration_error,
    compute_uplift_by_decile,
    compute_uplift_metrics,
    perfect_qini_curve,
    qini_curve,
)
from src.adtech_uplift.optimization.budget import (
    compute_sensitivity_grid,
    evaluate_frozen_policy_with_bootstrap,
    find_optimal_budget,
    simulate_budget_curve,
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "t_learner": "T-Learner",
    "x_learner": "X-Learner",
    "lightgbm_uplift": "LightGBM Uplift (Z_TO)",
    "propensity_baseline": "Propensity Baseline P(Y=1|X)",
}
MODEL_COLORS: dict[str, str] = {
    "t_learner": "#1f77b4",
    "x_learner": "#2ca02c",
    "lightgbm_uplift": "#ff7f0e",
    "propensity_baseline": "#9467bd",
}
CAUSAL_MODEL_KEYS: tuple[str, ...] = ("t_learner", "x_learner", "lightgbm_uplift")


def plot_qini_curves(
    y_true: np.ndarray,
    treatment: np.ndarray,
    predictions: dict[str, np.ndarray],
    out_path: Path,
    target_label: str = "conversion",
) -> Path:
    """Plot multi-model Qini curves including Propensity Baseline vs Random & Oracle."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9.8, 5.8), dpi=300)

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
        linestyle = "-." if key == "propensity_baseline" else "-"
        ax.plot(
            x_q[::step] * 100.0,
            q_vals[::step],
            linewidth=2.2,
            linestyle=linestyle,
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
    ax.set_title(
        f"Causal Uplift vs. Propensity Baseline — Qini Curves "
        f"({target_label.title()}, N = {n:,} Held-Out Test Users)"
    )
    ax.legend(loc="lower right", frameon=True, fontsize=9)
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
    """Plot observed uplift per decile (95% SE bars) overlaid with predicted CATE calibration."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9.8, 5.6), dpi=300)

    x = decile_df["decile"].to_numpy()
    y_pct = decile_df["uplift"].to_numpy() * 100.0
    pred_pct = decile_df["mean_pred_uplift"].to_numpy() * 100.0
    err_pct = decile_df["ci95"].to_numpy() * 100.0
    colors = ["#2ca02c" if v >= 0.0 else "#d62728" for v in y_pct]

    ax.bar(
        x,
        y_pct,
        yerr=err_pct,
        capsize=4,
        color=colors,
        edgecolor="#222222",
        alpha=0.85,
        error_kw={"elinewidth": 1.3, "ecolor": "#333333"},
        label="Observed Uplift (±95% Neyman SE)",
    )
    cal = compute_calibration_error(decile_df)
    ax.plot(
        x,
        pred_pct,
        color="#111111",
        marker="D",
        markersize=5.5,
        linewidth=1.8,
        linestyle="-",
        label=f"Mean Predicted CATE (Cal. RMSE = {cal['decile_calibration_rmse'] * 100:.3f} pp)",
    )
    ax.axhline(0.0, color="#111111", linewidth=1.0)
    ax.axhline(
        ate * 100.0,
        color="#1f77b4",
        linestyle="--",
        linewidth=1.6,
        label=f"Overall Test ATE = {ate * 100.0:+.3f} pp",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"D{int(d)}" for d in x])
    ax.set_xlabel("Predicted Uplift Decile (D1 = Top 10% Persuadables, D10 = Lowest)")
    ax.set_ylabel(f"{target_label.title()} Uplift (percentage points)")
    ax.set_title(f"Held-Out Uplift by Decile & CATE Calibration — {model_label}")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_net_roi_vs_budget(
    budget_df: pd.DataFrame,
    optimal: dict[str, float],
    model_label: str,
    out_path: Path,
    propensity_budget_df: pd.DataFrame | None = None,
) -> Path:
    """Plot held-out Net Profit (95% CI band) and Net ROI vs % Audience Targeted."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

    b_pct = budget_df["budget_pct"].to_numpy()
    b_star_pct = optimal["b_star_pct"]

    ax1.plot(
        b_pct,
        budget_df["net_profit_model_usd"],
        linewidth=2.4,
        color="#2ca02c",
        label=f"{model_label} (Test)",
    )
    if "net_profit_ci95_low_usd" in budget_df.columns:
        ax1.fill_between(
            b_pct,
            budget_df["net_profit_ci95_low_usd"],
            budget_df["net_profit_ci95_high_usd"],
            color="#2ca02c",
            alpha=0.16,
            label="95% Confidence Band",
        )
    if propensity_budget_df is not None:
        ax1.plot(
            propensity_budget_df["budget_pct"].to_numpy(),
            propensity_budget_df["net_profit_model_usd"],
            linewidth=2.0,
            linestyle="-.",
            color="#9467bd",
            label="Propensity Baseline P(Y=1|X)",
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
        s=80,
        zorder=5,
        label=f"Val-Selected b* = {b_star_pct:.0f}% (Test: ${optimal['max_net_profit_usd']:,.0f})",
    )
    ax1.axhline(0.0, color="#111111", linewidth=0.9)
    ax1.set_xlabel("Audience Targeted (% of Total Budget)")
    ax1.set_ylabel("Net Profit (USD per 1M Campaign)")
    ax1.set_title("Held-Out Net Campaign Profit vs. Targeting Budget")
    ax1.legend(loc="lower left", fontsize=8.5)

    ax2.plot(
        b_pct,
        budget_df["net_roi_model_pct"],
        linewidth=2.4,
        color="#1f77b4",
        label=f"{model_label} ROI",
    )
    if propensity_budget_df is not None:
        ax2.plot(
            propensity_budget_df["budget_pct"].to_numpy(),
            propensity_budget_df["net_roi_model_pct"],
            linewidth=2.0,
            linestyle="-.",
            color="#9467bd",
            label="Propensity Baseline ROI",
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
        s=80,
        zorder=5,
        label=f"Test ROI @ b* = {optimal['roi_at_b_star_pct']:+.1f}%",
    )
    ax2.axhline(0.0, color="#111111", linewidth=0.9, label="Breakeven (0% ROI)")
    ax2.set_xlabel("Audience Targeted (% of Total Budget)")
    ax2.set_ylabel("Net ROI (%)")
    ax2.set_title("Held-Out Net Return on Ad Spend (%) vs. Budget")
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        f"Zero-Leakage Budget Optimizer (Val b* -> Test Evaluation) — "
        f"Save {optimal['spend_saved_vs_blanket_pct']:.0f}% Spend vs. Blanket Targeting",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_causal_feature_importance(
    importance_records: list[dict[str, float | str]],
    model_label: str,
    out_path: Path,
) -> Path:
    """Plot Qini AUQC drop under feature permutation across f0..f11."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    imp_df = pd.DataFrame(importance_records).sort_values("auqc_drop_mean", ascending=True)

    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=300)
    colors = ["#1f77b4" if float(v) > 0 else "#aaaaaa" for v in imp_df["auqc_drop_mean"]]
    ax.barh(
        imp_df["feature"],
        imp_df["auqc_drop_mean"],
        xerr=imp_df["auqc_drop_std"],
        capsize=3,
        color=colors,
        edgecolor="#222222",
        alpha=0.9,
    )
    ax.axvline(0.0, color="#111111", linewidth=1.0)
    ax.set_xlabel("Mean AUQC Drop When Permuted (Higher = Stronger Causal Driver)")
    ax.set_ylabel("Feature")
    ax.set_title(f"Causal Feature Importance (Qini Permutation) — {model_label}")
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
    val_pred_df: pd.DataFrame | None = None,
    impression_cost_per_exposed: float = DEFAULT_IMPRESSION_COST_USD,
) -> dict[str, object]:
    """Select model & b* strictly on validation (when provided), evaluate on test + 95% CIs."""
    paths.ensure_dirs()
    y_test = pred_df[target].to_numpy(dtype=np.int8)
    w_test = pred_df["treatment"].to_numpy(dtype=np.int8)
    exp_test = (
        pred_df["exposure"].to_numpy(dtype=np.int8) if "exposure" in pred_df.columns else None
    )

    all_keys = [
        k
        for k in ("t_learner", "x_learner", "lightgbm_uplift", "propensity_baseline")
        if k in pred_df.columns
    ]
    causal_keys = [k for k in CAUSAL_MODEL_KEYS if k in pred_df.columns]
    if not all_keys:
        raise ValueError("Prediction DataFrame must contain at least one model prediction column.")
    selection_pool = causal_keys if causal_keys else all_keys

    test_predictions = {k: pred_df[k].to_numpy(dtype=np.float64) for k in all_keys}

    # Zero-leakage selection: choose winning causal model & b* on validation split if provided
    selection_df = val_pred_df if val_pred_df is not None else pred_df
    selection_split = "validation" if val_pred_df is not None else "test"
    y_sel = selection_df[target].to_numpy(dtype=np.int8)
    w_sel = selection_df["treatment"].to_numpy(dtype=np.int8)

    sel_auqc = {
        k: compute_uplift_metrics(y_sel, selection_df[k].to_numpy(dtype=np.float64), w_sel)["auqc"]
        for k in selection_pool
    }
    best_model = max(sel_auqc, key=lambda k: sel_auqc[k])
    best_label = MODEL_DISPLAY_NAMES.get(best_model, best_model)
    best_sel_preds = selection_df[best_model].to_numpy(dtype=np.float64)
    best_test_preds = test_predictions[best_model]

    val_budget_df = simulate_budget_curve(
        y_true=y_sel,
        uplift_pred=best_sel_preds,
        treatment=w_sel,
        campaign_size=campaign_size,
        ad_cost_per_user=ad_cost_per_user,
        conversion_value=conversion_value,
    )
    val_optimal = find_optimal_budget(val_budget_df)
    b_star_frozen = float(val_optimal["b_star"])
    tau_threshold = float(np.quantile(best_sel_preds, max(0.0, 1.0 - b_star_frozen)))

    # Held-out test evaluation at frozen val-selected b* with 1,000-resample bootstrap 95% CIs
    test_optimal = evaluate_frozen_policy_with_bootstrap(
        y_true=y_test,
        uplift_pred=best_test_preds,
        treatment=w_test,
        b_star=b_star_frozen,
        campaign_size=campaign_size,
        ad_cost_per_user=ad_cost_per_user,
        conversion_value=conversion_value,
        exposure=exp_test,
        impression_cost_per_exposed=impression_cost_per_exposed,
        n_bootstrap=1000,
        seed=42,
    )
    test_optimal["tau_threshold_from_val"] = tau_threshold
    test_optimal["selection_split"] = selection_split  # type: ignore[assignment]

    propensity_eval: dict[str, float] | None = None
    propensity_budget_df: pd.DataFrame | None = None
    if "propensity_baseline" in test_predictions:
        prop_preds = test_predictions["propensity_baseline"]
        propensity_budget_df = simulate_budget_curve(
            y_true=y_test,
            uplift_pred=prop_preds,
            treatment=w_test,
            campaign_size=campaign_size,
            ad_cost_per_user=ad_cost_per_user,
            conversion_value=conversion_value,
            exposure=exp_test,
            impression_cost_per_exposed=impression_cost_per_exposed,
        )
        propensity_eval = evaluate_frozen_policy_with_bootstrap(
            y_true=y_test,
            uplift_pred=prop_preds,
            treatment=w_test,
            b_star=b_star_frozen,
            campaign_size=campaign_size,
            ad_cost_per_user=ad_cost_per_user,
            conversion_value=conversion_value,
            exposure=exp_test,
            impression_cost_per_exposed=impression_cost_per_exposed,
            n_bootstrap=1000,
            seed=42,
        )

    plot_qini_curves(
        y_true=y_test,
        treatment=w_test,
        predictions=test_predictions,
        out_path=paths.figures_dir / "qini_curves.png",
        target_label=target,
    )

    decile_df = compute_uplift_by_decile(y_test, best_test_preds, w_test, n_bins=10)
    calibration = compute_calibration_error(decile_df)
    ate = compute_uplift_metrics(y_test, best_test_preds, w_test)["ate_test"]
    plot_uplift_by_decile(
        decile_df=decile_df,
        ate=ate,
        model_label=best_label,
        out_path=paths.figures_dir / "uplift_by_decile.png",
        target_label=target,
    )

    test_budget_df = simulate_budget_curve(
        y_true=y_test,
        uplift_pred=best_test_preds,
        treatment=w_test,
        campaign_size=campaign_size,
        ad_cost_per_user=ad_cost_per_user,
        conversion_value=conversion_value,
        exposure=exp_test,
        impression_cost_per_exposed=impression_cost_per_exposed,
    )
    plot_net_roi_vs_budget(
        budget_df=test_budget_df,
        optimal=test_optimal,
        model_label=best_label,
        out_path=paths.figures_dir / "net_roi_vs_budget.png",
        propensity_budget_df=propensity_budget_df,
    )

    sensitivity_df = compute_sensitivity_grid(
        y_true=y_test,
        uplift_pred=best_test_preds,
        treatment=w_test,
        campaign_size=campaign_size,
    )
    sensitivity_df.to_csv(paths.sensitivity_csv, index=False)

    existing: dict[str, object]
    if paths.metrics_json.exists():
        existing = json.loads(paths.metrics_json.read_text(encoding="utf-8"))
    else:
        existing = {}

    imp_block = existing.get("causal_feature_importance")
    if isinstance(imp_block, dict) and imp_block.get("features"):
        features_list = imp_block["features"]
        if isinstance(features_list, list) and len(features_list) > 0:
            plot_causal_feature_importance(
                importance_records=features_list,
                model_label=best_label,
                out_path=paths.figures_dir / "causal_feature_importance.png",
            )

    budget_summary: dict[str, object] = {
        "target": target,
        "selection_split": selection_split,
        "best_model": best_model,
        "best_model_label": best_label,
        "campaign_size": campaign_size,
        "ad_cost_per_user_usd": ad_cost_per_user,
        "impression_cost_per_exposed_usd": impression_cost_per_exposed,
        "conversion_value_usd": conversion_value,
        "tau_threshold": tau_threshold,
        "validation_selection": val_optimal,
        "optimal_cutoff": test_optimal,
        "propensity_baseline_at_b_star": propensity_eval,
        "calibration": calibration,
        "deciles": decile_df.to_dict(orient="records"),
    }

    existing["budget_optimization"] = budget_summary
    paths.metrics_json.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return budget_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize budget and render executive ROI charts.")
    parser.add_argument("--target", type=str, default="conversion")
    parser.add_argument("--campaign-size", type=int, default=DEFAULT_CAMPAIGN_SIZE)
    parser.add_argument("--ad-cost", type=float, default=DEFAULT_AD_COST_USD)
    parser.add_argument("--impression-cost", type=float, default=DEFAULT_IMPRESSION_COST_USD)
    parser.add_argument("--conv-value", type=float, default=DEFAULT_CONVERSION_VALUE_USD)
    args = parser.parse_args()

    paths = ProjectPaths.from_root()
    test_path = paths.test_predictions_parquet(args.target)
    val_path = paths.val_predictions_parquet(args.target)
    test_df = pd.read_parquet(test_path)
    val_df = pd.read_parquet(val_path) if val_path.exists() else None
    summary = generate_all_charts(
        pred_df=test_df,
        val_pred_df=val_df,
        paths=paths,
        target=args.target,
        campaign_size=args.campaign_size,
        ad_cost_per_user=args.ad_cost,
        conversion_value=args.conv_value,
        impression_cost_per_exposed=args.impression_cost,
    )
    opt = summary["optimal_cutoff"]
    assert isinstance(opt, dict)
    print(
        f"Optimization complete | Selection={summary['selection_split']} | "
        f"Best={summary['best_model_label']} | b*={opt['b_star_pct']:.0f}% | "
        f"Test Profit=${opt['max_net_profit_usd']:,.2f} "
        f"[{opt['net_profit_ci95_low_usd']:,.2f}, {opt['net_profit_ci95_high_usd']:,.2f}] | "
        f"ROI={opt['roi_at_b_star_pct']:+.1f}%"
    )


if __name__ == "__main__":
    main()
