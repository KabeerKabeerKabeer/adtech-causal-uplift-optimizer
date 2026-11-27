"""Verify local pipeline artifacts and print zero-fabrication README summary tables."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.adtech_uplift.config import ProjectPaths


def summarize_verified_artifacts(root: Path | None = None) -> str:
    """Validate outputs across audit, modeling, optimization, and figures."""
    paths = ProjectPaths.from_root(root)
    if not paths.audit_json.exists():
        raise FileNotFoundError(f"Missing audit report: {paths.audit_json}")
    if not paths.metrics_json.exists():
        raise FileNotFoundError(f"Missing metrics report: {paths.metrics_json}")
    if not paths.sensitivity_csv.exists():
        raise FileNotFoundError(f"Missing sensitivity table: {paths.sensitivity_csv}")

    expected_figs = (
        "covariate_balance_smd.png",
        "qini_curves.png",
        "uplift_by_decile.png",
        "net_roi_vs_budget.png",
        "causal_feature_importance.png",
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

    bo = metrics["budget_optimization"]
    opt = bo["optimal_cutoff"]
    prop_opt = bo.get("propensity_baseline_at_b_star")
    best_model = bo["best_model"]
    cal = bo.get("calibration", {})
    late = metrics.get("late_exposure_audit", {}).get("conversion", {})

    lines = [
        f"Verified Audit: rows={audit['n_rows']:,}, "
        f"treatment_ratio={audit['treatment_ratio']:.4f}, "
        f"max_abs_smd={audit['max_abs_smd']:.5f}",
        "",
        "| Model | Target | Val AUQC | Test AUQC | Test AUUC | Test Uplift@10% | Test Uplift@20% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    display_names = {
        "t_learner": "T-Learner",
        "x_learner": "X-Learner",
        "lightgbm_uplift": "LightGBM Uplift (`Z_TO`)",
        "propensity_baseline": "Propensity Baseline `P(Y=1|X)`",
    }

    for target in ("conversion", "visit"):
        target_dict = metrics["targets"].get(target, {})
        for key in ("t_learner", "x_learner", "lightgbm_uplift", "propensity_baseline"):
            row = target_dict.get(key)
            if row is None:
                continue
            label = display_names.get(key, key)
            lines.append(
                f"| **{label}** | `{target}` | {row['val_auqc']:.4f} | {row['auqc']:.4f} | "
                f"{row['auuc']:.4f} | {row['uplift_at_10']:.5f} | {row['uplift_at_20']:.5f} |"
            )

    lines.extend(
        [
            "",
            "Zero-Leakage Policy Evaluation "
            "(Val-Selected -> Held-Out Test, 1,000-Bootstrap 95% CI):",
            f"- Winning causal model (selected on {bo['selection_split']}): "
            f"{bo['best_model_label']} (key={best_model})",
            f"- Frozen cutoff b*={opt['b_star_pct']:.0f}% "
            f"(tau_threshold={bo['tau_threshold']:.6f}, "
            f"saves {opt['spend_saved_vs_blanket_pct']:.0f}% spend)",
            f"- Test Net Profit: ${opt['max_net_profit_usd']:,.2f} "
            f"(95% CI: [${opt['net_profit_ci95_low_usd']:,.2f}, "
            f"${opt['net_profit_ci95_high_usd']:,.2f}])",
            f"- Test Net ROI: {opt['roi_at_b_star_pct']:+.1f}% "
            f"(95% CI: [{opt['roi_ci95_low_pct']:+.1f}%, {opt['roi_ci95_high_pct']:+.1f}%])",
            f"- Test Blanket Targeting Profit: ${opt['blanket_net_profit_usd']:,.2f} "
            f"(ROI = {opt['blanket_roi_pct']:+.1f}%)",
            f"- Profit Lift vs. Blanket: +${opt['profit_lift_vs_blanket_usd']:,.2f} "
            f"(95% CI: [${opt['profit_lift_ci95_low_usd']:,.2f}, "
            f"${opt['profit_lift_ci95_high_usd']:,.2f}])",
        ]
    )

    if prop_opt:
        lines.append(
            f"- Propensity Baseline @ same b*={opt['b_star_pct']:.0f}%: "
            f"Net Profit = ${prop_opt['max_net_profit_usd']:,.2f} "
            f"(95% CI: [${prop_opt['net_profit_ci95_low_usd']:,.2f}, "
            f"${prop_opt['net_profit_ci95_high_usd']:,.2f}]), "
            f"ROI = {prop_opt['roi_at_b_star_pct']:+.1f}%"
        )

    if late:
        imp_cost = opt.get("impression_cost_per_exposed_usd", 0.0)
        lines.extend(
            [
                "",
                "ITT vs. Exposure (Wald LATE & CPM Realism):",
                f"- Test Conversion ITT ATE = {late['itt_ate'] * 100:.4f} pp | "
                f"Exposure Rate (W=1) = {late['exposure_rate_treat'] * 100:.2f}% | "
                f"Wald LATE = {late['wald_late'] * 100:.2f} pp",
                f"- Exposure-based CPM (${imp_cost:.2f}/exposed): "
                f"Top {opt['b_star_pct']:.0f}% Exposure Rate = "
                f"{opt.get('exposure_rate_in_top_b_star', 0.0) * 100:.2f}% | "
                f"CPM Net Profit = ${opt.get('cpm_net_profit_at_b_star_usd', 0.0):,.2f} "
                f"(ROI = {opt.get('cpm_roi_at_b_star_pct', 0.0):+.1f}%) vs. Blanket CPM Profit = "
                f"${opt.get('cpm_blanket_net_profit_usd', 0.0):,.2f} "
                f"(ROI = {opt.get('cpm_blanket_roi_pct', 0.0):+.1f}%)",
            ]
        )

    if cal:
        lines.append(
            f"- Decile Calibration RMSE: {cal['decile_calibration_rmse'] * 100:.4f} pp "
            f"(MAE: {cal['decile_calibration_mae'] * 100:.4f} pp)"
        )

    imp_feats = metrics.get("causal_feature_importance", {}).get("features", [])
    if imp_feats:
        top3 = ", ".join(f"{f['feature']} ({f['auqc_drop_mean']:+.4f})" for f in imp_feats[:5])
        lines.append(f"- Top Causal Features (AUQC drop): {top3}")

    lines.extend(["", f"Sensitivity Grid Rows: {len(sensitivity)}"])
    return "\n".join(lines)


def main() -> None:
    print(summarize_verified_artifacts())


if __name__ == "__main__":
    main()
