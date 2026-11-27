"""Verify local pipeline artifacts and print zero-fabrication README summary tables."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.adtech_uplift.config import ProjectPaths


def summarize_verified_artifacts(root: Path | None = None) -> str:
    """Validate outputs from Milestones 1-3 and format Markdown tables."""
    paths = ProjectPaths.from_root(root)
    if not paths.audit_json.exists():
        raise FileNotFoundError(f"Missing M1 audit report: {paths.audit_json}")
    if not paths.metrics_json.exists():
        raise FileNotFoundError(f"Missing M2/M3 metrics report: {paths.metrics_json}")
    if not paths.sensitivity_csv.exists():
        raise FileNotFoundError(f"Missing M3 sensitivity table: {paths.sensitivity_csv}")

    expected_figs = (
        "covariate_balance_smd.png",
        "qini_curves.png",
        "uplift_by_decile.png",
        "net_roi_vs_budget.png",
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

    opt = metrics["budget_optimization"]["optimal_cutoff"]
    best_model = metrics["budget_optimization"]["best_model"]

    lines = [
        f"Verified Audit: rows={audit['n_rows']:,}, "
        f"treatment_ratio={audit['treatment_ratio']:.4f}, "
        f"max_abs_smd={audit['max_abs_smd']:.5f}",
        "",
        "| Model | Target | Normalized AUQC | AUUC | Uplift@20% | "
        "Peak Net Profit (USD) | Optimal Budget (`b*`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    display_names = {
        "t_learner": "T-Learner",
        "x_learner": "X-Learner",
        "lightgbm_uplift": "LightGBM Uplift (`Z_TO`)",
    }

    for target in ("conversion", "visit"):
        target_dict = metrics["targets"].get(target, {})
        for key in ("t_learner", "x_learner", "lightgbm_uplift"):
            row = target_dict.get(key)
            if row is None:
                continue
            label = display_names.get(key, key)
            if target == "conversion" and key == best_model:
                profit_str = f"${opt['max_net_profit_usd']:,.2f}"
                b_star_str = f"{opt['b_star_pct']:.0f}%"
            else:
                profit_str = "—"
                b_star_str = "—"
            lines.append(
                f"| **{label}** | `{target}` | {row['auqc']:.4f} | {row['auuc']:.4f} | "
                f"{row['uplift_at_20']:.5f} | {profit_str} | {b_star_str} |"
            )

    lines.extend(
        [
            "",
            "Budget Optimization Takeaway:",
            f"- Best conversion uplift model: {metrics['budget_optimization']['best_model_label']}",
            f"- Optimal targeting cutoff b*: {opt['b_star_pct']:.0f}% "
            f"(saves {opt['spend_saved_vs_blanket_pct']:.0f}% spend vs. blanket targeting)",
            f"- Peak Net Profit: ${opt['max_net_profit_usd']:,.2f} "
            f"(ROI = {opt['roi_at_b_star_pct']:+.1f}%, "
            f"lift vs. blanket = +${opt['profit_lift_vs_blanket_usd']:,.2f})",
            "",
            "Sensitivity Grid Preview:",
            sensitivity.to_string(index=False),
        ]
    )
    return "\n".join(lines)


def main() -> None:
    print(summarize_verified_artifacts())


if __name__ == "__main__":
    main()
