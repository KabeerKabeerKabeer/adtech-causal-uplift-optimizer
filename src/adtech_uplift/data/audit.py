"""RCT covariate balance (SMD), baseline rates, and ATE + 95% CI audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.adtech_uplift.config import FEATURE_COLS, ProjectPaths
from src.adtech_uplift.data.ingest import load_processed_slice


def compute_covariate_balance(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Compute Standardized Mean Difference (SMD) across features for W=1 vs W=0."""
    cols = feature_cols if feature_cols is not None else FEATURE_COLS
    w = df["treatment"].to_numpy(dtype=np.int8)
    t_mask = w == 1
    c_mask = w == 0
    if not np.any(t_mask) or not np.any(c_mask):
        raise ValueError("Both treatment (1) and control (0) groups must be non-empty.")

    rows: list[dict[str, float | str | bool]] = []
    for col in cols:
        vals = df[col].to_numpy(dtype=np.float64)
        vt = vals[t_mask]
        vc = vals[c_mask]
        mean_t = float(np.mean(vt))
        mean_c = float(np.mean(vc))
        var_t = float(np.var(vt, ddof=1)) if len(vt) > 1 else 0.0
        var_c = float(np.var(vc, ddof=1)) if len(vc) > 1 else 0.0
        pooled_sd = float(np.sqrt(0.5 * (var_t + var_c)))
        smd = (mean_t - mean_c) / pooled_sd if pooled_sd > 1e-12 else 0.0
        rows.append(
            {
                "feature": col,
                "mean_treat": mean_t,
                "mean_ctrl": mean_c,
                "smd": smd,
                "abs_smd": abs(smd),
                "balanced_lt_0_05": abs(smd) < 0.05,
            }
        )
    return pd.DataFrame(rows)


def compute_ate_summary(df: pd.DataFrame, target_col: str) -> dict[str, float | int | str]:
    """Compute baseline rates, Neyman ATE, 95% CI, relative lift, and p-value."""
    w = df["treatment"].to_numpy(dtype=np.int8)
    y = df[target_col].to_numpy(dtype=np.float64)
    yt = y[w == 1]
    yc = y[w == 0]
    n_t = int(len(yt))
    n_c = int(len(yc))
    if n_t == 0 or n_c == 0:
        raise ValueError("Treatment and control groups must both be non-empty.")

    rate_all = float(np.mean(y))
    rate_t = float(np.mean(yt))
    rate_c = float(np.mean(yc))
    ate = rate_t - rate_c

    var_t = float(np.var(yt, ddof=1)) if n_t > 1 else 0.0
    var_c = float(np.var(yc, ddof=1)) if n_c > 1 else 0.0
    se = float(np.sqrt((var_t / n_t) + (var_c / n_c)))
    ci_low = ate - 1.96 * se
    ci_high = ate + 1.96 * se
    rel_uplift_pct = (ate / rate_c * 100.0) if rate_c > 1e-12 else 0.0
    z_stat = (ate / se) if se > 1e-12 else 0.0
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))

    return {
        "target": target_col,
        "n_total": int(len(y)),
        "n_treat": n_t,
        "n_ctrl": n_c,
        "overall_rate": rate_all,
        "treat_rate": rate_t,
        "ctrl_rate": rate_c,
        "ate": ate,
        "se": se,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "relative_uplift_pct": rel_uplift_pct,
        "p_value": p_val,
    }


def plot_covariate_balance(balance_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot |SMD| across covariates f0..f11 against the 0.05 RCT threshold."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = balance_df.sort_values("abs_smd", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=300)
    colors = ["#1b9e77" if v < 0.05 else "#d95f02" for v in ordered["abs_smd"]]
    ax.barh(ordered["feature"], ordered["abs_smd"], color=colors, edgecolor="#222222", alpha=0.9)
    ax.axvline(0.05, color="#b2182b", linestyle="--", linewidth=1.6, label="|SMD| = 0.05 threshold")
    ax.set_xlabel("Absolute Standardized Mean Difference |SMD|")
    ax.set_ylabel("Feature")
    ax.set_title("RCT Randomization Audit: Covariate Balance (Treatment vs Control)")
    ax.set_xlim(0.0, max(0.06, float(ordered["abs_smd"].max()) * 1.25))
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_audit(
    parquet_path: Path,
    audit_json_path: Path,
    figure_path: Path,
) -> dict[str, object]:
    """Execute full RCT balance and baseline ATE audit and save artifacts."""
    df = load_processed_slice(parquet_path)
    balance_df = compute_covariate_balance(df)
    plot_covariate_balance(balance_df, figure_path)

    treatment_ratio = float(df["treatment"].mean())
    exposure_rate = float(df["exposure"].mean())
    conv_ate = compute_ate_summary(df, "conversion")
    visit_ate = compute_ate_summary(df, "visit")

    max_abs_smd = float(balance_df["abs_smd"].max())
    summary: dict[str, object] = {
        "n_rows": int(len(df)),
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
        "treatment_ratio": treatment_ratio,
        "exposure_rate": exposure_rate,
        "max_abs_smd": max_abs_smd,
        "all_covariates_balanced_lt_0_05": max_abs_smd < 0.05,
        "covariate_balance": balance_df.to_dict(orient="records"),
        "ate_conversion": conv_ate,
        "ate_visit": visit_ate,
    }

    audit_json_path.parent.mkdir(parents=True, exist_ok=True)
    audit_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Criteo RCT balance and ATE audit.")
    parser.add_argument("--parquet", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-fig", type=Path, default=None)
    args = parser.parse_args()

    paths = ProjectPaths.from_root()
    paths.ensure_dirs()
    summary = run_audit(
        parquet_path=args.parquet or paths.processed_parquet,
        audit_json_path=args.out_json or paths.audit_json,
        figure_path=args.out_fig or (paths.figures_dir / "covariate_balance_smd.png"),
    )
    print(
        f"Audit complete | rows={summary['n_rows']:,} | "
        f"treat_ratio={summary['treatment_ratio']:.4f} | "
        f"max_abs_smd={summary['max_abs_smd']:.5f}"
    )


if __name__ == "__main__":
    main()
