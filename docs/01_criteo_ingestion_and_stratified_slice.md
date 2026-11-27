[🏠 README](../README.md) · [🧭 START_HERE](../START_HERE.md) · [← Prev: M0 Prerequisites](./00_prerequisites_and_git_setup.md) · **M1 Ingestion & Audit** · [Next: M2 Causal Uplift →](./02_causal_uplift_models_and_mlflow.md)

# Milestone 1 — Criteo Uplift v2.1 Ingestion, 1M Stratified Slice & Randomization Audit

> **Milestone:** M1 — Authoritative Download, Two-Pass Streaming Slice & SMD Balance Check  
> **Depends On:** Milestone M0 (`uv sync`, `.env`, `git`/`gh`)  
> **Produces:** `src/__init__.py`, `src/adtech_uplift/config.py`, `src/adtech_uplift/data/{download,ingest,audit}.py`, `data/processed/criteo_uplift_1m.parquet`, `reports/audit_summary.json`, `reports/figures/covariate_balance_smd.png`  
> **Peak RAM Budget:** `< 150 MB` during 2-pass streaming; `~49.59 MiB` (`52 MB`) for the `1M` slice

---

## 1. Authoritative Dataset Source & HTTP 404 Warnings

> **CRITICAL URL WARNING:** Do **NOT** use the legacy Criteo or `scikit-uplift` URLs below—all three return `HTTP 404 Not Found`:
> - `http://go.criteo.net/criteo-research-uplift-v2.1.csv.gz` (`HTTP 404`)
> - `https://criteo-bucket.s3.eu-central-1.amazonaws.com/criteo.csv.gz` (`HTTP 404`)
> - `https://criteo-bucket.s3.eu-central-1.amazonaws.com/criteo10.csv.gz` (`HTTP 404`)

Use **ONLY** the verified Hugging Face mirror (`HTTP 200 OK`, `Content-Length: 311,422,618` bytes / `297 MiB`):

```text
https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz
```

---

## 2. Verified 16-Column Schema & Memory Proof

Despite older prose summaries mentioning 11 features, the live `criteo-research-uplift-v2.1.csv.gz` header contains **16 exact columns**: `f0` through `f11` (`12` numeric covariates) plus `4` binary indicators (`13,979,592` total rows, `~85%` treatment, `~4.70%` visit rate, `~0.292%` conversion rate):

| Columns | Count | Original CSV Dtype | Downcast Dtype | Bytes / Row | Rationale |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11` | 12 | `float64` (8 B) | `float32` (4 B) | `48 B` | Full precision preserved for tree splits |
| `treatment, conversion, visit, exposure` | 4 | `int64` (8 B) | `int8` (1 B) | `4 B` | Exact binary `0`/`1` indicators |
| **Total** | **16** | `128 B/row` | `float32` + `int8` | **`52 B/row`** | **`-59.38%` RAM reduction** |

### Two-Pass Chunked Streaming (`chunk_size = 250,000`, `target_rows = 1,000,000`)

1. **Pass 1 (Stratum Index Scan):** Streams only `["treatment", "conversion"]` as `int8` (`0.48 MiB/chunk`), constructs `stratum_id = 2 * treatment + conversion` (`13.33 MiB` total for `13.98M` rows), computes largest-remainder stratum allocations summing to `1,000,000`, draws seeded random indices (`seed = 42`), builds boolean `keep_mask` (`13.33 MiB`), and frees `stratum_id`.
2. **Pass 2 (Filtered Parquet Stream):** Streams all 16 columns in `250,000`-row `float32`/`int8` chunks (`12.40 MiB/chunk`), applies `keep_mask`, and writes `zstd`-compressed Arrow tables incrementally via `pyarrow.parquet.ParquetWriter` (`~25–35 MB` on disk, `49.59 MiB` in RAM). Peak RSS remains `< 150 MB`.

---

## 3. Create Package Init, Central Config & Data Modules

Create the package files below using UTF-8 without BOM (either in your editor or via PowerShell `[System.IO.File]::WriteAllText(..., [System.Text.UTF8Encoding]::new($false))`).

### `src/__init__.py`

```python
"""Top-level namespace package for AdTech Causal Uplift Optimizer."""
```

### `src/adtech_uplift/__init__.py`

```python
"""AdTech Causal Uplift Modeling & Marketing Budget Optimizer."""

__all__ = ["__version__"]
__version__ = "0.1.0"
```

### `src/adtech_uplift/config.py`

```python
"""Central configuration, dataset schema, and Windows-safe project paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

CRITEO_HF_URL: str = os.getenv(
    "CRITEO_DATA_URL",
    "https://huggingface.co/datasets/criteo/criteo-uplift/"
    "resolve/main/criteo-research-uplift-v2.1.csv.gz",
)
DEAD_CRITEO_URLS: tuple[str, str, str] = (
    "http://go.criteo.net/criteo-research-uplift-v2.1.csv.gz",
    "https://criteo-bucket.s3.eu-central-1.amazonaws.com/criteo.csv.gz",
    "https://criteo-bucket.s3.eu-central-1.amazonaws.com/criteo10.csv.gz",
)
EXPECTED_RAW_BYTES: int = 311_422_618
FULL_DATASET_ROWS: int = 13_979_592

FEATURE_COLS: list[str] = [f"f{i}" for i in range(12)]
BINARY_COLS: list[str] = ["treatment", "conversion", "visit", "exposure"]
ALL_COLS: list[str] = FEATURE_COLS + BINARY_COLS

DTYPE_MAP: dict[str, str] = {
    **{col: "float32" for col in FEATURE_COLS},
    **{col: "int8" for col in BINARY_COLS},
}

DEFAULT_CHUNK_SIZE: int = int(os.getenv("CRITEO_CHUNK_SIZE", "250000"))
DEFAULT_TARGET_ROWS: int = int(os.getenv("CRITEO_TARGET_ROWS", "1000000"))
DEFAULT_SEED: int = int(os.getenv("RANDOM_SEED", "42"))
DEFAULT_N_JOBS: int = int(os.getenv("N_JOBS", "4"))
DEFAULT_MLFLOW_URI: str = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
DEFAULT_EXPERIMENT_NAME: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "criteo-causal-uplift")

DEFAULT_CAMPAIGN_SIZE: int = int(os.getenv("CAMPAIGN_SIZE", "1000000"))
DEFAULT_AD_COST_USD: float = float(os.getenv("CAMPAIGN_AD_COST_USD", "0.08"))
DEFAULT_CONVERSION_VALUE_USD: float = float(os.getenv("CONVERSION_VALUE_USD", "50.0"))


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved workspace artifact paths."""

    root: Path
    raw_csv_gz: Path
    processed_parquet: Path
    reports_dir: Path
    figures_dir: Path
    models_dir: Path
    audit_json: Path
    metrics_json: Path
    sensitivity_csv: Path

    @classmethod
    def from_root(cls, root: Path | None = None) -> ProjectPaths:
        base = (root or Path.cwd()).resolve()
        reports_dir = base / "reports"
        return cls(
            root=base,
            raw_csv_gz=base / "data" / "raw" / "criteo-research-uplift-v2.1.csv.gz",
            processed_parquet=base / "data" / "processed" / "criteo_uplift_1m.parquet",
            reports_dir=reports_dir,
            figures_dir=reports_dir / "figures",
            models_dir=base / "models",
            audit_json=reports_dir / "audit_summary.json",
            metrics_json=reports_dir / "metrics.json",
            sensitivity_csv=reports_dir / "budget_sensitivity.csv",
        )

    def ensure_dirs(self) -> None:
        self.raw_csv_gz.parent.mkdir(parents=True, exist_ok=True)
        self.processed_parquet.parent.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def test_predictions_parquet(self, target: str) -> Path:
        return self.processed_parquet.parent / f"test_predictions_{target}.parquet"
```

### `src/adtech_uplift/data/__init__.py`

```python
"""Data acquisition, streaming ingestion, and RCT balance audit."""
```

### `src/adtech_uplift/data/download.py`

```python
"""Stream-download Criteo Uplift v2.1 from Hugging Face with integrity checks."""

from __future__ import annotations

import argparse
import gzip
import urllib.request
from pathlib import Path

from src.adtech_uplift.config import (
    ALL_COLS,
    CRITEO_HF_URL,
    EXPECTED_RAW_BYTES,
    ProjectPaths,
)


def verify_gzip_header(gz_path: Path) -> list[str]:
    """Verify gzip integrity and exact 16-column Criteo v2.1 header."""
    with gzip.open(gz_path, mode="rt", encoding="utf-8") as handle:
        header_line = handle.readline().strip()
    cols = header_line.split(",")
    if cols != ALL_COLS:
        raise ValueError(f"Unexpected header columns: got {cols}, expected {ALL_COLS}")
    return cols


def download_criteo(
    dest_path: Path,
    url: str = CRITEO_HF_URL,
    overwrite: bool = False,
    chunk_bytes: int = 1_048_576,
    expected_bytes: int | None = EXPECTED_RAW_BYTES,
) -> Path:
    """Download Criteo Uplift v2.1 compressed CSV atomically over HTTPS."""
    if not url.startswith("https://"):
        raise ValueError(f"Only HTTPS download URLs are permitted, got: {url}")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and not overwrite:
        verify_gzip_header(dest_path)
        return dest_path

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "adtech-causal-uplift-optimizer/0.1"},
    )
    downloaded = 0
    with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310
        content_len = resp.headers.get("Content-Length")
        total_bytes = int(content_len) if content_len and content_len.isdigit() else None
        with part_path.open("wb") as out_file:
            while True:
                buf = resp.read(chunk_bytes)
                if not buf:
                    break
                out_file.write(buf)
                downloaded += len(buf)
                if total_bytes and downloaded % (32 * chunk_bytes) < chunk_bytes:
                    pct = 100.0 * downloaded / total_bytes
                    print(
                        f"Downloaded {downloaded / 1e6:.1f} / {total_bytes / 1e6:.1f} MB "
                        f"({pct:.1f}%)"
                    )

    if expected_bytes is not None and downloaded != expected_bytes:
        part_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Size mismatch: downloaded {downloaded} bytes, expected {expected_bytes} bytes."
        )

    verify_gzip_header(part_path)
    part_path.replace(dest_path)
    print(f"Verified and saved: {dest_path} ({downloaded:,} bytes)")
    return dest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Criteo Uplift v2.1 from Hugging Face.")
    parser.add_argument("--dest", type=Path, default=None, help="Destination .csv.gz path")
    parser.add_argument("--overwrite", action="store_true", help="Re-download even if present")
    args = parser.parse_args()

    paths = ProjectPaths.from_root()
    paths.ensure_dirs()
    target_path = args.dest if args.dest is not None else paths.raw_csv_gz
    download_criteo(target_path, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
```

### `src/adtech_uplift/data/ingest.py`

```python
"""Two-pass 250K-row chunked streaming ingestion into 1M stratified Parquet."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.adtech_uplift.config import (
    ALL_COLS,
    BINARY_COLS,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_SEED,
    DEFAULT_TARGET_ROWS,
    DTYPE_MAP,
    FEATURE_COLS,
    ProjectPaths,
)

ARROW_SCHEMA = pa.schema(
    [*(pa.field(col, pa.float32()) for col in FEATURE_COLS)]
    + [*(pa.field(col, pa.int8()) for col in BINARY_COLS)]
)


def _allocate_stratum_counts(counts: np.ndarray, target_rows: int) -> np.ndarray:
    """Allocate exact integer sample counts per stratum using largest remainder."""
    total = int(counts.sum())
    if target_rows >= total:
        return counts.copy()
    exact = counts.astype(np.float64) * (target_rows / float(total))
    alloc = np.floor(exact).astype(np.int64)
    remainder = target_rows - int(alloc.sum())
    if remainder > 0:
        frac = exact - alloc
        order = np.argsort(-frac)
        for idx in order[:remainder]:
            if alloc[idx] < counts[idx]:
                alloc[idx] += 1
    return alloc


def stream_stratified_slice(
    raw_csv_gz: Path,
    out_parquet: Path,
    target_rows: int = DEFAULT_TARGET_ROWS,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    seed: int = DEFAULT_SEED,
) -> dict[str, float | int]:
    """Stream gzip CSV in typed chunks and write exact stratified Parquet slice."""
    if not raw_csv_gz.exists():
        raise FileNotFoundError(f"Raw Criteo file not found: {raw_csv_gz}")
    if target_rows <= 0 or chunk_size <= 0:
        raise ValueError("target_rows and chunk_size must be positive integers.")

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp_parquet = out_parquet.with_suffix(".parquet.part")

    # Pass 1: Read only (treatment, conversion) int8 columns (~0.48 MiB per 250K chunk)
    stratum_chunks: list[np.ndarray] = []
    for chunk in pd.read_csv(
        raw_csv_gz,
        compression="gzip",
        usecols=["treatment", "conversion"],
        dtype={"treatment": "int8", "conversion": "int8"},
        chunksize=chunk_size,
    ):
        strat = (chunk["treatment"].to_numpy(dtype=np.int8) * 2) + chunk["conversion"].to_numpy(
            dtype=np.int8
        )
        stratum_chunks.append(strat)

    stratum_ids = np.concatenate(stratum_chunks)
    del stratum_chunks
    total_rows = int(stratum_ids.shape[0])
    actual_target = min(target_rows, total_rows)

    counts = np.bincount(stratum_ids, minlength=4)
    alloc = _allocate_stratum_counts(counts, actual_target)

    rng = np.random.default_rng(seed)
    keep_mask = np.zeros(total_rows, dtype=bool)
    for strat_val in range(4):
        n_take = int(alloc[strat_val])
        if n_take == 0:
            continue
        strat_indices = np.flatnonzero(stratum_ids == strat_val)
        chosen = rng.choice(strat_indices, size=n_take, replace=False)
        keep_mask[chosen] = True

    del stratum_ids

    # Pass 2: Stream all 16 float32/int8 columns and append kept rows to ParquetWriter
    offset = 0
    rows_written = 0
    writer: pq.ParquetWriter | None = None
    try:
        for chunk in pd.read_csv(
            raw_csv_gz,
            compression="gzip",
            usecols=ALL_COLS,
            dtype=DTYPE_MAP,
            chunksize=chunk_size,
        ):
            n_chunk = len(chunk)
            local_mask = keep_mask[offset : offset + n_chunk]
            offset += n_chunk
            if not np.any(local_mask):
                continue

            filtered = chunk.loc[local_mask, ALL_COLS].reset_index(drop=True)
            table = pa.Table.from_pandas(filtered, schema=ARROW_SCHEMA, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp_parquet, ARROW_SCHEMA, compression="zstd")
            writer.write_table(table)
            rows_written += len(filtered)
    finally:
        if writer is not None:
            writer.close()

    tmp_parquet.replace(out_parquet)
    in_mem_mb = (rows_written * 52) / (1024 * 1024)
    disk_mb = out_parquet.stat().st_size / (1024 * 1024)
    return {
        "total_source_rows": total_rows,
        "rows_written": rows_written,
        "in_memory_mib": round(in_mem_mb, 2),
        "parquet_disk_mib": round(disk_mb, 2),
    }


def load_processed_slice(parquet_path: Path) -> pd.DataFrame:
    """Load the processed stratified Parquet slice preserving float32/int8 dtypes."""
    df = pd.read_parquet(parquet_path, columns=ALL_COLS)
    for col in FEATURE_COLS:
        if df[col].dtype != np.float32:
            df[col] = df[col].astype(np.float32)
    for col in BINARY_COLS:
        if df[col].dtype != np.int8:
            df[col] = df[col].astype(np.int8)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream Criteo gzip CSV to 1M stratified Parquet.")
    parser.add_argument("--raw", type=Path, default=None, help="Path to raw .csv.gz")
    parser.add_argument("--out", type=Path, default=None, help="Output .parquet path")
    parser.add_argument("--target-rows", type=int, default=DEFAULT_TARGET_ROWS)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    paths = ProjectPaths.from_root()
    paths.ensure_dirs()
    raw_path = args.raw if args.raw is not None else paths.raw_csv_gz
    out_path = args.out if args.out is not None else paths.processed_parquet
    summary = stream_stratified_slice(
        raw_csv_gz=raw_path,
        out_parquet=out_path,
        target_rows=args.target_rows,
        chunk_size=args.chunk_size,
        seed=args.seed,
    )
    print(f"Ingestion complete: {summary}")


if __name__ == "__main__":
    main()
```

### `src/adtech_uplift/data/audit.py`

Computes Austin (2009) equal-weight pooled Standardized Mean Difference (`|SMD| < 0.05` check across `f0` through `f11`), baseline rates, Neyman ATE, 95% confidence intervals, and plots `reports/figures/covariate_balance_smd.png`:

```python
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
```

---

## 4. Execute Ingestion & Randomization Audit (PowerShell 5.1)

Run one command per line inside `C:\Users\clain\Desktop\AdTech-Causal-Uplift-Optimizer`:

```powershell
uv run python -m src.adtech_uplift.data.download
uv run python -m src.adtech_uplift.data.ingest
uv run python -m src.adtech_uplift.data.audit
```

> **Alternative manual download via `curl.exe` (never bare `curl`):**
> `curl.exe -L -o data\raw\criteo-research-uplift-v2.1.csv.gz https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz`

---

## 5. Milestone 1 Checklist & Definition of Done

### Checklist
- [ ] `src/__init__.py`, `src/adtech_uplift/__init__.py`, `config.py`, and `data/{__init__,download,ingest,audit}.py` created cleanly.
- [ ] Raw archive verified at `311,422,618` bytes with exact 16-column header.
- [ ] `data/processed/criteo_uplift_1m.parquet` created (`1,000,000` rows, `float32`/`int8`, `~49.59 MiB` RAM).
- [ ] `reports/audit_summary.json` and `reports/figures/covariate_balance_smd.png` generated with `max(|SMD|) < 0.05`.

### Milestone 1 Definition of Done (Verification Checks)

```powershell
uv run python -c "import json, pandas as pd; df=pd.read_parquet('data/processed/criteo_uplift_1m.parquet'); a=json.load(open('reports/audit_summary.json')); assert len(df)==1_000_000; assert list(df.columns)==[f'f{i}' for i in range(12)]+['treatment','conversion','visit','exposure']; assert a['max_abs_smd'] < 0.05; print('M1_OK', df.shape, round(a['max_abs_smd'],5), round(a['treatment_ratio'],4))"
```

---

## 6. Milestone 1 Git & GitHub Checkpoint (Side-by-Side)

Verify that `data/raw/*.csv.gz` and `data/processed/*.parquet` are **ignored** before committing:

```powershell
git status
# Confirm data/ does NOT appear under Untracked files

git add src/__init__.py src/adtech_uplift/__init__.py src/adtech_uplift/config.py src/adtech_uplift/data/ reports/audit_summary.json reports/figures/covariate_balance_smd.png
git status
git commit -m "feat(m1): add Criteo v2.1 chunked streaming ingestion, 1M stratified slice, and SMD audit"
git push origin main
git log -n 2 --oneline
```

---

[🏠 README](../README.md) · [🧭 START_HERE](../START_HERE.md) · [← Prev: M0 Prerequisites](./00_prerequisites_and_git_setup.md) · **M1 Ingestion & Audit** · [Next: M2 Causal Uplift →](./02_causal_uplift_models_and_mlflow.md)
