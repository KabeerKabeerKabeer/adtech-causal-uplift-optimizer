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
