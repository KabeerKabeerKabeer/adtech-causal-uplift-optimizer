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
    req = urllib.request.Request(  # noqa: S310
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
