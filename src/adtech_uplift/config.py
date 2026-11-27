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
DEFAULT_IMPRESSION_COST_USD: float = float(os.getenv("IMPRESSION_COST_USD", "2.25"))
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

    def val_predictions_parquet(self, target: str) -> Path:
        return self.processed_parquet.parent / f"val_predictions_{target}.parquet"

    def test_predictions_parquet(self, target: str) -> Path:
        return self.processed_parquet.parent / f"test_predictions_{target}.parquet"
