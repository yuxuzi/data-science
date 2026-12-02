"""Paths and constants shared by every step. Paths are resolved from this file's location."""

from pathlib import Path
from typing import Final

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]

DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
INTERIM_DATA_DIR: Final[Path] = DATA_DIR / "interim"
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"
EXTERNAL_DATA_DIR: Final[Path] = DATA_DIR / "external"
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
NOTEBOOKS_DIR: Final[Path] = PROJECT_ROOT / "notebooks"
REPORTS_DIR: Final[Path] = PROJECT_ROOT / "reports"
FIGURES_DIR: Final[Path] = REPORTS_DIR / "figures"
REFERENCES_DIR: Final[Path] = PROJECT_ROOT / "references"

RAW_FILE: Final[Path] = RAW_DATA_DIR / "synthetic_churn.csv"
CLEAN_NAME: Final = "clean.csv"
FEATURES_NAME: Final = "features.csv"
PREDICTIONS_NAME: Final = "predictions.csv"
MODEL_NAME: Final = "model.joblib"
METRICS_NAME: Final = "metrics.json"
FIGURE_NAME: Final = "churn_overview.png"

RANDOM_SEED: Final = 42
ID_COLUMN: Final = "customer_id"
TARGET: Final = "churned"
FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "tenure_months",
    "monthly_spend",
    "support_calls",
    "spend_per_tenure",
)
