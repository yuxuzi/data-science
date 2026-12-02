"""Clean the raw table into the interim stage, then build model features in the processed stage."""

from pathlib import Path

import pandas as pd

from .config import (
    CLEAN_NAME,
    FEATURE_COLUMNS,
    FEATURES_NAME,
    ID_COLUMN,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    RAW_FILE,
    TARGET,
)

REQUIRED_COLUMNS: tuple[str, ...] = (
    ID_COLUMN,
    "tenure_months",
    "monthly_spend",
    "support_calls",
    TARGET,
)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop incomplete, duplicate, and impossible rows. Raise ValueError on a missing column."""
    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"raw data is missing columns: {', '.join(missing)}")
    frame = raw.dropna(subset=list(REQUIRED_COLUMNS)).drop_duplicates(subset=ID_COLUMN)
    frame = frame[(frame["tenure_months"] > 0) & (frame["monthly_spend"] >= 0)]
    return frame.reset_index(drop=True)


def add_features(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with ``spend_per_tenure``: monthly spend divided by months of tenure."""
    frame = cleaned.copy()
    frame["spend_per_tenure"] = frame["monthly_spend"] / frame["tenure_months"]
    return frame


def build_features(
    raw_path: Path = RAW_FILE,
    interim_dir: Path = INTERIM_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> Path:
    """Write the cleaned table to ``interim_dir`` and the features to ``processed_dir``."""
    cleaned = clean(pd.read_csv(raw_path))
    interim_dir.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(interim_dir / CLEAN_NAME, index=False)
    processed_dir.mkdir(parents=True, exist_ok=True)
    features = add_features(cleaned)[[ID_COLUMN, *FEATURE_COLUMNS, TARGET]]
    output = processed_dir / FEATURES_NAME
    features.to_csv(output, index=False)
    return output
