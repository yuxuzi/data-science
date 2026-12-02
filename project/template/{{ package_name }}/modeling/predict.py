"""Score the processed features with the saved model and write the probabilities."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from ..config import (
    FEATURE_COLUMNS,
    FEATURES_NAME,
    ID_COLUMN,
    MODEL_NAME,
    MODELS_DIR,
    PREDICTIONS_NAME,
    PROCESSED_DATA_DIR,
)

DECISION_THRESHOLD = 0.5


def load_model(models_dir: Path = MODELS_DIR) -> Pipeline:
    """Load the saved pipeline. Raise FileNotFoundError if training has not run yet."""
    path = models_dir / MODEL_NAME
    if not path.exists():
        raise FileNotFoundError(f"no model at {path}; run the train command first")
    model = joblib.load(path)
    if not isinstance(model, Pipeline):
        raise TypeError(f"{path} does not hold a scikit-learn Pipeline")
    return model


def predict(processed_dir: Path = PROCESSED_DATA_DIR, models_dir: Path = MODELS_DIR) -> Path:
    """Write each customer's churn probability and 0/1 prediction to ``processed_dir``."""
    model = load_model(models_dir)
    frame = pd.read_csv(processed_dir / FEATURES_NAME)
    scores = model.predict_proba(frame[list(FEATURE_COLUMNS)])[:, 1]
    output = pd.DataFrame(
        {
            ID_COLUMN: frame[ID_COLUMN],
            "churn_probability": scores.round(4),
            "predicted_churn": (scores >= DECISION_THRESHOLD).astype(int),
        }
    )
    path = processed_dir / PREDICTIONS_NAME
    output.to_csv(path, index=False)
    return path
