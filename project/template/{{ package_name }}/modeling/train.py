"""Train a scikit-learn pipeline on the processed features, then save it with its metrics."""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import (
    FEATURE_COLUMNS,
    FEATURES_NAME,
    METRICS_NAME,
    MODEL_NAME,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    TARGET,
)


@dataclass(frozen=True)
class TrainResult:
    """Holdout metrics and the path of the saved model."""

    accuracy: float
    roc_auc: float
    model_path: Path


def build_model() -> Pipeline:
    """Return an unfitted pipeline: standardise the features, then fit logistic regression."""
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("classify", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
        ]
    )


def train(
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    test_size: float = 0.25,
) -> TrainResult:
    """Fit on a stratified split, score the holdout, and save the model and its metrics."""
    frame = pd.read_csv(processed_dir / FEATURES_NAME)
    labels = frame[TARGET]
    if labels.nunique() < 2:
        raise ValueError("training needs both churned and retained customers in the features")
    features = frame[list(FEATURE_COLUMNS)]
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size, random_state=RANDOM_SEED, stratify=labels
    )
    model = build_model()
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    scores = model.predict_proba(x_test)[:, 1]
    accuracy = float(accuracy_score(y_test, predicted))
    roc_auc = float(roc_auc_score(y_test, scores))

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / MODEL_NAME
    joblib.dump(model, model_path)
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"accuracy": accuracy, "roc_auc": roc_auc, "holdout_rows": len(y_test)}
    (reports_dir / METRICS_NAME).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return TrainResult(accuracy=accuracy, roc_auc=roc_auc, model_path=model_path)
