"""Draw one overview figure of the processed features and save it as PNG in reports/figures."""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from .config import FEATURES_NAME, FIGURE_NAME, FIGURES_DIR, PROCESSED_DATA_DIR, TARGET


def plot_overview(
    processed_dir: Path = PROCESSED_DATA_DIR, figures_dir: Path = FIGURES_DIR
) -> Path:
    """Plot the class balance and the spend distribution per class; return the PNG path."""
    frame = pd.read_csv(processed_dir / FEATURES_NAME)
    figure = Figure(figsize=(10, 4), layout="constrained")
    balance, spend = figure.subplots(1, 2)
    balance.bar(
        ["retained", "churned"],
        [int((frame[TARGET] == 0).sum()), int((frame[TARGET] == 1).sum())],
    )
    balance.set_title("Customers per class")
    for value, label in ((0, "retained"), (1, "churned")):
        spend.hist(
            frame.loc[frame[TARGET] == value, "monthly_spend"], bins=15, alpha=0.6, label=label
        )
    spend.set_title("Monthly spend by class")
    spend.legend()
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / FIGURE_NAME
    figure.savefig(path, dpi=120)
    return path
