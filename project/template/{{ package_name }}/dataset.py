"""Make the raw dataset: a small synthetic customer table generated in code, with no download."""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import ID_COLUMN, RANDOM_SEED, RAW_FILE, TARGET


def make_synthetic_dataset(n_rows: int = 200, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Return a seeded table of customers whose churn depends on tenure, spend, and calls."""
    if n_rows < 10:
        raise ValueError(f"n_rows must be at least 10, got {n_rows}")
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, size=n_rows)
    spend = np.round(np.clip(rng.normal(55.0, 18.0, size=n_rows), 5.0, None), 2)
    calls = rng.poisson(1.5, size=n_rows)
    logit = 1.5 - 0.06 * tenure + 0.02 * (spend - 55.0) + 0.5 * calls
    churn_probability = 1.0 / (1.0 + np.exp(-logit))
    churned = (rng.random(n_rows) < churn_probability).astype(int)
    return pd.DataFrame(
        {
            ID_COLUMN: np.arange(1, n_rows + 1),
            "tenure_months": tenure,
            "monthly_spend": spend,
            "support_calls": calls,
            TARGET: churned,
        }
    )


def make_dataset(output: Path = RAW_FILE, n_rows: int = 200, seed: int = RANDOM_SEED) -> Path:
    """Write the synthetic table to ``output`` as CSV and return that path."""
    frame = make_synthetic_dataset(n_rows=n_rows, seed=seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return output
