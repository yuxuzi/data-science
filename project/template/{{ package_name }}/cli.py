"""Typer command-line interface: one command per step, each a thin call into the package."""

from pathlib import Path
from typing import Annotated, NoReturn

import typer

from .config import (
    FIGURES_DIR,
    INTERIM_DATA_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RAW_FILE,
    REPORTS_DIR,
)
from .dataset import make_dataset
from .features import build_features
from .modeling.predict import predict
from .modeling.train import train
from .plots import plot_overview

app = typer.Typer(
    help="Run the churn example one step at a time.", no_args_is_help=True, add_completion=False
)


def _fail(exc: Exception) -> NoReturn:
    typer.echo(f"error: {exc}", err=True)
    raise typer.Exit(code=1)


@app.command("make-dataset")
def make_dataset_command(
    output: Annotated[Path, typer.Option(help="CSV to write.")] = RAW_FILE,
    rows: Annotated[int, typer.Option(min=10, help="Number of synthetic customers.")] = 200,
) -> None:
    """Generate the synthetic raw dataset."""
    typer.echo(f"wrote {make_dataset(output=output, n_rows=rows)}")


@app.command("build-features")
def build_features_command(
    raw: Annotated[Path, typer.Option(help="Raw CSV to read.")] = RAW_FILE,
    interim_dir: Annotated[Path, typer.Option(help="Folder for the cleaned table.")] = (
        INTERIM_DATA_DIR
    ),
    processed_dir: Annotated[Path, typer.Option(help="Folder for the features.")] = (
        PROCESSED_DATA_DIR
    ),
) -> None:
    """Clean the raw table and build the model features."""
    try:
        path = build_features(raw_path=raw, interim_dir=interim_dir, processed_dir=processed_dir)
    except (FileNotFoundError, ValueError) as exc:
        _fail(exc)
    typer.echo(f"wrote {path}")


@app.command("train")
def train_command(
    processed_dir: Annotated[Path, typer.Option(help="Folder with features.csv.")] = (
        PROCESSED_DATA_DIR
    ),
    models_dir: Annotated[Path, typer.Option(help="Folder for the model.")] = MODELS_DIR,
    reports_dir: Annotated[Path, typer.Option(help="Folder for the metrics.")] = REPORTS_DIR,
) -> None:
    """Train the model and report its holdout metrics."""
    try:
        result = train(processed_dir=processed_dir, models_dir=models_dir, reports_dir=reports_dir)
    except (FileNotFoundError, ValueError) as exc:
        _fail(exc)
    typer.echo(f"accuracy={result.accuracy:.3f} roc_auc={result.roc_auc:.3f}")


@app.command("predict")
def predict_command(
    processed_dir: Annotated[Path, typer.Option(help="Folder with features.csv.")] = (
        PROCESSED_DATA_DIR
    ),
    models_dir: Annotated[Path, typer.Option(help="Folder with the model.")] = MODELS_DIR,
) -> None:
    """Score every customer with the saved model."""
    try:
        path = predict(processed_dir=processed_dir, models_dir=models_dir)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        _fail(exc)
    typer.echo(f"wrote {path}")


@app.command("plots")
def plots_command(
    processed_dir: Annotated[Path, typer.Option(help="Folder with features.csv.")] = (
        PROCESSED_DATA_DIR
    ),
    figures_dir: Annotated[Path, typer.Option(help="Folder for the figure.")] = FIGURES_DIR,
) -> None:
    """Draw the overview figure."""
    try:
        path = plot_overview(processed_dir=processed_dir, figures_dir=figures_dir)
    except FileNotFoundError as exc:
        _fail(exc)
    typer.echo(f"wrote {path}")


def main() -> None:
    """Run the command-line interface."""
    app()
