# Data science projects

A reference pack provided by the pytemplate-hub maintainer. Adapted from
[drivendataorg/cookiecutter-data-science](https://github.com/drivendataorg/cookiecutter-data-science)
(MIT); not affiliated with or endorsed by its authors.

A starting point for a data science project in Python: the staged data folders, notebooks, reports,
and references of a cookiecutter-data-science layout, plus a small typed package with one Typer
command per step. It runs pandas and scikit-learn on a synthetic dataset that the first step
generates in code, so it needs no download and no account.

## What you get

```text
my-analysis/
  pyproject.toml          # uv_build, ruff, mypy strict, pytest
  README.md  AGENTS.md  CLAUDE.md  .gitignore  .copier-answers.yml
  data/                   # raw, interim, processed, external (each with .gitkeep; contents ignored)
  models/  references/  reports/figures/
  notebooks/              # naming convention in README.md (notebooks component adds an example)
  my_analysis/
    config.py             # paths and constants
    dataset.py            # synthetic raw table
    features.py           # clean (interim) and build features (processed)
    plots.py              # overview figure as PNG
    cli.py                # Typer: make-dataset, build-features, train, predict, plots
    modeling/train.py     # scikit-learn pipeline, holdout metrics, joblib model
    modeling/predict.py   # probabilities from the saved model
  tests/                  # offline tests on temporary folders
```

## Profiles and components

| Kind | Name | What you get |
| --- | --- | --- |
| Profile `project` (cli) | Data science project | The layout above. Python 3.11 to 3.15; pandas, scikit-learn, matplotlib, joblib, Typer. |
| Component `notebooks` | Notebooks | JupyterLab and ipykernel in the dev group, one example notebook with no saved outputs, and a test that checks it. |

## Create a project

```bash
uvx pytemplate-uv@latest create my-analysis -p project --template gh:yuxuzi/data-science --template-ref v1.0.0 -y
```

Add `-c notebooks` to include the notebooks component.

## What the generated checks run

`uv sync`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy <package> tests`, and
`uv run pytest`. The tests run offline on synthetic data in temporary folders. They do not check
real data, the notebook's analysis, or the model's quality beyond the holdout metrics on the
synthetic table.

## Customize this pack

Fork the repository, edit the files under `project/template/`, bump `version` in
`pytemplate-pack.toml`, and tag the commit. Create projects from your fork with
`--template gh:<you>/<fork> --template-ref <tag>`.

## Differences from the original

- Dropped the Makefile, `setup.cfg`, pip, and the pipenv, poetry, conda, and pixi options; uv is the
  only tool.
- Added a Typer command per step, a typed package with `py.typed`, strict mypy, ruff, and offline tests.
- Replaced downloads and Sphinx docs with a synthetic dataset generated in code.
- Dropped the cloud storage and dataset-sync hooks, and the deprecated `cookiecutter` prompts.
- Kept the staged data folders, the notebook naming convention, `models/`, `reports/`, and `references/`.

## License

MIT. The pack's `LICENSE` keeps the original DrivenData, Inc. copyright line and adds
`Copyright (c) 2026 yuxuzi`. A generated project's license is the `license` answer you give.
