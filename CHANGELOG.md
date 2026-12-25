# Changelog

## Unreleased 0.2.0

New rules:

- PG007: a model scored only on its own training rows.
- PG008: time-series leakage (shuffled splits of lag features, features that look ahead).
- PG009: group leakage (rows of one patient, user or star on both sides of a split).

PG001 to PG006 find more:

- Pandas and numpy statistics before cross-validation, and `CalibratedClassifierCV` (PG004).
- Splits written by hand: slices, masks, `sample` with `drop`, index arrays and `KFold` loops.
- Classes and methods, in the scanned file and in project modules.
- Parts of XGBoost, LightGBM, Keras, PyTorch and Polars.

They also change in these ways:

- Trailing windows such as `rolling(7).mean()` are no longer PG003 or PG004.
- A preprocessor fitted before the split is not reported when what it learned is never used,
  or when it is fitted again before use.

Command line and integrations:

- `--hints` suggests a fix under each finding. `--diff` and `--fix` (experimental) rewrite a few
  simple cases in `.py` files.
- `--format json` and `--format sarif` (SARIF 2.1.0, for GitHub code scanning),
  `--output FILE` and `--version`. Exit codes are unchanged.
- A pre-commit hook, `pipeguard`.
- A GitHub Action that scans a repository, writes SARIF and can upload it.
- The first version meant for PyPI, as `pipeguard-ml`.

## 0.1.0

- Rules PG001 to PG006 for scripts and notebooks. Not published to PyPI.
