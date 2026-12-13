# pipeguard-ml

Pipeguard is a zero-runtime-dependency AST linter for preprocessing data leakage in scikit-learn and pandas workflows. It scans Python scripts and Jupyter notebooks without importing their dependencies or executing their code.

## Install and run

Requires Python 3.10 or later. Install from this checkout:

```sh
python -m pip install .
pipeguard train.py notebooks/
```

From the checkout you can also run `python -m pipeguard train.py` without installing. Directory inputs are scanned recursively. The CLI exits with 0 for a clean scan, 1 for findings, and 2 for input, configuration or parse errors. Findings include the file, line, column, and rule code. Notebook findings also include the one-based cell number, counting Markdown cells.

The distribution name is `pipeguard-ml`. The installed command is `pipeguard`.

## Rules

| Code | Reports |
| --- | --- |
| PG001 | A supported scikit-learn preprocessor learns from data that flows into a later recognized split, or learned full-data state is reused on a split descendant. This covers `fit`, `fit_transform`, `partial_fit`, and helpers such as `scale`. |
| PG002 | A supported scikit-learn preprocessor learns from data derived from the test output of a recognized split. |
| PG003 | A statistic such as `mean`, `median`, or `std` flows into the input of a recognized split, as in pandas imputation or standardization. |
| PG004 | Features learned by a supported scikit-learn preprocessor, or transformed using recognized same-data statistics, reach a cross-validation, parameter-search or cross-validated calibration call. |

For example, both preprocessing calls below use rows that can end up in the test set:

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = df.fillna(df.median())                  # PG003 at median()
X = StandardScaler().fit_transform(X)      # PG001
X_train, X_test = train_test_split(X, random_state=42)
```

Split first, then fit the imputer and scaler on the training partition:

```python
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X_train, X_test = train_test_split(df, random_state=42)
preprocess = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
X_train = preprocess.fit_transform(X_train)
X_test = preprocess.transform(X_test)
```

## Cross-validation

Fitting a scaler on the training partition before cross-validation still exposes each validation fold to statistics from its own rows. Pipeguard reports PG004 at the preprocessing line when the transformed features reach a supported evaluation call.

```python
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

scaled = StandardScaler().fit_transform(X_train)  # PG004
scores = cross_val_score(model, scaled, y_train)

pipeline = make_pipeline(StandardScaler(), model)
scores = cross_val_score(pipeline, X_train, y_train)  # scaler fitted inside each fold
```

The rule recognizes `cross_val_score`, `cross_validate`, `cross_val_predict`, and
`.fit()` on `GridSearchCV`, `RandomizedSearchCV` and `CalibratedClassifierCV`.
Explicit historical `cv="prefit"` and recognized `FrozenEstimator` calibration
are not treated as ordinary cross-validation. That does not guarantee calibration
is free of other leakage risks.

PG004 also recognizes learned statistics applied to related features through
common pandas operations (such as `fillna`, `replace`, and arithmetic):

```python
X = df.fillna(df.median())  # PG004 at median() if X reaches CV
scores = cross_val_score(model, X, y)
```

Statistics computed independently on reference data, unused statistics, and
recognized row-wise reductions do not trigger this specific check. Matching uses
explicit local lineage, not actual dataset contents. Hand-written fold loops,
dynamic calibration modes and arbitrary dataframe transformations are not resolved.

### Reused vs. discarded fitted state

PG001 no longer taints raw features solely because a separate scaler was fitted on
them. If the scaler is unused, or its fit is replaced before use by an ordinary
training-only `fit`, that discarded state is not reported. If full-data state is
reused by `transform` on a descendant of a recognized split, PG001 is reported at
the fit. `partial_fit` retains earlier learned state. This is a conservative
preprocessing-use check, not proof that transformed data reach a model; custom
estimator reset semantics, `warm_start`, and arbitrary estimator uses are outside
its analysis.

## Grouped holdout example

The Kepler Exoplanet Transit Classifier holds out entire stars using a project helper. Run this from its checkout:

```sh
pipeguard --index-split src.splitting.group_split src/train.py
```

Use `--index-split` for an imported helper that takes features as its first positional argument or as `X=` and returns `(train_indices, test_indices)`. The original Kepler training script scanned clean. Adding a full-data scaler fit immediately before `group_split` in a temporary copy produced PG001. Fitting the scaler on `X_train_raw` after the split cleared the finding. [Kepler training script](https://github.com/Shadowsama20/Exoplanet-Transit-Classifier/blob/main/src/train.py)

To avoid repeating a project's splitter declarations, create `.pipeguard.json`
in the directory where the CLI is invoked (normally the repository root):

```json
{
  "index_splits": ["src.splitting.group_split"]
}
```

Then run `pipeguard src/train.py`. The CLI loads this file only from the working
directory; it does not search parent directories or import project modules. Use
`--config path/to/project.json` to select a different file, or `--no-config` to
ignore the default file. Additional `--index-split` flags are combined with the
selected configuration. Invalid or explicitly missing configuration exits with
status 2. Review declarations before using them: the analyzer trusts the stated
index-split contract. The library-level `scan(path, index_splits=...)` still takes
explicit options and does not read the working-directory configuration.

An opaque imported function is not assumed to be a splitter merely because its
name sounds like one. Without source evidence or a declaration this remains a
known false-negative risk.

## Simple preprocessing helpers

Pipeguard can follow direct calls to simple same-module helpers, including aliases
and explicit positional or keyword arguments. For example:

```python
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def prepare(data):
    scaler = StandardScaler()
    scaler.fit(data)
    return scaler.transform(data)

X_train, X_test = train_test_split(prepare(X))  # PG001 at scaler.fit()
```

The same helper used only on the training partition is allowed. Findings point
at the operation in the helper definition, including its original notebook cell.
Expansion is limited to directly declared, undecorated synchronous functions with
required parameters, supported expression forms, an optional docstring, up to eight
straight-line local assignments or standalone `fit`/`partial_fit` calls on local
call results, and a final return expression. Recursive calls, chains beyond eight
active helper calls, and scans beyond 1,024 helper expansions fall back to local
analysis. General side effects, branches, loops, attribute/subscript assignments,
dynamic dispatch, defaults, unpacked arguments, forward definitions and imports
across files are not resolved.

## Reproducible benchmark

The [benchmark](benchmarks/README.md) records the frozen 49-case development
corpus and [Phase 2](benchmarks/PHASE2.md) adds 30 supplemental development cases.
With Pipeguard installed:

```sh
python benchmarks/run.py --check --output benchmark-results.json
python benchmarks/run.py --corpus benchmarks/phase2_cases.json --strict
```

The original corpus and labels remain unchanged. The first CI gate permits only
the documented opaque-import miss in the original corpus; all four resolved
challenge cases and the original core/helper cases must now match exactly.
`--strict` requires every case to match (including the known gap when used on the
original corpus). The supplemental corpus is gated strictly. These are development
regressions, not independent real-world accuracy estimates.

## Analysis scope

Pipeguard recognizes explicit scikit-learn imports, common preprocessing modules, simple aliases, `train_test_split`, and configured index-split helpers. It analyzes notebooks in saved cell order and skips common IPython line magics and non-Python cell magics. Its checks use local data flow, bounded simple-helper expansion and source order. Dynamic calls, unconfigured custom splitters, general interprocedural and cross-file analysis, and notebook execution history are outside its model. The pandas rule matches method names and can also report statistics from pandas-like objects. Review findings in context.
