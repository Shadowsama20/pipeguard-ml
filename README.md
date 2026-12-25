# pipeguard-ml

Pipeguard is a zero-runtime-dependency AST linter for data leakage in machine learning code. It covers the three leakage types described by Yang et al. (ASE 2022), preprocessing, overlap and multi-test leakage, and also models scored on their own training rows, time-series leakage and group leakage. It knows scikit-learn and pandas best, and follows parts of XGBoost, LightGBM, Keras, PyTorch and Polars. It scans Python scripts and Jupyter notebooks without importing their dependencies or executing their code. On held-out notebooks labelled by other researchers it found 84% of preprocessing leaks, and 20% of its reports were false alarms; see [Accuracy on labelled notebooks](#accuracy-on-labelled-notebooks).

## Install and run

Requires Python 3.10 or later. Install from this checkout:

```sh
python -m pip install .
pipeguard train.py notebooks/
```

From the checkout you can also run `python -m pipeguard train.py` without installing. Directory inputs are scanned recursively. The CLI exits with 0 for a clean scan, 1 for findings, and 2 for input or parse errors, including files too large or nested too deeply to analyze and folders it cannot read; everything else is still scanned. Findings include the file, line, column, and rule code. Notebook findings also include the one-based cell number, counting Markdown cells. A finding inside another project file names the file and line where the scan entered it; see [Functions and imports](#functions-and-imports).

The distribution name is `pipeguard-ml`. The installed command is `pipeguard`. PyPI also has an unrelated package named `pipeguard`, which uses the same command and import name, so do not install both in one environment.

## Rules

| Code | Reports |
| --- | --- |
| PG001 | A supported scikit-learn or `category_encoders` preprocessor, or `pd.get_dummies`, learns from data that flows into a later recognized split. This covers `fit`, `fit_transform`, `partial_fit`, and helpers such as `scale`. |
| PG002 | A supported scikit-learn preprocessor learns from data derived from the test output of a recognized split. |
| PG003 | A statistic such as `mean`, `median`, or `std` flows into the input of a recognized split, as in pandas imputation or standardization. Binning by quantiles (`pd.qcut`) or by a bin count (`pd.cut(x, 5)`) counts as a statistic. |
| PG004 | Features learned by a preprocessor, or changed with a statistic, before cross-validation or a parameter search. |
| PG005 | Overlap: training and evaluation rows can coincide. Oversampling or sampling with replacement before a split or cross-validation, a model fitted on the test partition or monitored with it (`eval_set`, `validation_data`), or a model trained before the split and then evaluated on the held-out rows. |
| PG006 | Multi-test: the same held-out rows evaluate several models, or one model repeatedly in a loop, so the test score can steer selection. Reported only when no held-out set in the file is used once for a single model, following Yang et al. |
| PG007 | A model is scored only on the rows it was trained on. |
| PG008 | Time series: features built from earlier rows reach a shuffled split, or a feature looks into the future. |
| PG009 | Groups: rows of one patient, user or star can be on both sides of a split. |

PG001 to PG003 also cover text vectorizers (`TfidfVectorizer`, `CountVectorizer`, `DictVectorizer`), named pandas aggregations such as `groupby(...).transform("mean")`, and the Kaggle pattern of reading `train.csv` and `test.csv` and concatenating them: a preprocessor fitted on the combined frame is PG002, and a statistic computed on it is PG003 once the training rows are sliced back out and reach a model. `train.append(test)` (pandas before 2.0) counts like `pd.concat`.

Categorical encoding follows the same rule as other preprocessing. `pd.get_dummies` is treated like a `OneHotEncoder` fitted on its rows, because the columns it creates depend on the categories those rows contain. Encoding a held-out part on its own is not reported, since no fitted object survives to touch the training rows. Literal mappings such as `.map({"male": 0, "female": 1})` learn nothing and are not reported. `LabelEncoder`, `LabelBinarizer`, `MultiLabelBinarizer` and `get_dummies` are not reported when their output reaches only the target: the last array passed to the split, or a column that is dropped from the features with `drop(columns=...)`, `drop(..., axis=1)` or a column list. Fitted on feature columns, they are reported.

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

The rule recognizes `cross_val_score`, `cross_validate`, `cross_val_predict`, calls to `.fit()` on `GridSearchCV`, `RandomizedSearchCV` and `CalibratedClassifierCV` (unless it wraps an already fitted model), and loops such as `for train, test in KFold(5).split(X)`.

Statistics count too: `X = df.fillna(df.median())` followed by `cross_val_score(model, X, y)` is reported at `median()`, because every fold's validation rows contributed to it. Row-wise statistics (`axis=1`), statistics that are only printed or that reach only the target, and trailing windows such as `rolling(7).mean()` are not reported.

## Overlap and multi-test leakage

```python
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

X, y = SMOTE().fit_resample(X, y)            # PG005: synthetic rows land in both parts
X_train, X_test, y_train, y_test = train_test_split(X, y)

for depth in [2, 4, 8, 16]:
    model = DecisionTreeClassifier(max_depth=depth).fit(X_train, y_train)
    print(depth, model.score(X_test, y_test))  # PG006: the test set picks the depth
```

Split first and resample only the training part. Choose settings with a validation split or cross-validation, then score the chosen model on the test set once. Under-sampling (`imblearn.under_sampling`) and `resample(..., replace=False)` do not duplicate rows and are not reported. Several metrics for one model are one evaluation. Calling `predict` without passing the result to a metric is not an evaluation. A hand-written two-fold loop that trains and evaluates on both parts in turn is treated as cross-validation.

## Scores on training rows

```python
model.fit(X, y)
print(model.score(X, y))   # PG007: this measures memory, not generalization
```

PG007 is reported once per model, at the first such score, when nothing in the file evaluates that model on held-out rows or with cross-validation. A training score shown beside a test score is fine, and so are clusterers, autoencoders and a refit on all rows after a held-out score. When Pipeguard cannot tell which rows are used, it stays silent.

## Time series and groups

```python
df["last_week"] = df["sales"].shift(7)
X_train, X_test = train_test_split(df)                  # PG008: neighbouring days land in both parts
X_train, X_test = train_test_split(df, shuffle=False)   # fine; TimeSeriesSplit is too

df["average"] = df["sales"].rolling(7, center=True).mean()   # PG008 if it is a feature: it sees the future
cross_val_score(model, X, y, groups=patient, cv=5)           # PG009: this cv ignores groups; use GroupKFold
```

PG008 needs features built with `shift`, `rolling`, `ewm`, `expanding`, `diff` or `pct_change`; a date column alone is not reported. `df["target"] = df["price"].shift(-1)` is normal and is not reported when that column is the target.

An id column alone is not PG009 either. Pipeguard needs one of three signs: `groups=` passed to a splitter that ignores it, a per-row feature computed per entity (`df.groupby("patient_id")["bp"].shift()`) before a random split, or a random split of data that the same file also splits by group. If you compare both kinds of split on purpose, suppress the finding.

## Splits written by hand

`X[:n]` with `X[n:]` (also `.iloc`, negative bounds and a middle validation slice) and `df[mask]` with `df[~mask]` are recognized as a split when one part trains a model and the other evaluates it. A slice made for display is not a split. `train = df.sample(frac=0.8)` with `df.drop(train.index)`, and index arrays from `train_test_split(range(n))`, are recognized directly. In a `KFold` loop, learning from `X` before the loop is PG004, fitting a preprocessor on the held-out fold is PG002, and scoring each fold is not PG006.

## Other frameworks

- **XGBoost and LightGBM**: early stopping in `xgb.train` or `lgb.train` on the test partition is PG005. Monitoring without early stopping is not reported there.
- **Keras**: `adapt()` and `Tokenizer.fit_on_texts()` count as preprocessor fits, `evaluate()` as an evaluation.
- **PyTorch**: `random_split` is a split. Training loops are not followed.
- **Polars**: expressions such as `pl.col("a").mean()` are statistics of the frame they are applied to; `to_dummies()` is treated like `get_dummies`.

Support outside scikit-learn and pandas was written from documentation and small examples. In the 450 development notebooks described [below](#accuracy-on-labelled-notebooks), the Polars, PyTorch and native XGBoost parts never fired, so they are not proven on real code.

## Hints and fixes

```sh
pipeguard --hints train.py   # a suggestion under each finding
pipeguard --diff train.py    # show the automatic fixes
pipeguard --fix train.py     # write them
```

`--fix` is experimental and deliberately does little. It covers three cases: moving a scaler after `train_test_split`, reusing the training scaler on the test part, and moving a scaler into a pipeline for cross-validation. When other code could be affected, it leaves the finding alone. On the 450 development notebooks converted to scripts it fixed 12 of 1,037 findings, in 6 files.

Read the `--diff` output before using `--fix`, and run your script afterwards. Scores can change, because the leak is gone. A review that ran 192 test scripts before and after fixing found none broken, but some risks remain: a helper in an installed package that needs `MinMaxScaler` output to stay between 0 and 1 can fail, because test rows may now fall outside that range. Notebooks are never rewritten; they only get hints.

## CI and editors

`pipeguard --format sarif --output pipeguard.sarif .` writes a report that GitHub code scanning can show in pull requests. `--format json` is for other tools. Exit codes are the same in every format.

A [pre-commit](https://pre-commit.com) hook:

```yaml
- repo: https://github.com/Shadowsama20/pipeguard-ml
  rev: v0.2.0
  hooks:
    - id: pipeguard
```

A GitHub Actions step, after checkout, in a job with `contents: read` and `security-events: write`:

```yaml
- uses: Shadowsama20/pipeguard-ml@v0.2.0
  with:
    paths: src
    upload-sarif: "true"
```

Both examples need the `v0.2.0` tag, which exists once that version is released. The hook sees only changed files, so scan the whole project in CI as well.

## Suppressing findings

Add a comment to the reported line to accept a finding after review:

```python
print(rf.score(X_test, y_test))  # pipeguard: ignore[PG006]
print(lr.score(X_test, y_test))  # pipeguard: ignore
```

The bracketed form suppresses only the listed codes; the bare form suppresses every rule on that line. Only real comments count; the same text inside a string does not. To turn a rule off everywhere, pass `--ignore PG006` (repeatable).

## Grouped holdout example

The Kepler Exoplanet Transit Classifier holds out entire stars with a project helper, `src.splitting.group_split`, which wraps `GroupShuffleSplit`. Pipeguard follows the import into that helper and recognizes `next(GroupShuffleSplit(...).split(X, y, groups))` as the split, so no configuration is needed:

```sh
pipeguard src/train.py
```

Adding a full-data scaler fit before `group_split` in a temporary copy produces PG001. Fitting the scaler on `X_train_raw` after the split clears it. The unmodified script reports one PG006 at `src/train.py:49`: every calibration variant is scored on the outer test set for a comparison table. Model selection there uses training-only stars, so this is a report rather than a selection, which PG006 cannot tell apart (see [Analysis scope](#analysis-scope)). [Kepler training script](https://github.com/Shadowsama20/Exoplanet-Transit-Classifier/blob/main/src/train.py)

For a splitter Pipeguard cannot see into, such as one from an installed package, name it with `--index-split`. The helper must take features as its first positional argument or as `X=` and return `(train_indices, test_indices)`. A configured name is matched before Pipeguard tries to follow the call:

```sh
pipeguard --index-split mypackage.split.holdout train.py
```

## Functions and imports

Pipeguard follows calls into functions defined in the scanned file and in other files of the same project. A typical layout:

```python
# src/features.py
from sklearn.preprocessing import StandardScaler

def build_features(frame, scale=True):
    features = frame.drop(columns=["label"])
    if scale:
        features = StandardScaler().fit_transform(features)
    return features
```

```python
# src/train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from src.features import build_features

frame = pd.read_csv("data.csv")
X = build_features(frame)
X_train, X_test, y_train, y_test = train_test_split(X, frame["label"])
```

```text
$ pipeguard src/train.py
src/features.py:7:20: PG001 fit_transform learns from data before it is split (reached from src/train.py, line 7)
```

The finding points at the line that learns from the data and names the call that led there. Calling `build_features(frame, scale=False)` scans clean, and so does calling it only on the training partition. Scanning both files, or the whole directory, reports the finding once. A `# pipeguard: ignore[PG001]` comment on the reported line in `features.py` suppresses it.

Each call is analyzed with the caller's own arguments, so one helper can be clean at one call site and leaky at another. What is followed:

- Module-level `def` functions, called directly or through an alias, with positional, keyword and default arguments. Bodies can have several statements, branches, loops, `with`, `try`, early `return` and `raise`.
- `if` branches on a literal, or on a parameter whose argument is a literal (`scale=False`). Any other condition keeps both branches.
- Changes a helper makes to its arguments in place: item and attribute assignment, and pandas `inplace=True`.
- Imports of project modules: `import src.features`, `from src.features import build_features`, `from . import features` and `from .features import build_features`. A dotted name is looked up from the importing file's folder and up to five parent folders, stopping at a folder that holds `pyproject.toml`, `setup.py`, `setup.cfg` or `.git`. Common third-party packages (`sklearn`, `pandas`, `numpy`, `torch` and others) are never looked up, so a local folder with one of those names is ignored.
- `next(ShuffleSplit(...).split(X))`, and the same with `StratifiedShuffleSplit` and `GroupShuffleSplit`, as a train and test split.

A function that is never called is still checked once on its own, with unknown parameters. In that case a split of its parameters is treated as a validation split.

What is not followed: names from a library's `import *` (a script that starts with `from sklearn.model_selection import *` can scan clean although it leaks), functions stored in dicts or lists, `functools.partial`, decorated functions, nested functions, `*args` and `**kwargs` at the call site, and modules outside the project. A call back into a function that is already being analyzed is treated as an unknown call. Expansion stops after eight nested calls, after 5,000 analyzed statements for one top-level statement and after 40,000 for the whole scan; the top-level code of each imported module has a separate limit of 1,000. Past those limits, analysis continues with what has been learned so far, so some leaks in very large call graphs are missed. Variables bound by a `for` loop are not tied to the iterated data, except in cross-validation loops.

Methods of classes in the file or project are followed too. In `t = Trainer(df); t.prepare(); t.split()`, what `prepare` stores on `self` is still known in `split`, and the finding points at the line inside the class. Inheritance, `super()`, properties, static and class methods, and dataclass fields are supported. A literal flag such as `Trainer(df, scale=False)` selects the branch when the attribute is assigned only once. Your own `fit`/`transform` classes are checked like scikit-learn preprocessors when they compute a statistic or wrap a preprocessor.

## Accuracy on labelled notebooks

Pipeguard was evaluated on 614 public notebooks that Draoui et al. (Information and Software Technology, 2026) labelled for their own detector, LeakCheck. Each notebook has one hand-labelled train and test model pair. The protocols for [0.1](https://github.com/Shadowsama20/pipeguard-ml/blob/main/benchmarks/external/PROTOCOL.md) and [0.2](https://github.com/Shadowsama20/pipeguard-ml/blob/main/benchmarks/external/PROTOCOL_0.2.md) were committed before the work they measure. These are the 158 scored pairs of the authors' held-out test split; each finished version was scored on them once:

| Leakage | Version | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| Preprocessing (PG001 to PG004) | 0.1 (`d440bb3`) | 0.85 | 0.79 | 0.81 |
| | 0.2 (`fdc47ac`) | 0.80 | 0.84 | 0.82 |
| | LeakCheck | 0.87 | 0.96 | 0.92 |
| Overlap (PG005, PG007) | 0.1 (`d440bb3`) | 0.60 | 0.21 | 0.32 |
| | 0.2 (`fdc47ac`) | 0.60 | 0.32 | 0.42 |
| | LeakCheck | 0.96 | 0.93 | 0.95 |

What this means:

- **0.2 is not measurably more accurate than 0.1 here.** It finds a few more leaks and gives a few more false alarms; the differences are within noise. What 0.2 adds is mostly coverage that these labels do not measure: cross-validation, time series, groups, other frameworks.
- **LeakCheck is the stronger detector on these labels**, clearly so for overlap. Its numbers are the predictions shipped in its replication package; it was not rerun here. Pipeguard needs no dependencies and scans a notebook in about 13 ms.
- **New findings are usually true, but not always important.** Two independent raters read 66 of the findings that 0.2 adds on the development notebooks. They called 70% correct, 28% debatable (true but harmless or deliberate, such as one-hot encoding a fixed set of categories before the split) and 1 of the 66 wrong.
- **PG006 is right about reuse, less often about harm.** Where it fired, the test set was scored several times in 39 of 40 sampled notebooks, but the scores visibly informed a choice in only 21 of 40.

The raters in the last two points are language models, not people. The [full results](https://github.com/Shadowsama20/pipeguard-ml/blob/main/benchmarks/external/README.md) have confidence intervals, the published labels, the errors that remain, and how to reproduce everything.

## Reproducible benchmark

The [benchmark](https://github.com/Shadowsama20/pipeguard-ml/blob/main/benchmarks/README.md) contains four frozen corpora of labelled positive
and negative cases, plus unsupported challenge cases: v1 for PG001 to PG004, v2 for
PG005, PG006 and the preprocessing gaps, v3 for leaks inside functions and other
project files, and v4 for the features added in 0.2. With Pipeguard installed:

```sh
python benchmarks/run.py --check --output benchmark-results.json
python benchmarks/run.py --corpus benchmarks/cases_v2.json --check
python benchmarks/run.py --corpus benchmarks/cases_v3.json --check
python benchmarks/run.py --corpus benchmarks/cases_v4.json --check
```

The CI gate requires exact results for the supported core and helper cases; known
challenge failures are reported separately, not suppressed from the overall metrics.

The [external evaluation](https://github.com/Shadowsama20/pipeguard-ml/blob/main/benchmarks/external/README.md) on the Draoui et al. notebooks
is not part of CI: that dataset has no license, so it is not copied into this
repository, and the scorer reads a local clone.

## Analysis scope

Pipeguard recognizes explicit scikit-learn imports (including the pre-0.20 `sklearn.cross_validation` and `sklearn.grid_search` modules), common preprocessing modules, `category_encoders`, simple aliases, `train_test_split`, the shuffle splitters used through `next(...split(X))`, and configured index-split helpers. A `lambda` passed to `apply`, `transform` or `agg` is analyzed with its argument standing for the frame, except row-wise (`axis=1`). It analyzes notebooks in saved cell order, skips notebooks whose metadata names another kernel language such as R, and skips common IPython line magics and non-Python cell magics. Its checks use data flow through the scanned file and the project functions it calls, within the bounds listed under [Functions and imports](#functions-and-imports), in source order. Dynamic calls, custom splitters it cannot see into, and notebook execution history are outside its model. Transformers whose fit learns only the input shape or random weights (`Binarizer`, `FunctionTransformer`, `Normalizer`, `PolynomialFeatures`, `AdditiveChi2Sampler`, `PolynomialCountSketch`, `SkewedChi2Sampler` and the random projections) are not treated as learning from rows. `Nystroem` keeps sampled rows and `RBFSampler(gamma="scale")` uses the data's variance, so both are still checked. The pandas rule matches method names and can also report statistics from pandas-like objects.

PG005 and PG006 have further limits. A file is treated as test data when its name contains `test` as a separate word (`test.csv`, `X_test.parquet`), so other naming schemes are missed. Rows are recovered from a concatenated frame only through `frame[:n]`, `frame[n:]` and the same `.iloc` slices or by position in a list of parts. Models are identified by the variable they are reached through. Metrics are recognized from `sklearn.metrics` and `.score()`; hand-written metrics and thresholds chosen inside a `lambda` are missed. A split of training data (for example, an inner fit and assessment split) produces validation data: scoring several models on it is model selection done correctly and is not PG006, while fitting a preprocessor on it is still PG002 and a statistic taken before it is still PG003. In a function that is never called, splits of its own parameters are also treated as validation splits. PG006 follows Yang et al.'s definition and does not know whether the scores were used to choose anything, so a tutorial that compares models on the test set only to illustrate them is still reported. Review findings in context.
