# pipeguard-ml

Pipeguard is a zero-runtime-dependency AST linter for data leakage in scikit-learn and pandas workflows. It covers the three leakage types described by Yang et al. (ASE 2022): preprocessing leakage, overlap leakage and multi-test leakage. It scans Python scripts and Jupyter notebooks without importing their dependencies or executing their code.

## Install and run

Requires Python 3.10 or later. Install from this checkout:

```sh
python -m pip install .
pipeguard train.py notebooks/
```

From the checkout you can also run `python -m pipeguard train.py` without installing. Directory inputs are scanned recursively. The CLI exits with 0 for a clean scan, 1 for findings, and 2 for input or parse errors, including files nested too deeply to analyze; other files are still scanned. Findings include the file, line, column, and rule code. Notebook findings also include the one-based cell number, counting Markdown cells.

The distribution name is `pipeguard-ml`. The installed command is `pipeguard`.

## Rules

| Code | Reports |
| --- | --- |
| PG001 | A supported scikit-learn preprocessor learns from data that flows into a later recognized split. This covers `fit`, `fit_transform`, `partial_fit`, and helpers such as `scale`. |
| PG002 | A supported scikit-learn preprocessor learns from data derived from the test output of a recognized split. |
| PG003 | A statistic such as `mean`, `median`, or `std` flows into the input of a recognized split, as in pandas imputation or standardization. |
| PG004 | Features learned by a supported scikit-learn preprocessor reach a cross-validation or parameter-search call. |
| PG005 | Overlap: training and evaluation rows can coincide. Oversampling or sampling with replacement before a split or cross-validation, a model fitted on the test partition or monitored with it (`eval_set`, `validation_data`), or a model trained before the split and then evaluated on the held-out rows. |
| PG006 | Multi-test: the same held-out rows evaluate several models, or one model repeatedly in a loop, so the test score is used for selection. Reported only when no held-out set in the file is used once for a single model, following Yang et al. |

PG001 to PG003 also cover text vectorizers (`TfidfVectorizer`, `CountVectorizer`, `DictVectorizer`), named pandas aggregations such as `groupby(...).transform("mean")`, and the Kaggle pattern of reading `train.csv` and `test.csv` and concatenating them: a preprocessor fitted on the combined frame is PG002, and a statistic computed on it is PG003 once the training rows are sliced back out and reach a model. Stateless encoding of the combined frame, such as `pd.get_dummies`, is not reported.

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

The rule recognizes `cross_val_score`, `cross_validate`, `cross_val_predict`, and calls to `.fit()` on `GridSearchCV` and `RandomizedSearchCV`. It tracks scikit-learn preprocessing outputs passed as features. Hand-written fold loops and pandas statistics before cross-validation are outside this rule's scope.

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

## Suppressing findings

Add a comment to the reported line to accept a finding after review:

```python
print(rf.score(X_test, y_test))  # pipeguard: ignore[PG006]
print(lr.score(X_test, y_test))  # pipeguard: ignore
```

The bracketed form suppresses only the listed codes; the bare form suppresses every rule on that line. Only real comments count; the same text inside a string does not. To turn a rule off everywhere, pass `--ignore PG006` (repeatable).

## Grouped holdout example

The Kepler Exoplanet Transit Classifier holds out entire stars using a project helper. Run this from its checkout:

```sh
pipeguard --index-split src.splitting.group_split src/train.py
```

Use `--index-split` for an imported helper that takes features as its first positional argument or as `X=` and returns `(train_indices, test_indices)`. The original Kepler training script scanned clean. Adding a full-data scaler fit immediately before `group_split` in a temporary copy produced PG001. Fitting the scaler on `X_train_raw` after the split cleared the finding. [Kepler training script](https://github.com/Shadowsama20/Exoplanet-Transit-Classifier/blob/main/src/train.py)

## Simple preprocessing helpers

Pipeguard can follow direct calls to simple same-module helpers, including aliases
and explicit positional or keyword arguments. For example:

```python
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def prepare(data):
    return StandardScaler().fit_transform(data)

X_train, X_test = train_test_split(prepare(X))  # PG001 in prepare()
```

The same helper used only on the training partition is allowed. Findings point
at the operation in the helper definition, including its original notebook cell.
Expansion is limited to directly declared, undecorated synchronous functions with
one return expression (an optional docstring is allowed), required parameters,
and supported expression forms. Recursive calls and chains beyond eight active
helper calls fall back to local analysis. General helper side effects, multi-statement
bodies, dynamic dispatch, defaults, unpacked arguments, forward definitions and
imports across files are not resolved.

## Reproducible benchmark

The [benchmark](benchmarks/README.md) contains two frozen corpora of labelled positive
and negative cases, plus unsupported challenge cases: v1 for PG001 to PG004 and v2 for
PG005, PG006 and the preprocessing gaps. With Pipeguard installed:

```sh
python benchmarks/run.py --check --output benchmark-results.json
python benchmarks/run.py --corpus benchmarks/cases_v2.json --check
```

The CI gate requires exact results for the supported core and helper cases; known
challenge failures are reported separately, not suppressed from the overall metrics.

## Analysis scope

Pipeguard recognizes explicit scikit-learn imports, common preprocessing modules, simple aliases, `train_test_split`, and configured index-split helpers. It analyzes notebooks in saved cell order, skips notebooks whose metadata names another kernel language such as R, and skips common IPython line magics and non-Python cell magics. Its checks use local data flow, bounded simple-helper expansion and source order. Dynamic calls, unconfigured custom splitters, general interprocedural and cross-file analysis, and notebook execution history are outside its model. Transformers whose fit learns only the input shape or random weights (`Binarizer`, `FunctionTransformer`, `Normalizer`, `PolynomialFeatures`, `AdditiveChi2Sampler`, `PolynomialCountSketch`, `SkewedChi2Sampler` and the random projections) are not treated as learning from rows. `Nystroem` keeps sampled rows and `RBFSampler(gamma="scale")` uses the data's variance, so both are still checked. The pandas rule matches method names and can also report statistics from pandas-like objects.

PG005 and PG006 have further limits. A file is treated as test data when its name contains `test` as a separate word (`test.csv`, `X_test.parquet`), so other naming schemes are missed. Rows are recovered from a concatenated frame only through `frame[:n]`, `frame[n:]` and the same `.iloc` slices; boolean masks are not followed. Models are identified by the variable they are reached through. Metrics are recognized from `sklearn.metrics` and `.score()`; Keras `evaluate()`, hand-written metrics and thresholds chosen inside a `lambda` are missed. Splits of a function's own parameters are assumed to be validation splits and do not count toward PG006. PG006 follows Yang et al.'s definition and does not know whether the scores were used to choose anything, so a tutorial that compares models on the test set only to illustrate them is still reported. Review findings in context.
