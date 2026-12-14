# Pipeguard controlled leakage benchmark (v1)

## Research question

Does bounded, same-module helper expansion recover leakage that local analysis
misses, without introducing regressions on existing supported patterns?

## Protocol

- Baseline: upstream `704c71108f70dd09a71789d35f2b11df1ba3c125` (Pipeguard 0.1.0).
- Candidate: the analyzer change in this patch; no version bump or release yet.
- Corpus: `cases.json`, SHA-256 `ef57ee9be35b0107037344aeed14bc154a656c01618551e994d10805c0093657`.
  Its expected findings were written before the baseline was run and held fixed
  while implementing the candidate. The suite was designed to exercise known
  rule semantics and suspected weaknesses; it is not an independent test set.
- 49 cases (32 positive, 17 clean): 26 core, 18 helper, 5 challenges.
  Examples use hypothetical input datasets and estimators; snippets are scanned,
  never executed. The rationale records the intended semantics of each example.
  Unconfigured splitters and pandas-before-CV are intentionally outside the current
  supported scope, but included in the broader challenge scores.
- A finding is a unique `(case ID, notebook cell, line, rule)` tuple. Same-rule
  findings on the same line collapse; column accuracy and diagnostic message text
  are not scored. Python source uses cell 0. Multiple rule types can occur in a case.
- TP = expected findings reported; FP = unexpected findings; FN = missed expected
  findings. Micro precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN).
  Undefined ratios are null. A clean case with any finding counts as a false-alarm
  case. Parse errors fail the run rather than count as clean.
- Timing: median wall-clock time across repeated in-process scans of the complete
  frozen corpus, including file reads and AST parsing, excluding fixture creation
  and Python process startup. This is a local microbenchmark, not a latency promise.
- `--check` requires exact matches for all 44 core/helper cases. Five challenge
  cases remain visible in all metrics and mismatches but are not CI-blocking.
  Expand and re-review the corpus before broadening the gate.

## Reproduce

From a checkout, install Pipeguard in a virtual environment and run:

```sh
python -m pip install --no-deps .
python benchmarks/run.py --repeat 7 --check --output candidate.json
python -m unittest discover -v -s tests
```

For a controlled comparison, keep this candidate checkout and its benchmark
runner/corpus fixed, check out the baseline SHA into a separate directory, and
run the same runner with the baseline package first on the import path (POSIX):

```sh
PYTHONPATH=/absolute/path/to/baseline python benchmarks/run.py --repeat 7 --output baseline.json
```

Do not pass `--check` to the original baseline: its helper failures are expected.
Both reports include corpus and package source hashes, environment, aggregate
and per-rule metrics, per-case labels and predictions, and median scan time.

## Observed local results

CPython 3.13.5 on Linux; same frozen corpus, seven repeated scans each.

| Measure | Baseline | Candidate |
| --- | ---: | ---: |
| Correct findings | 18 | 29 |
| Unexpected findings | 1 | 1 |
| Missed findings | 15 | 4 |
| Precision | 94.74% | 96.67% |
| Recall | 54.55% | 87.88% |
| F1 | 69.23% | 92.06% |
| Exact cases | 33/49 | 44/49 |
| Core exact cases | 26/26 | 26/26 |
| Helper exact cases | 7/18 | 18/18 |
| Clean cases flagged | 1/17 | 1/17 |

All 12 upstream unit tests and 10 new targeted helper tests passed locally.
This result is an engineering development benchmark; do not present the 92.06% F1
as independently validated real-world accuracy or compare it directly with scores
from different corpora.

## Remaining failures

- Multi-statement preprocessing helpers (PG001).
- `CalibratedClassifierCV` receiving already-fitted features (PG004).
- Pandas imputation before CV (PG004; currently out of scope).
- Unconfigured custom index splitter (PG001; add `--index-split` to cover it).
- Conservative warning for fitted preprocessing that is discarded, never reaching
  model training (PG001 false alarm).

## Real-project smoke check

The original Kepler files `src/train.py` and `src/calibration.py`, retrieved at
`57965b0ec7023454ad3b7b6fa7c85d2b8cf1510b` and verified against upstream Git blob
hashes, scanned clean under both versions with `--index-split src.splitting.group_split`.
In a temporary copy of `src/train.py`, inserting a `StandardScaler().fit_transform`
inside a single-return `unsafe_prepare(data)` helper and calling it before
`group_split` produced no finding on the baseline (exit 0); the candidate reported
PG001 at the helper definition (line 33, column 12, exit 1). This is a targeted
mutation, not an independent real-world test corpus or proof of leakage absence.
No Kepler training, dataset download, or model modification was performed.

## Next research stage

Evaluate a separately labelled and license-checked real notebook corpus, including
independent review of ground truth, grouped splits by repository/author to limit
near-duplicate contamination, comparison with published detectors on identical
eligible cases, and uncertainty estimates. Related literature:

- Yang et al. (ASE 2022), *Data Leakage in Notebooks: Static Detection and Better
  Processes*, https://doi.org/10.1145/3551349.3556918.
- *Understanding how data leakage manifests in real-world machine learning notebooks*,
  Information and Software Technology (2026), https://doi.org/10.1016/j.infsof.2026.108336.

No claim of novelty or superiority over those systems follows from this benchmark.

# Benchmark v2: overlap, multi-test and preprocessing gaps

The v1 corpus above stays frozen and its `--check` gate is unchanged. v2 is a
separate corpus for the rules added afterwards.

## Research question

Can local data flow detect the overlap (PG005) and multi-test (PG006) leakage
types from Yang et al. (ASE 2022), and close three preprocessing gaps (text
vectorizers, named pandas aggregations, concatenated Kaggle train and test
files), without regressions on v1?

## Protocol

- Baseline: `726332d` (main before this change). Candidate: this change.
- Corpus: `cases_v2.json`, SHA-256 `f285c0dd9ce0a3752b1137367812e870fda603774ca36cb0d3cfaf4e1c4e5a3b`.
  The expected findings were written and the file frozen before the candidate
  was implemented. The same author wrote the corpus and the candidate, so it
  measures whether the intended semantics were implemented, not real-world accuracy.
- 45 cases (24 positive, 21 clean): 41 core, 4 challenge. Scoring is identical
  to v1. `--check` requires exact matches for all 41 core cases.

```sh
python benchmarks/run.py --corpus benchmarks/cases_v2.json --repeat 7 --check
```

## Observed local results

CPython 3.13.18 on Linux, seven repeated scans each.

| Measure | Baseline | Candidate |
| --- | ---: | ---: |
| Correct findings | 0 | 22 |
| Unexpected findings | 1 | 2 |
| Missed findings | 24 | 2 |
| Precision | 0.00% | 91.67% |
| Recall | 0.00% | 91.67% |
| Exact cases | 20/45 | 41/45 |
| Core exact cases | 18/41 | 41/41 |
| Challenge exact cases | 2/4 | 0/4 |
| Clean cases flagged | 1/21 | 2/21 |
| Median scan of corpus | 5.8 ms | 9.7 ms |

The baseline's one unexpected finding is the suppression case, since it had no
suppression comments. On v1 the candidate gives the same results as before: all
44 core and helper cases exact and the same five challenge mismatches.

## Remaining failures (challenge cases)

- `challenge_augmented_concat`: augmented copies concatenated onto the data before
  the split are missed (PG005).
- `challenge_dummy_baseline`: a `DummyClassifier` baseline scored next to the real
  model counts as a second model (PG006 false alarm).
- `challenge_threshold_lambda`: a threshold chosen on the test set inside
  `max(..., key=lambda ...)` is missed (PG006).
- `challenge_mask_split_back`: training rows recovered from a concatenated frame
  with a boolean mask are not followed, so a train-only fit is reported (PG002
  false alarm).

## Real-notebook check

The candidate and the baseline scanned four public teaching repositories at fixed
commits: 214 Python notebooks and 63 Python files. R notebooks are skipped.

| Repository | Commit |
| --- | --- |
| ageron/handson-ml3 | `ef1c9f5ab11083584635b9b3a7846f49c58a6084` |
| amueller/introduction_to_ml_with_python | `ea60cf6cf791553b6cca7cf31802c68cb3798ebb` |
| jakevdp/PythonDataScienceHandbook | `d66231454ef753818dc9213c9b5942e067266966` |
| microsoft/ML-For-Beginners | `85988824debace5f01a9fef79f1f5cb9f862f81a` |

The baseline reported 9 findings. The candidate reports the same 9 plus 8 new
ones, each reviewed by hand:

- 5 true PG004 findings: `CountVectorizer` fitted on all training text before
  `cross_val_score` or `GridSearchCV`, so each validation fold shaped the vocabulary
  (Müller and Guido, chapter 7).
- 1 true PG006 finding: five classifiers compared on the same test set
  (ML-For-Beginners, classifiers lesson).
- 2 PG006 findings that match Yang et al.'s definition but are illustrations, not
  selections: 1,000 trees scored on the test set and averaged, and the members
  of a voting ensemble each scored on it (handson-ml3, chapters 6 and 7).

This sample was not held out. The first scan also produced three false
alarms, which were fixed before the numbers above:

- a PG005 alarm on a nested split whose CSV header came from the unsplit data;
- PG005 and PG006 alarms on a hand-written two-fold cross-validation;
- a PG006 alarm on `predict` calls that never reached a metric.

The fixes have regression tests, and the frozen corpora did not change. Treat
6 true findings out of 8 new ones as development-sample precision, not an
independent estimate. Recall on real notebooks was not measured: nobody labelled
the leakage in these repositories that Pipeguard misses.
