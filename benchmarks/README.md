# Pipeguard controlled leakage benchmark (v1)

This document records the original Phase 1 experiment. The frozen corpus remains
unchanged. See [Phase 2](PHASE2.md) for subsequent measured results and the current
stricter CI gate.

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
- At the Phase 1 revision, `--check` required exact matches for all 44 core/helper cases. Five challenge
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

## Remaining failures at the Phase 1 revision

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
