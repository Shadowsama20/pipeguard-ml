# Phase 2: targeted challenge remediation

## Research protocol

Baseline: `38182ed68f7e2eb2721534586b5bebf4eda91ed5` (PR #3, with seven successful
remote Python compatibility jobs). The candidate is an incremental local patch
against this revision. No package version bump, publication, or merge.

The 49-case `cases.json` and all labels are frozen at SHA-256
`ef57ee9be35b0107037344aeed14bc154a656c01618551e994d10805c0093657`.
The 30-case `phase2_cases.json` (SHA-256
`e48a39e8f70f4922d134b60d4837e1a24f4b4cb77067568261e5f4eca4ca2c40`)
was labelled and run on the PR #3 analyzer before implementing changes, using
related but distinct examples. It contains leaky and safe patterns, including
refitting, independent reference data, prefit calibration, pandas arithmetic,
notebook source locations and explicitly configured custom splitters. Scope-only
controls are in unit tests, not counted as clean scientific examples. The corpus
is deliberately targeted at identified gaps, not an independent holdout.

Use the same location-level scoring described in [the original protocol](README.md).
All fixtures are AST-scanned, not executed. Run the same runner, corpus and repetition
count on each checkout. Example with both versions installed in separate virtual
environments (from outside either source tree):

```sh
/path/to/pr3/bin/python -I /path/to/phase2/benchmarks/run.py --repeat 7 --output pr3-frozen.json
/path/to/pr3/bin/python -I /path/to/phase2/benchmarks/run.py --corpus /path/to/phase2/benchmarks/phase2_cases.json --repeat 7 --output pr3-phase2.json
/path/to/candidate/bin/python -I /path/to/phase2/benchmarks/run.py --repeat 7 --check --output candidate-frozen.json
/path/to/candidate/bin/python -I /path/to/phase2/benchmarks/run.py --corpus /path/to/phase2/benchmarks/phase2_cases.json --repeat 7 --strict --output candidate-phase2.json
```

The exact originally unconfigured splitter gap remains included in metrics and
stderr. `--check` permits only that exact missing finding for the original corpus
hash. `--strict` reports failure for any mismatch, including that gap. CI checks
both corpora against the installed wheel, and all original unit tests remain.

## Measured development results

CPython 3.13.5, Linux; seven repeated scans per corpus. Scores below are measured
on the frozen and supplemental development corpora. Exact-case scoring uses sets
of (cell, line, rule); F1 is micro-averaged over findings.

| Frozen 49 cases | PR #3 baseline | Phase 2 candidate |
| --- | ---: | ---: |
| TP | 29 | 32 |
| FP | 1 | 0 |
| FN | 4 | 1 |
| Precision | 96.67% | 100% |
| Recall | 87.88% | 96.97% |
| F1 | 92.06% | 98.46% |
| Exact cases | 44/49 | 48/49 |

| Supplemental 30 cases | PR #3 baseline | Phase 2 candidate |
| --- | ---: | ---: |
| TP | 4 | 17 |
| FP | 3 | 0 |
| FN | 13 | 0 |
| Precision | 57.14% | 100% |
| Recall | 23.53% | 100% |
| F1 | 33.33% | 100% |
| Exact cases | 15/30 | 30/30 |

The absolute microbenchmark time is small, but results depend on hardware,
interpreter and fixture complexity. This does not establish runtime bounds on
arbitrary programs or comparative interpreter performance.

## Fixed patterns and remaining scope

- Bounded straight-line helpers: local assignments, recognized standalone fit
  calls on local call results, and final return. No control-flow execution, general
  side effects or cross-file resolution. Depth, statement and scan expansion
  limits bound the added helper expansion, not the entire analyzer's complexity.
- `CalibratedClassifierCV.fit` is an evaluation sink for PG004, except literal
  `cv="prefit"` and explicitly recognized `FrozenEstimator` use. Dynamic modes
  and non-CV calibration leakage are not established by this check.
- PG004 tracks related statistics applied through common pandas mutators and
  arithmetic before supported evaluation. It does not resolve arbitrary
  dataframe operations, general row identity, or independent reference datasets
  by inspecting their contents.
- Discarded sklearn fit state no longer taints raw inputs. A subsequent transform
  of related split descendants retains evidence of pre-split fitted state.
  Ordinary fit replaces state; partial_fit accumulates it. Estimator internals,
  warm-start semantics and arbitrary uses of learned parameters are not tracked.
- The fifth challenge cannot be resolved from its opaque import alone. The new
  declarative `.pipeguard.json` lets a project identify its splitter without
  repeated command flags. This solves the practical configuration problem, not
  automatic recognition of arbitrary unconfigured imported functions. Keep the
  original missed case in the denominator; do not substitute a configured result.

## Scientific interpretation

The 98.46% F1 on 49 cases and perfect supplemental scores are development results.
They are not independent validation, evidence of novelty, or proof that all real
leakage is detected. Next evaluate a separately collected, license-checked corpus
with independently reviewed labels and compare the same eligible examples with
published detectors. Preserve repository grouping when sampling or splitting
near-duplicate notebooks. Report false positives, false negatives, coverage, and
uncertainty explicitly.
