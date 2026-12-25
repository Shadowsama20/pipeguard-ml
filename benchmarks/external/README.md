# External evaluation: Draoui et al. labelled notebooks

Pipeguard's own corpora (v1 to v3) were written by the same author as the code.
This evaluation uses labels made by other researchers, for another detector,
before this work started. The protocol is in [PROTOCOL.md](PROTOCOL.md). It was
committed (`cf5b7c6`) before Pipeguard was run on any of the data.

The sections up to [Errors that remain](#errors-that-remain) describe version 0.1.
[Version 0.2](#version-02) has its own section, with its own protocol.

## Data

Draoui et al., *Understanding How Data Leakage Manifests in Real-World Machine
Learning Notebooks*, Information and Software Technology (2026), replication
package at commit `eb78b69` of https://github.com/smilevo/data-leakage-manifestation.

- 614 notebooks converted to Python: 450 from Kaggle and 164 from GitHub.
- Each notebook has one labelled train and test model pair, with a binary
  preprocessing-leakage label (179 positive) and a binary overlap-leakage label
  (98 positive), plus the authors' slice of the source lines behind that pair.
- 164 of the pairs carry predictions from the authors' LeakCheck detector. They
  are the test split here; the other 448 pairs are the development split.

A Pipeguard finding counts for a pair when it is on one of the pair's slice lines.
Two pairs have no labels and 13 have no slice, which leaves 599 scored pairs:
441 development and 158 test.

## Procedure

1. Pipeguard `e6055a0` (main, unchanged) was run on all pairs. This first run
   is the primary result.
2. Errors were analysed on development pairs only. Test pairs were scored but
   not inspected.
3. The changes were committed (`8a9ec71`) and pushed, and only then was the test
   split scored again, once.

The changes made in step 2 are listed in [What changed](#what-changed).

## Results

### Preprocessing leakage, pair level

| Split | Version | TP | FP | FN | Precision (95% CI) | Recall (95% CI) | F1 |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| Test (158) | `e6055a0` | 33 | 7 | 23 | 0.83 (0.68–0.91) | 0.59 (0.46–0.71) | 0.69 |
| Test (158) | `8a9ec71` | 44 | 8 | 12 | 0.85 (0.72–0.92) | 0.79 (0.66–0.87) | 0.81 |
| Test (158) | LeakCheck | 54 | 8 | 2 | 0.87 (0.77–0.93) | 0.96 (0.88–0.99) | 0.92 |
| Development (441) | `e6055a0` | 80 | 43 | 39 | 0.65 (0.56–0.73) | 0.67 (0.58–0.75) | 0.66 |
| Development (441) | `8a9ec71` | 109 | 43 | 10 | 0.72 (0.64–0.78) | 0.92 (0.85–0.95) | 0.80 |
| All (599) | `e6055a0` | 113 | 50 | 62 | 0.69 (0.62–0.76) | 0.65 (0.57–0.71) | 0.67 |
| All (599) | `8a9ec71` | 153 | 51 | 22 | 0.75 (0.69–0.80) | 0.87 (0.82–0.92) | 0.81 |

The development gain is larger than the test gain (recall +0.24 against +0.20),
as expected when the changes were chosen on development errors. Read the test
row as the estimate. With 56 positive test pairs, its intervals are wide.

Head to head on the test split, the two tools disagree about correctness on 24
pairs. LeakCheck is right on 17 of them and Pipeguard on 7 (exact McNemar test,
p = 0.064; it was p = 0.0005 for `e6055a0`, which was right on 6 against 26).
LeakCheck's predictions come from the replication package; it was not rerun here.
Its authors also made the labels.

File level (any finding anywhere in the notebook), all 612 labelled notebooks:
precision 0.64 → 0.69 and recall 0.70 → 0.89.

By source, all splits: Kaggle F1 0.65 → 0.80, GitHub F1 0.79 → 0.84 (24 positives).

Sensitivity check, chosen after the results and not in the protocol: the labels
describe a train and test pair, so a PG004 report (preprocessing before
cross-validation) can be correct and still count as a false positive. Without
PG004, test precision is 0.87 and recall 0.73 (F1 0.80).

### Overlap leakage

Unchanged by this work: pair-level precision 0.42, recall 0.16 on all splits.
In 85 of the 98 positive pairs, the only problem labelled is a model scored on
its own training rows ("train as test"), which Pipeguard has no rule for. On
the in-scope pairs (oversampling before the split and similar), PG005 has recall
0.71 (10 of 14) and precision 0.32. Its false positives are mostly
`validation_data=(X_test, y_test)` in Keras. The labels are inconsistent there:
some such pairs, with and without early-stopping callbacks, are labelled leaky
and others clean, so no rule change was made.

### PG006

The dataset does not label multi-test leakage. PG006 fired in 153 of the 614
notebooks. It has since been measured; see [PG006 precision](#pg006-precision).

## What changed

Each change came from development errors and has unit tests in
`tests/test_encoding.py` and `tests/test_notebook_idioms.py`. None changed a result
on the frozen v1, v2 or v3 corpora.

| Change | Development errors addressed |
| --- | --- |
| `pd.get_dummies` treated like a `OneHotEncoder` fitted on its rows | Most missed categorical-encoding leaks |
| Target encoders (`LabelEncoder`, `LabelBinarizer`, `MultiLabelBinarizer`, `get_dummies`) not reported when only the target receives them | About 9 false alarms |
| `enc.fit(df["c"])` then `enc.transform(df["c"])` linked | 3 missed |
| `sklearn.cross_validation` and `sklearn.grid_search` imports resolved | 8 development notebooks import these; their splits were not seen |
| `pd.qcut`, and `pd.cut` with a bin count, treated as statistics | 3 missed |
| `train.append(test)` treated like `pd.concat` | 2 missed |
| `apply`/`transform`/`agg` lambdas analyzed | 1 missed |
| `category_encoders` classes treated as preprocessors | 1 missed |

The `get_dummies` change reverses a v2 decision to treat it as stateless. Pipeguard
already reported a `OneHotEncoder` fitted on the same rows, and the labels count
both as leakage.

## Errors that remain

Development split, `8a9ec71`, 43 false positives:

- 11 pairs score the model on its own training rows. With no held-out rows in
  the pair, its preprocessing label is 0, even where the notebook does fit a
  scaler on all rows before splitting.
- 10 are PG004 only: preprocessing before cross-validation, which the dataset
  does not label.
- 22 others. Most score the model on a hand-made sample or on Kaggle's unlabelled
  `test.csv`, or impute with statistics of all training rows before a validation
  split. On those, Pipeguard's definition and the labels differ. A few are
  inconsistent labels.

Development split, 10 false negatives:

- 5 have splits Pipeguard does not recognize: index arrays from
  `train_test_split(range(n))`, positional slicing, or a hand-written KFold loop.
- 1 does its preprocessing in a method of a notebook-defined class.
- 1 is labelled leaky for encoding only the target.
- 1 has a slice of a single unrelated line.
- 2 have no leaking line I could identify in the slice.

Test split errors were not inspected, so that a later version can still be
scored on it. Each new version should be scored once, after it is committed.

## Version 0.2

[PROTOCOL_0.2.md](PROTOCOL_0.2.md) was committed (`6a9c710`) before any 0.2 code. The code was
written against a copy of the dataset without the 164 test pairs. The finished version
`fdc47ac` was committed and pushed, and then scored once on the test split. The baseline
is `d440bb3`, scored with the same script.

### Result

| Test split (158 pairs) | Version | TP | FP | FN | Precision (95% CI) | Recall (95% CI) | F1 |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| Preprocessing (primary) | `d440bb3` | 44 | 8 | 12 | 0.85 (0.72–0.92) | 0.79 (0.66–0.87) | 0.81 |
| | `fdc47ac` | 47 | 12 | 9 | 0.80 (0.68–0.88) | 0.84 (0.72–0.91) | 0.82 |
| | LeakCheck | 54 | 8 | 2 | 0.87 (0.77–0.93) | 0.96 (0.88–0.99) | 0.92 |
| Overlap (secondary, PG005 or PG007) | `d440bb3` | 6 | 4 | 22 | 0.60 (0.31–0.83) | 0.21 (0.10–0.40) | 0.32 |
| | `fdc47ac` | 9 | 6 | 19 | 0.60 (0.36–0.80) | 0.32 (0.18–0.51) | 0.42 |
| | LeakCheck | 26 | 1 | 2 | 0.96 (0.82–0.99) | 0.93 (0.77–0.98) | 0.95 |
| Overlap, PG005 alone | `fdc47ac` | 6 | 6 | 22 | 0.50 (0.25–0.75) | 0.21 (0.10–0.40) | 0.30 |

**The primary result did not improve.** Against 0.1, the new version is right on 3 more
preprocessing pairs and wrong on 4 more (exact McNemar test, p = 1.0). Recall rose and
precision fell. For overlap it is right on 3 more and wrong on 2 more (p = 1.0). Neither
change can be told apart from noise with 158 pairs.

LeakCheck remains better. The two tools disagree on 25 preprocessing pairs, of which
LeakCheck is right on 18 (p = 0.043), and on 26 overlap pairs, of which it is right on 24
(p = 0.00001).

| Other splits | Version | Preprocessing P / R / F1 | Overlap P / R / F1 |
| --- | --- | --- | --- |
| Development (441), used for tuning | `d440bb3` | 0.72 / 0.92 / 0.80 | 0.35 / 0.14 / 0.20 |
| | `fdc47ac` | 0.71 / 0.95 / 0.81 | 0.48 / 0.23 / 0.31 |
| All (599) | `d440bb3` | 0.75 / 0.87 / 0.81 | 0.42 / 0.16 / 0.23 |
| | `fdc47ac` | 0.73 / 0.91 / 0.81 | 0.52 / 0.26 / 0.34 |

Overlap recall stays low for a reason: PG007 reports a model only when nothing in the file
evaluates it on other rows, while the labels mark any training score, including one shown
next to a held-out score. Counted anywhere in the file (612 notebooks), overlap recall is
0.16 → 0.40 and precision 0.37 → 0.48.

In all 614 notebooks PG006 fires in 161, PG007 in 35, PG008 in 2 and PG009 in 2. Each of
the last two fired in one or two development notebooks, and those reports were correct.
That is far too few to call either rule tested on real code.

The median scan takes 11 to 15 ms, against about 6 ms for `d440bb3` on the same machine.

### Are the new findings right?

The labels cover one model pair per notebook and only two kinds of leakage, so they say
little about what 0.2 adds. Two raters independently read 66 findings that `4ddb8e2` reports
and `d440bb3` does not, on the development notebooks: one random finding per rule and
notebook, at most 40 per rule. They agree on 65 of 66 (kappa 0.96).

| Rule | Sampled | Correct | Debatable | Wrong |
| --- | ---: | ---: | ---: | ---: |
| PG001 | 8 | 3–4 | 4–5 | 0 |
| PG002 | 2 | 2 | 0 | 0 |
| PG003 | 5 | 5 | 0 | 0 |
| PG004 | 18 | 10 | 8 | 0 |
| PG005 | 2 | 2 | 0 | 0 |
| PG006 | 8 | 7 | 0 | 1 |
| PG007 | 21 | 15 | 6 | 0 |
| PG008 | 1 | 1 | 0 | 0 |
| PG009 | 1 | 1 | 0 | 0 |
| All | 66 | 46–47 | 18–19 | 1 |

"Debatable" means true but harmless or deliberate: one-hot encoding of a fixed set of
categories, a fill value for a column without gaps, or a score printed as "training
accuracy". The rules were tuned on these notebooks, so this is not a held-out estimate.
Labels: [new_findings_labels.json](new_findings_labels.json).

### PG006 precision

Sampled and labelled as the protocol describes, on what `d440bb3` reports. Two raters
labelled 56 notebooks without seeing Pipeguard's output.

| Question | Agreement (kappa) | Yes, where PG006 fired | Yes, where it did not |
| --- | --- | --- | --- |
| Is one held-out set scored for several models or settings? | 1.00 (1.00) | 39/40 = 0.98 (0.87–1.00) | 4/16 |
| Do the shown scores inform a choice between them? | 0.95 (0.89) | 21/40 = 0.53 (0.37–0.67) | 2/16 |

An earlier version of this page guessed that PG006's precision was "probably low". By the
definition of Yang et al., which the rule implements, that was wrong. By the stricter
question of whether the reuse mattered, about half of the reports do.
Labels: [pg006_labels.json](pg006_labels.json).

**The raters in both studies are language-model agents, not people.** Raters of the same
kind can share the same mistakes, so their agreement is weaker evidence than that of two
people. The labels are published so that a person can check them.

## Reproduce

```sh
git clone https://github.com/smilevo/data-leakage-manifestation
cd data-leakage-manifestation && git checkout eb78b6916e379b03b87a8bceba978d43606ed6cd
bsdtar -xf data/files.rar -C data   # RAR5; unrar also works
cd -
python benchmarks/external/draoui.py /path/to/data-leakage-manifestation --output results.json
```

Each source is scanned alone in a temporary folder. A full run takes about 15 s.
`--errors dev` lists development-split errors on stderr.
