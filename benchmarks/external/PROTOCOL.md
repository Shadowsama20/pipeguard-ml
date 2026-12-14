# External evaluation on the Draoui et al. labelled notebooks

This protocol was committed before Pipeguard was run on the dataset. Results,
including the first run, are reported against it in `README.md` in this folder.

## Why this dataset

Pipeguard's own benchmarks (v1 to v3) were written by the same author as the
code. This dataset was labelled by other researchers, for a different tool, before
this evaluation was planned:

> Taha Draoui et al., *Understanding How Data Leakage Manifests in Real-World
> Machine Learning Notebooks*, Information and Software Technology (2026).
> Replication package: https://github.com/smilevo/data-leakage-manifestation

## Data

- Repository commit `eb78b6916e379b03b87a8bceba978d43606ed6cd`.
- `data/Dataset annotation.csv`, SHA-256 `f3732327228796ff2d8938d3037e3741823243310ca753357cf1744d7043825b`:
  614 rows, one labelled train and test model pair per notebook, with binary
  preprocessing and overlap labels and the authors' manifestation categories.
- `data/files.rar`, SHA-256 `ca7afd741f3e832e50a133647303e03fa1003cfbcea12a539fff7bbf1e463fe9`:
  the notebooks converted to Python (450 Kaggle, 164 GitHub), and for every
  model pair a `_mapping.fact` file listing the source lines of its slice.
- `data/test_data_full_results.csv`, SHA-256 `67c179f7c54e20273dea95843cd565edceb4f3937b0884b8dce1ef36f109f7c7`:
  164 of the annotated pairs with predictions from the authors' LeakCheck detector.

The repository has no license file, so no data is copied into Pipeguard; the
scorer reads a local clone.

What was seen before this protocol was written: the file layout, the count of
rows and positive labels, the manifestation category counts, and the first
lines of one source file. No Pipeguard output on any file was seen.

## Tool under test

Pipeguard at `e6055a0` (main after PR #7), unchanged, with default options. Each
source is copied alone into an empty temporary folder with a `pyproject.toml`, so
imports cannot resolve to other notebooks in the dataset.

## Scoring

- Unit: the labelled model pair. Two rows with blank labels are excluded.
- Preprocessing prediction: Pipeguard reports PG001, PG002, PG003 or PG004 on a
  line in the pair's slice. Compared with `preproc GT`.
- Overlap prediction: PG005 on a line in the pair's slice. Compared with
  `overlap GT`, and separately on the in-scope subset: overlap positives whose
  only manifestation is "train as test" (evaluating on the training data) are
  dropped, because Pipeguard has no rule for that pattern.
- Pairs without a mapping file are excluded from pair-level scores.
- File-level variant, reported as secondary: any such finding anywhere in the file.
- A file Pipeguard cannot parse counts as a negative prediction and is listed.
- Precision, recall and F1 with Wilson 95% intervals for precision and recall.
- Head-to-head: on the 164 pairs with LeakCheck predictions, both tools' precision,
  recall and F1 against the same labels, the discordant pair counts, and an exact
  two-sided McNemar test on correctness.
- PG006 is not labelled in this dataset. How often it fires is reported, not scored.

## Splits for anything that follows

The 164 LeakCheck pairs are the held-out test split. The other 448 labelled pairs
are the development split. If Pipeguard is changed after the first run, error
analysis looks only at development pairs, and the test split is scored once per
reported version. The first run of `e6055a0` is the primary result whatever
changes follow.
