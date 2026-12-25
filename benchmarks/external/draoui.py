"""Score Pipeguard against the Draoui et al. labelled notebooks.

See PROTOCOL.md. The dataset is not bundled: clone
https://github.com/smilevo/data-leakage-manifestation, extract data/files.rar
into data/ (RAR5: bsdtar -xf data/files.rar -C data, or unrar) and pass the clone's path.
"""

import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

from pipeguard.cli import scan

PREPROCESSING = {"PG001", "PG002", "PG003", "PG004"}
OVERLAP = {"PG005", "PG007"}  # PG005 alone is reported too (PROTOCOL_0.2.md)
UNLABELLED = ("PG006", "PG007", "PG008", "PG009")


def wilson(successes, total, z=1.959964):
    if not total:
        return None
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [round(centre - half, 4), round(centre + half, 4)]


def metrics(pairs):
    """pairs: iterable of (truth, prediction) booleans."""
    pairs = list(pairs)
    tp = sum(t and p for t, p in pairs)
    fp = sum(p and not t for t, p in pairs)
    fn = sum(t and not p for t, p in pairs)
    tn = len(pairs) - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return {
        "n": len(pairs), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "precision_ci": wilson(tp, tp + fp),
        "recall": recall, "recall_ci": wilson(tp, tp + fn), "f1": f1,
    }


def mcnemar(b, c):
    """Exact two-sided McNemar p-value for b and c discordant pairs."""
    n = b + c
    if not n:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def label(value):
    return None if value.strip() == "" else float(value) == 1.0


def only_train_as_test(manifestations):
    parts = {part.strip().lower().rstrip("\\") for part in manifestations.replace("\n", ",").split(",")}
    parts.discard("")
    return bool(parts) and all(part.startswith("train as test") for part in parts)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(dataset):
    data = dataset / "data"
    files = data / "files"
    annotation = data / "Dataset annotation.csv"
    rows = list(csv.DictReader(annotation.open(encoding="utf-8")))
    leakcheck = {(r["File"], r["pair"]): r for r in csv.DictReader(
        (data / "test_data_full_results.csv").open(encoding="utf-8"))}
    results, timings = [], []
    with tempfile.TemporaryDirectory() as temporary:
        for index, row in enumerate(rows):
            base = row["file"]
            if not (files / f"{base}.py").exists():
                base = "GitHubCrawler-" + base
            source = files / f"{base}.py"
            mapping = files / f"{base}-fact" / "_snippets" / f"{row['pair']}_mapping.fact"
            slice_lines = None
            if mapping.exists():
                slice_lines = {int(line.split()[1]) for line in mapping.open(encoding="utf-8") if line.strip()}
            folder = Path(temporary) / str(index)
            folder.mkdir()
            (folder / "pyproject.toml").write_text("")
            target = folder / "notebook.py"
            shutil.copyfile(source, target)
            start = time.perf_counter()
            findings, errors = scan(target)
            timings.append(time.perf_counter() - start)
            shutil.rmtree(folder)
            found = [(d.line, d.code) for d in findings if not d.path]

            def hit(codes, lines=None):
                return any(code in codes and (lines is None or line in lines) for line, code in found)

            key = (row["file"], row["pair"])
            other = leakcheck.get(key)
            results.append({
                "file": row["file"], "pair": row["pair"],
                "split": "test" if other else "dev",
                "source": "github" if base.startswith("GitHubCrawler-") else "kaggle",
                "preprocessing": label(row["preproc GT"]),
                "overlap": label(row["overlap GT"]),
                "overlap_in_scope": label(row["overlap GT"]) and not only_train_as_test(row["overlap manifestations"]),
                "preprocessing_manifestations": row["preprocessing manifestations"],
                "overlap_manifestations": row["overlap manifestations"],
                "has_slice": slice_lines is not None,
                "findings": found,
                "errors": [error.replace(str(target), "notebook.py") for error in errors],
                "pred_preprocessing": hit(PREPROCESSING, slice_lines) if slice_lines is not None else None,
                "pred_overlap": hit(OVERLAP, slice_lines) if slice_lines is not None else None,
                "pred_overlap_pg005": hit({"PG005"}, slice_lines) if slice_lines is not None else None,
                "pred_preprocessing_file": hit(PREPROCESSING),
                "pred_overlap_file": hit(OVERLAP),
                "leakcheck_preprocessing": other["preproc_LeakCheck"] == "True" if other else None,
                "leakcheck_overlap": other["overlap_LeakCheck"] == "True" if other else None,
            })
    return rows, results, timings


def summarize(results, timings, dataset):
    labelled = [r for r in results if r["preprocessing"] is not None]
    sliced = [r for r in labelled if r["has_slice"]]

    def score(subset, truth, prediction):
        return metrics((r[truth], r[prediction]) for r in subset)

    summary = {
        "dataset": {
            "annotation_sha256": sha256(dataset / "data" / "Dataset annotation.csv"),
            "rows": len(results), "labelled": len(labelled), "with_slice": len(sliced),
        },
        "python": sys.version.split()[0],
        "parse_errors": sorted({r["file"] for r in results if r["errors"]}),
        "median_scan_ms": round(statistics.median(timings) * 1000, 2),
        "preprocessing_pair": score(sliced, "preprocessing", "pred_preprocessing"),
        "preprocessing_file": score(labelled, "preprocessing", "pred_preprocessing_file"),
        "overlap_pair": score(sliced, "overlap", "pred_overlap"),
        "overlap_pair_pg005_alone": score(sliced, "overlap", "pred_overlap_pg005"),
        "overlap_pair_in_scope": score(
            [r for r in sliced if r["overlap_in_scope"] or not r["overlap"]], "overlap", "pred_overlap"),
        "overlap_file": score(labelled, "overlap", "pred_overlap_file"),
        "by_split": {},
        "files_reporting": {
            rule: sum(any(code == rule for _, code in r["findings"]) for r in results)
            for rule in UNLABELLED
        },
    }
    for split in ("dev", "test"):
        part = [r for r in sliced if r["split"] == split]
        summary["by_split"][split] = {
            "preprocessing_pair": score(part, "preprocessing", "pred_preprocessing"),
            "overlap_pair": score(part, "overlap", "pred_overlap"),
            "overlap_pair_pg005_alone": score(part, "overlap", "pred_overlap_pg005"),
        }
    for source in ("kaggle", "github"):
        part = [r for r in sliced if r["source"] == source]
        summary["by_split"][source] = {"preprocessing_pair": score(part, "preprocessing", "pred_preprocessing")}
    test = [r for r in sliced if r["split"] == "test"]
    head = {}
    for kind in ("preprocessing", "overlap"):
        both = [r for r in test if r[f"leakcheck_{kind}"] is not None]
        ours = [r[kind] == r[f"pred_{kind}"] for r in both]
        theirs = [r[kind] == r[f"leakcheck_{kind}"] for r in both]
        b = sum(o and not t for o, t in zip(ours, theirs))
        c = sum(t and not o for o, t in zip(ours, theirs))
        head[kind] = {
            "pipeguard": score(both, kind, f"pred_{kind}"),
            "leakcheck": score(both, kind, f"leakcheck_{kind}"),
            "only_pipeguard_correct": b, "only_leakcheck_correct": c,
            "mcnemar_p": round(mcnemar(b, c), 6),
        }
    summary["head_to_head_test"] = head
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="clone of smilevo/data-leakage-manifestation")
    parser.add_argument("--output", type=Path, help="write the summary and per-pair results as JSON")
    parser.add_argument("--errors", choices=("dev",), help="list development-split errors only")
    args = parser.parse_args(argv)
    _, results, timings = run(args.dataset)
    summary = summarize(results, timings, args.dataset)
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.write_text(json.dumps({"summary": summary, "pairs": results}, indent=2) + "\n")
    if args.errors:
        for r in results:
            if r["split"] != "dev" or r["preprocessing"] is None or not r["has_slice"]:
                continue
            if r["preprocessing"] != r["pred_preprocessing"]:
                kind = "FN" if r["preprocessing"] else "FP"
                print(f"{kind}\t{r['file']}\t{r['preprocessing_manifestations']!r}\t{r['findings']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
