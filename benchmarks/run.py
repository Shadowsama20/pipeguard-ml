"""Run frozen, manually labelled fixtures without importing or executing their code."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

RULES = ('PG001', 'PG002', 'PG003', 'PG004', 'PG005', 'PG006')


def score(rows):
    tp = sum(len(r['expected'] & r['actual']) for r in rows)
    fp = sum(len(r['actual'] - r['expected']) for r in rows)
    fn = sum(len(r['expected'] - r['actual']) for r in rows)
    ratio = lambda a, b: a / b if b else None
    return dict(tp=tp, fp=fp, fn=fn, precision=ratio(tp, tp+fp),
                recall=ratio(tp, tp+fn), f1=ratio(2*tp, 2*tp+fp+fn))


def run(corpus, repeat=5):
    from pipeguard import analyzer, cli
    from pipeguard.cli import scan
    raw = corpus.read_bytes()
    cases = json.loads(raw)
    if len({c['id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate case IDs')
    rows = []
    timings = []
    with TemporaryDirectory() as tmp:
        files = []
        for case in cases:
            if 'files' in case:
                # A multi-file case is a small project in its own directory; its
                # entry file is scanned and findings in other files carry their path.
                root = Path(tmp) / 'projects' / case['id']
                for name, text in case['files'].items():
                    target = root / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(text, encoding='utf-8')
            else:
                root = Path(tmp)
                (root / case['filename']).write_text(case['source'], encoding='utf-8')
            files.append((root, root / case['filename']))
        for _ in range(repeat):
            current = []
            start = perf_counter()
            for case, (root, path) in zip(cases, files):
                found, errors = scan(path, case['index_splits'])
                if errors:
                    raise RuntimeError(f"{case['id']}: {errors}")
                actual = set()
                for d in found:
                    other = getattr(d, 'path', None)
                    if other and Path(other) != path:
                        actual.add((d.cell, d.line, d.code, Path(other).relative_to(root).as_posix()))
                    else:
                        actual.add((d.cell, d.line, d.code))
                expected = {(d['cell'], d['line'], d['code'], *([d['file']] if 'file' in d else []))
                            for d in case['expected']}
                current.append(dict(id=case['id'], tier=case['tier'], expected=expected, actual=actual))
            timings.append(perf_counter()-start)
            if rows and rows != current:
                raise RuntimeError('Nondeterministic scan results')
            rows = current
    by_rule = {rule: score([dict(expected={d for d in r['expected'] if d[2]==rule},
                                     actual={d for d in r['actual'] if d[2]==rule}) for r in rows])
               for rule in RULES}
    clean = [r for r in rows if not r['expected']]
    positive = [r for r in rows if r['expected']]
    return dict(corpus_sha256=hashlib.sha256(raw).hexdigest(),
                analyzer_sha256=hashlib.sha256(Path(analyzer.__file__).read_bytes()).hexdigest(),
                cli_sha256=hashlib.sha256(Path(cli.__file__).read_bytes()).hexdigest(),
                python=platform.python_version(),
                platform=platform.platform(), cases=len(rows), tiers=dict(Counter(r['tier'] for r in rows)),
                positive_cases=len(positive), clean_cases=len(clean), clean_false_positive_cases=sum(bool(r['actual']) for r in clean),
                exact_cases=sum(r['actual']==r['expected'] for r in rows), overall=score(rows),
                by_tier={tier:score([r for r in rows if r['tier']==tier]) for tier in sorted({r['tier'] for r in rows})},
                by_rule=by_rule, median_scan_ms=1000*median(timings), repeats=repeat,
                rows=[dict(r, expected=sorted(r['expected']), actual=sorted(r['actual'])) for r in rows])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, default=Path(__file__).with_name('cases.json'))
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check', action='store_true', help='Fail if a core or helper case has unexpected findings; challenge gaps are reported but not gated.')
    args=parser.parse_args()
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    result=run(args.corpus,args.repeat)
    payload=json.dumps(result,indent=2)+'\n'
    if args.output:
        args.output.write_text(payload,encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
    for row in result['rows']:
        if row['expected'] != row['actual']:
            print(f"{row['tier']} {row['id']}: expected {row['expected']}, got {row['actual']}",file=sys.stderr)
    return int(args.check and any(r['tier'] in {'core','helper'} and r['actual']!=r['expected'] for r in result['rows']))


if __name__ == '__main__':
    raise SystemExit(main())
