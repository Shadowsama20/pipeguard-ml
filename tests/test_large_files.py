"""Long files: the analysis must not take memory or time that explodes with their length."""

import gc
from pathlib import Path
import random
import re
import time
import tracemalloc
import unittest
from unittest import mock

from pipeguard import analyzer
from pipeguard.cli import scan
from pipeguard.fixes import hint
from pipeguard.temporal import WILDCARD, covers


IMPORTS = """\
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score, train_test_split
df = pd.read_csv("a.csv")
"""


def lines(template, count):
    return IMPORTS + "".join(template.format(i=i) for i in range(count))


def codes(source):
    findings, errors = scan(Path("example.py"), source=source)
    return [finding.code for finding in findings], errors


class MemoryTests(unittest.TestCase):
    def peak(self, source):
        gc.collect()
        tracemalloc.start()
        try:
            self.assertEqual(codes(source), ([], []))
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    def test_chained_assignments(self):
        # scipy/integrate/_lebedev.py has 5,000 of these and once took over 3 GB.
        template = "end, table = fill({i}, end, table)\ntable.x[:end] = {i}\n"
        self.assertLess(self.peak(lines(template, 1200)), 60_000_000)

    def test_dropped_lineages_are_found_again(self):
        source = lines('df["c{i}"] = df["c{i}"].fillna(df["c{i}"].mean())\n', 60)
        source += "cross_val_score(model, df, y)\ntrain, test = train_test_split(df)\n"
        expected = codes(source)
        self.assertEqual(len(expected[0]), 120)
        with mock.patch.multiple(analyzer, LARGE_LINEAGE=2, MAX_STORED_LINEAGE=10):
            self.assertEqual(codes(source), expected)

    def test_running_out_of_memory_is_reported(self):
        for method in ("visit_Assign", "finish"):
            with self.subTest(method=method), mock.patch.object(
                    analyzer.Analyzer, method, side_effect=MemoryError):
                self.assertEqual(
                    codes("x = 1\n"), ([], ["example.py: too large to analyze"]))

    def test_garbage_collector_is_restored(self):
        self.assertTrue(gc.isenabled())
        codes("x = 1\n")
        self.assertTrue(gc.isenabled())
        gc.disable()
        try:
            codes("x = 1\n")
            self.assertFalse(gc.isenabled())
        finally:
            gc.enable()


class TimeTests(unittest.TestCase):
    """Each of these took from ten seconds to forever before."""

    def check(self, source, count):
        start = time.perf_counter()
        found, errors = codes(source)
        self.assertLess(time.perf_counter() - start, 10)
        self.assertEqual((len(found), errors), (count, []))

    def test_row_and_group_splits_of_the_same_data(self):
        self.check(lines("a, b = train_test_split(df)\n"
                         "c = next(GroupKFold(5).split(df, y, g))\n", 400), 400)

    def test_splits_of_splits(self):
        self.check(lines("X, b{i} = train_test_split(X)\n"
                         "m{i}.fit(X, y)\nm{i}.score(b{i}, z)\n", 500), 0)

    def test_hints_for_many_findings(self):
        source = lines("def f{i}(X, y):\n    X = StandardScaler().fit_transform(X)\n"
                       "    return train_test_split(X, y)\n", 500)
        source = "from sklearn.preprocessing import StandardScaler\n" + source
        found, _ = scan(Path("example.py"), source=source)
        start = time.perf_counter()
        self.assertEqual(len({hint(source, finding) for finding in found}), 1)
        self.assertLess(time.perf_counter() - start, 5)
        self.assertEqual(len(found), 500)

    def test_column_names_with_unknown_parts(self):
        name = "{{a}}_{{b}}_{{c}}_{{d}}_{{e}}_{{f}}"
        self.check(lines(f"df[f'{name}_{{i}}'] = df['s'].shift(1)\n", 60)
                   + "X = df['" + "_" * 60 + "']\ntrain, test = train_test_split(X)\n", 0)


class ColumnNameTests(unittest.TestCase):
    def test_same_as_a_regular_expression(self):
        rng = random.Random(1)
        for _ in range(5000):
            pattern = "".join(rng.choices("ab" + WILDCARD, k=rng.randint(0, 5)))
            name = "".join(rng.choices("ab", k=rng.randint(0, 7)))
            expression = ".*".join(map(re.escape, pattern.split(WILDCARD)))
            if WILDCARD in pattern:
                self.assertEqual(covers(pattern, name),
                                 re.fullmatch(expression, name) is not None, (pattern, name))


if __name__ == "__main__":
    unittest.main()
