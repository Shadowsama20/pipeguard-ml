"""Imported modules must not slow down or starve the analysis of the scanned file."""

from pathlib import Path
import tempfile
import unittest

from pipeguard import analyzer
from pipeguard.cli import scan

TRAIN = """\
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from library import prepare


def build_features(frame):
    return StandardScaler().fit_transform(frame)


X = build_features(prepare(pd.read_csv("data.csv")))
X_train, X_test = train_test_split(X)
"""


def scan_with(library):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "pyproject.toml").write_text("", encoding="utf-8")
        (root / "library.py").write_text(library, encoding="utf-8")
        (root / "train.py").write_text(TRAIN, encoding="utf-8")
        return scan(root / "train.py")


def codes(result):
    findings, errors = result
    assert not errors, errors
    return [(finding.line, finding.code) for finding in findings]


class LargeProjectTests(unittest.TestCase):
    long_function = "def work(value):\n" + "    value = value + 1\n" * 1000 + "    return value\n\n"
    prepare = "def prepare(frame):\n    return frame\n\n"
    # Enough calls to use up the whole budget of the scanned file.
    calls = analyzer.TOTAL_INLINE_BUDGET // 1000 + 5

    def test_methods_of_imported_modules_do_not_use_the_scan_budget(self):
        methods = "".join(f"    def method_{n}(self, value):\n        return work(value)\n"
                          for n in range(self.calls))
        library = self.long_function + self.prepare + "class Tools:\n" + methods
        self.assertEqual(codes(scan_with(library)), [(8, "PG001")])

    def test_top_level_code_of_imported_modules_does_not_use_the_scan_budget(self):
        library = self.long_function + self.prepare + "work(1)\n" * self.calls
        self.assertEqual(codes(scan_with(library)), [(8, "PG001")])

    def test_suppressions_still_apply_in_imported_modules(self):
        library = ("from sklearn.preprocessing import StandardScaler\n\n"
                   "def prepare(frame):\n"
                   "    return StandardScaler().fit_transform(frame)")
        self.assertIn((4, "PG001"), codes(scan_with(library + "\n")))
        self.assertEqual(codes(scan_with(library + "  # pipeguard: ignore[PG001]\n")),
                         [(8, "PG001")])


if __name__ == "__main__":
    unittest.main()
