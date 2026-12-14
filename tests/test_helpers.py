"""Focused regressions for bounded, same-module helper expansion."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest

from pipeguard.cli import main


IMPORTS = (
    "from sklearn.preprocessing import StandardScaler as S\n"
    "from sklearn.model_selection import train_test_split as split\n"
)


class HelperTests(unittest.TestCase):
    def scan(self, source, *, notebook=False, options=()):
        with TemporaryDirectory() as directory:
            path = Path(directory) / ("case.ipynb" if notebook else "case.py")
            path.write_text(source, encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                status = main([*options, str(path)])
            return status, out.getvalue(), err.getvalue()

    def scan_py(self, source, **kwargs):
        return self.scan(IMPORTS + dedent(source).lstrip(), **kwargs)

    def assert_clean(self, source):
        self.assertEqual(self.scan_py(source), (0, "", ""))

    def test_returned_features_before_split(self):
        status, out, err = self.scan_py('''
            def prepare(data):
                return S().fit_transform(data)
            a, b = split(prepare(X))
        ''')
        self.assertEqual((status, err), (1, ""))
        self.assertIn("case.py:4:12: PG001", out)

    def test_keyword_only_and_positional_only_arguments(self):
        status, out, err = self.scan_py('''
            def prepare(data, /, *, scale):
                return scale.fit_transform(data)
            a, b = split(prepare(X, scale=S()))
        ''')
        self.assertEqual((status, err), (1, ""))
        self.assertIn("PG001", out)

    def test_index_split_test_partition(self):
        status, out, err = self.scan_py('''
            from src.splitting import group_split
            def prepare(data):
                return S().fit_transform(data)
            a, b = group_split(X, y, stars)
            prepare(data=X.iloc[b])
        ''', options=("--index-split", "src.splitting.group_split"))
        self.assertEqual((status, err), (1, ""))
        self.assertIn("case.py:5:12: PG002", out)

    def test_cv_and_pandas_through_helpers(self):
        status, out, err = self.scan_py('''
            from sklearn.model_selection import cross_val_score
            def impute(data):
                return data.fillna(data.median())
            def prepare(data):
                return S().fit_transform(data)
            X = impute(df)
            a, b = split(X)
            cross_val_score(model, prepare(a), y_train)
        ''')
        self.assertEqual((status, err), (1, ""))
        self.assertIn("PG003", out)
        self.assertIn("PG004", out)
        self.assertNotIn("PG001", out)

    def test_module_scope_not_caller_scope(self):
        status, out, err = self.scan_py('''
            def prepare(data):
                return S().fit_transform(data)
            alias = prepare
            def main(X):
                S = unrelated
                a, b = split(alias(X))
        ''')
        self.assertEqual((status, err), (1, ""))
        self.assertIn("PG001", out)

    def test_alias_rebinding_and_train_only(self):
        self.assert_clean('''
            def prepare(data):
                return S().fit_transform(data)
            a, b = split(X)
            prepare(a)
            prepare = identity
            c, d = split(prepare(Z))
        ''')

    def test_decorated_wrappers_are_not_expanded(self):
        self.assert_clean('''
            @replace_with_identity
            def prepare(data):
                return S().fit_transform(data)
            a, b = split(prepare(X))
        ''')

    def test_default_arguments_are_expanded(self):
        status, out, err = self.scan_py('''
            def defaults(data, scale=S()):
                return scale.fit_transform(data)
            c, d = split(defaults(Z))
        ''')
        self.assertEqual((status, err), (1, ""))
        self.assertIn("case.py:4:12: PG001", out)

    def test_recursive_call_and_depth_guard(self):
        self.assert_clean('''
            def recurse(data):
                return recurse(data)
            recurse(X)
        ''')
        source = "def helper0(data):\n    return S().fit_transform(data)\n"
        for n in range(1, 11):
            source += f"def helper{n}(data):\n    return helper{n-1}(data)\n"
        source += "a, b = split(helper10(X))\n"
        # A depth-limited unknown call must not recurse forever or crash.
        self.assert_clean(source)

    def test_notebook_reports_definition_cell(self):
        source = json.dumps({"cells": [
            {"cell_type": "code", "source": IMPORTS},
            {"cell_type": "markdown", "source": "notes"},
            {"cell_type": "code", "source": "def f(x):\n    return S().fit_transform(x)"},
            {"cell_type": "code", "source": "a, b = split(f(X))"},
        ]})
        status, out, err = self.scan(source, notebook=True)
        self.assertEqual((status, err), (1, ""))
        self.assertIn("case.ipynb:cell 3:2:12: PG001", out)

    def test_unrelated_helper_and_invalid_binding(self):
        self.assert_clean('''
            def prepare(data):
                return S().fit_transform(data)
            prepare(reference)
            a, b = split(X)
            c, d = split(prepare(unknown=Z))
        ''')


if __name__ == '__main__':
    unittest.main()
