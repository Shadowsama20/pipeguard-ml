"""Function bodies analyzed at their call sites, within a file and across project files."""

import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import textwrap
import time
import unittest

from pipeguard.cli import main, scan


FEATURES = """\
from sklearn.preprocessing import StandardScaler
def prepare(df):
    df = df.dropna()
    scaler = StandardScaler()
    return scaler.fit_transform(df)
"""
SPLIT = "from sklearn.model_selection import train_test_split as split\n"


def code(*parts):
    """Join test snippets, dedenting each one separately."""
    return "".join(textwrap.dedent(part) for part in parts)


class Project:
    """A temporary project directory with several files."""

    def __init__(self, files):
        self.directory = TemporaryDirectory()
        self.root = Path(self.directory.name)
        for name, text in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(text), encoding="utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.directory.cleanup()

    def findings(self, entry, index_splits=()):
        diagnostics, errors = scan(self.root / entry, index_splits)
        if errors:
            raise AssertionError(errors)
        return {(Path(d.path).relative_to(self.root.resolve()).as_posix() if d.path else entry,
                 d.line, d.code) for d in diagnostics}

    def run(self, entry, *options):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = main([*options, str(self.root / entry)])
        return status, stdout.getvalue(), stderr.getvalue()


def findings(source):
    with Project({"train.py": source}) as project:
        return project.findings("train.py")


class SameFileTests(unittest.TestCase):
    def test_multi_statement_helper_before_split(self):
        self.assertEqual(findings(code(FEATURES, SPLIT, """\
            X_train, X_test = split(prepare(raw))
        """)), {("train.py", 5, "PG001")})

    def test_helper_on_test_part(self):
        self.assertEqual(findings(code(FEATURES, SPLIT, """\
            X_train, X_test = split(raw)
            X_train = prepare(X_train)
            X_test = prepare(X_test)
        """)), {("train.py", 5, "PG002")})

    def test_literal_flags_choose_the_branch(self):
        source = code(SPLIT, """\
            from sklearn.preprocessing import StandardScaler
            def preprocess(df, scaler, fit=False):
                if fit:
                    return scaler.fit_transform(df)
                return scaler.transform(df)
            scaler = StandardScaler()
            X_train, X_test = split(X)
            X_train = preprocess(X_train, scaler, fit=True)
            X_test = preprocess(X_test, scaler{flag})
        """)
        self.assertEqual(findings(source.format(flag="")), set())
        self.assertEqual(findings(source.format(flag=", fit=True")), {("train.py", 5, "PG002")})

    def test_rebound_flag_is_not_trusted(self):
        # The parameter is reassigned, so both branches are analyzed.
        self.assertEqual(findings(code(SPLIT, """\
            from sklearn.preprocessing import StandardScaler
            def preprocess(df, fit=False):
                fit = should_fit(df)
                if fit:
                    return StandardScaler().fit_transform(df)
                return df
            X_train, X_test = split(X)
            X_test = preprocess(X_test)
        """)), {("train.py", 6, "PG002")})

    def test_in_place_changes_reach_the_caller(self):
        self.assertEqual(findings(code(SPLIT, """\
            def impute(df):
                df.fillna(df.mean(), inplace=True)
            def add_column(df):
                df["z"] = df["x"] - df["x"].median()
            impute(a)
            add_column(b)
            a_train, a_test = split(a)
            b_train, b_test = split(b)
        """)), {("train.py", 3, "PG003"), ("train.py", 5, "PG003")})

    def test_changes_to_a_copy_stay_local(self):
        self.assertEqual(findings(code(SPLIT, """\
            def summary(df):
                df = df.copy()
                df["z"] = df["x"] - df["x"].median()
                return df["z"].describe()
            summary(data)
            train, test = split(data)
        """)), set())

    def test_statistic_on_training_rows_before_a_nested_split(self):
        self.assertEqual(findings(code(SPLIT, """\
            X_train, X_test = split(X)
            X_train = X_train.fillna(X_train.median())
            X_fit, X_val = split(X_train)
        """)), {("train.py", 3, "PG003")})

    def test_validation_partition_named_in_message(self):
        with Project({"train.py": SPLIT + textwrap.dedent("""\
            from sklearn.preprocessing import StandardScaler
            X_train, X_test = split(X)
            X_fit, X_val = split(X_train)
            StandardScaler().fit(X_val)
        """)}) as project:
            status, output, _ = project.run("train.py")
        self.assertEqual(status, 1)
        self.assertIn("PG002 fit learns from a held-out validation partition", output)

    def test_uncalled_entry_point_is_still_analyzed(self):
        self.assertEqual(findings(code(FEATURES, SPLIT, """\
            def main():
                X_train, X_test = split(prepare(load()))
            run(main)
        """)), {("train.py", 5, "PG001")})

    def test_recursion_and_depth_limits(self):
        self.assertEqual(findings(code(SPLIT, """\
            def unwrap(x, depth):
                if depth:
                    return unwrap(x, depth - 1)
                return x
            a, b = split(unwrap(data, 3))
        """)), set())

    def test_large_fan_out_finishes(self):
        lines = [SPLIT, "from sklearn.preprocessing import StandardScaler\n",
                 "def f6(x):\n    return StandardScaler().fit_transform(x)\n"]
        for level in range(5, -1, -1):
            calls = "".join(f"    x = f{level + 1}(x)\n" for _ in range(10))
            lines.append(f"def f{level}(x):\n{calls}    return x\n")
        lines.append("a, b = split(f0(data))\n")
        start = time.perf_counter()
        self.assertEqual(findings("".join(lines)), {("train.py", 4, "PG001")})
        self.assertLess(time.perf_counter() - start, 10)


class MultiTestThroughHelpersTests(unittest.TestCase):
    EVALUATE = code(SPLIT, """\
        from sklearn.metrics import accuracy_score
        def evaluate(model, X, y):
            predictions = model.predict(X)
            return accuracy_score(y, predictions)
        X_train, X_test, y_train, y_test = split(X, y)
    """)

    def test_reported_at_the_second_call(self):
        self.assertEqual(findings(code(self.EVALUATE, """\
            lr.fit(X_train, y_train)
            rf.fit(X_train, y_train)
            print(evaluate(lr, X_test, y_test))
            print(evaluate(rf, X_test, y_test))
        """)), {("train.py", 10, "PG006")})

    def test_reported_at_the_call_inside_a_loop(self):
        self.assertEqual(findings(code(self.EVALUATE, """\
            for c in [0.1, 1, 10]:
                model = Model(C=c).fit(X_train, y_train)
                print(evaluate(model, X_test, y_test))
        """)), {("train.py", 9, "PG006")})

    def test_one_evaluation_is_clean(self):
        self.assertEqual(findings(code(self.EVALUATE, """\
            model.fit(X_train, y_train)
            print(evaluate(model, X_test, y_test))
        """)), set())

    def test_repeated_validation_use_is_selection(self):
        # Even with no single-use test set, a validation split exists for reuse.
        self.assertEqual(findings(code(self.EVALUATE, """\
            X_fit, X_val, y_fit, y_val = split(X_train, y_train)
            for c in [0.1, 1, 10]:
                model = Model(C=c).fit(X_fit, y_fit)
                print(evaluate(model, X_val, y_val))
        """)), set())


class CrossFileTests(unittest.TestCase):
    def test_sibling_module_and_output(self):
        with Project({"features.py": FEATURES, "train.py": code(SPLIT, """\
            from features import prepare
            X_train, X_test = split(prepare(raw))
        """)}) as project:
            self.assertEqual(project.findings("train.py"), {("features.py", 5, "PG001")})
            status, output, errors = project.run("train.py")
        self.assertEqual((status, errors), (1, ""))
        self.assertIn("features.py:5:12: PG001", output)
        self.assertIn("(reached from ", output)
        self.assertIn("train.py, line 3)", output)

    def test_package_alias_and_relative_imports(self):
        files = {"src/__init__.py": "", "src/features.py": FEATURES}
        entries = {
            "absolute.py": SPLIT + "from src.features import prepare\na, b = split(prepare(raw))\n",
            "alias.py": SPLIT + "import src.features as f\na, b = split(f.prepare(raw))\n",
            "src/relative.py": SPLIT + "from .features import prepare\na, b = split(prepare(raw))\n",
            "src/module.py": SPLIT + "from . import features\na, b = split(features.prepare(raw))\n",
        }
        with Project({**files, **entries}) as project:
            for entry in entries:
                with self.subTest(entry=entry):
                    self.assertEqual(project.findings(entry), {("src/features.py", 5, "PG001")})

    def test_project_splitter_is_recognized(self):
        splitting = """\
            from sklearn.model_selection import GroupShuffleSplit
            def group_split(X, y, groups):
                if groups.isna().any():
                    raise ValueError("missing groups")
                train, test = next(GroupShuffleSplit(n_splits=1).split(X, y, groups))
                return train, test
        """
        train = """\
            from sklearn.preprocessing import StandardScaler
            from src.splitting import group_split
            {before}
            train, test = group_split(X, y, groups)
            {after}
        """
        cases = {
            ("X = StandardScaler().fit_transform(X)", ""): {("train.py", 3, "PG001")},
            ("", "scaler = StandardScaler().fit(X.iloc[train])"): set(),
            ("", "scaler = StandardScaler().fit(X.iloc[test])"): {("train.py", 5, "PG002")},
        }
        for (before, after), expected in cases.items():
            with self.subTest(before=before, after=after):
                with Project({"src/__init__.py": "", "src/splitting.py": splitting,
                              "train.py": train.format(before=before, after=after)}) as project:
                    self.assertEqual(project.findings("train.py"), expected)
                    # A configured helper is still honoured first.
                    self.assertEqual(
                        project.findings("train.py", ["src.splitting.group_split"]), expected
                    )

    def test_suppression_in_imported_module(self):
        suppressed = FEATURES.replace(
            "return scaler.fit_transform(df)", "return scaler.fit_transform(df)  # pipeguard: ignore[PG001]"
        )
        with Project({"features.py": suppressed, "train.py": code(SPLIT, """\
            from features import prepare
            X_train, X_test = split(prepare(raw))
        """)}) as project:
            self.assertEqual(project.findings("train.py"), set())

    def test_module_level_state_in_imported_module(self):
        with Project({"features.py": """\
            from sklearn.preprocessing import StandardScaler
            SCALER = StandardScaler()
            def fit_features(df):
                return SCALER.fit_transform(df)
        """, "train.py": code(SPLIT, """\
            from features import fit_features
            a, b = split(fit_features(data))
        """)}) as project:
            self.assertEqual(project.findings("train.py"), {("features.py", 4, "PG001")})

    def test_unresolved_circular_and_broken_imports(self):
        with Project({
            "a.py": "from b import helper_b\ndef helper_a(x):\n    return helper_b(x)\n",
            "b.py": "from a import helper_a\ndef helper_b(x):\n    return helper_a(x)\n",
            "broken.py": "def prepare(:\n",
            "train.py": code(SPLIT, """\
                from a import helper_a
                from broken import prepare
                from missing import other
                a, b = split(helper_a(prepare(other(raw))))
            """),
        }) as project:
            self.assertEqual(project.findings("train.py"), set())

    def test_imported_module_code_is_not_reported_on_its_own(self):
        # Leakage in an imported module's top-level code belongs to that file's scan.
        with Project({"other.py": code(SPLIT, """\
            from sklearn.preprocessing import StandardScaler
            X = StandardScaler().fit_transform(X)
            a, b = split(X)
            def helper(x):
                return x
        """), "train.py": "from other import helper\nhelper(1)\n"}) as project:
            self.assertEqual(project.findings("train.py"), set())
            self.assertEqual(project.findings("other.py"), {("other.py", 3, "PG001")})


if __name__ == "__main__":
    unittest.main()
