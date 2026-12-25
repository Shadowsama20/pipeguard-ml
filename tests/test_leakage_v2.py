"""Overlap (PG005), multi-test (PG006), preprocessing gaps, and suppression."""

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import textwrap
import unittest

from pipeguard.cli import main, scan


SPLIT = "from sklearn.model_selection import train_test_split as split\n"


def code(source):
    """Dedent an indented test snippet, keeping the unindented SPLIT import first."""
    if source.startswith(SPLIT):
        return SPLIT + textwrap.dedent(source[len(SPLIT):])
    return textwrap.dedent(source)


def findings(source, name="training.py"):
    with TemporaryDirectory() as directory:
        path = Path(directory) / name
        path.write_text(code(source), encoding="utf-8")
        diagnostics, errors = scan(path)
    if errors:
        raise AssertionError(errors)
    return {(d.line, d.code) for d in diagnostics}


class OverlapTests(unittest.TestCase):
    def test_oversampling_before_split(self):
        self.assertEqual(findings(SPLIT + """\
            from imblearn.over_sampling import SMOTE
            X, y = SMOTE().fit_resample(X, y)
            X_train, X_test, y_train, y_test = split(X, y)
        """), {(3, "PG005")})

    def test_oversampling_before_cross_validation(self):
        self.assertEqual(findings("""\
            from imblearn.over_sampling import SMOTE
            from sklearn.model_selection import cross_val_score
            X, y = SMOTE().fit_resample(X, y)
            scores = cross_val_score(model, X, y)
        """), {(3, "PG005")})

    def test_undersampling_and_training_only_oversampling_are_clean(self):
        self.assertEqual(findings(SPLIT + """\
            from imblearn.over_sampling import SMOTE
            from imblearn.under_sampling import RandomUnderSampler
            X, y = RandomUnderSampler().fit_resample(X, y)
            X_train, X_test, y_train, y_test = split(X, y)
            X_train, y_train = SMOTE().fit_resample(X_train, y_train)
        """), set())

    def test_sampling_with_replacement(self):
        self.assertEqual(findings(SPLIT + """\
            from sklearn.utils import resample
            boot = resample(df)
            kept = resample(other, replace=False)
            doubled = frame.sample(frac=2, replace=True)
            half = rest.sample(frac=0.5)
            boot_train, boot_test = split(boot)
            kept_train, kept_test = split(kept)
            doubled_train, doubled_test = split(doubled)
            half_train, half_test = split(half)
        """), {(3, "PG005"), (5, "PG005")})

    def test_model_trained_on_test_or_monitored_with_it(self):
        self.assertEqual(findings(SPLIT + """\
            X_train, X_test, y_train, y_test = split(X, y)
            model.fit(X_test, y_test)
            net.fit(X_train, y_train, eval_set=[(X_test, y_test)])
        """), {(3, "PG005"), (4, "PG005")})

    def test_model_trained_before_split_then_evaluated(self):
        self.assertEqual(findings(SPLIT + """\
            model.fit(X, y)
            X_train, X_test, y_train, y_test = split(X, y)
            print(model.score(X_test, y_test))
        """), {(4, "PG005")})

    def test_nested_split_with_shared_metadata_is_clean(self):
        # Found in a public textbook notebook: the CSV header comes from the
        # unsplit dataset, and the model trains on a part of a nested split.
        self.assertEqual(findings(SPLIT + """\
            import numpy as np
            X_full, X_test, y_full, y_test = split(data.data, data.target)
            X_train, X_valid, y_train, y_valid = split(X_full, y_full)
            header = ",".join(data.feature_names)
            train_files = save(np.c_[X_train, y_train], header)
            test_files = save(np.c_[X_test, y_test], header)
            model.fit(read(train_files))
            predictions = model.predict(read(test_files))
        """), set())

    def test_hand_written_two_fold_cross_validation_is_clean(self):
        self.assertEqual(findings(SPLIT + """\
            from sklearn.metrics import accuracy_score
            X1, X2, y1, y2 = split(X, y, train_size=0.5)
            y2_model = model.fit(X1, y1).predict(X2)
            y1_model = model.fit(X2, y2).predict(X1)
            accuracy_score(y1, y1_model), accuracy_score(y2, y2_model)
        """), set())


class PreprocessingGapTests(unittest.TestCase):
    def test_text_vectorizers(self):
        self.assertEqual(findings(SPLIT + """\
            from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
            from sklearn.model_selection import cross_val_score
            X = TfidfVectorizer().fit_transform(texts)
            X_train, X_test = split(X)
            Z = TfidfVectorizer().fit_transform(reviews)
            cross_val_score(model, Z, labels)
            H = HashingVectorizer().fit_transform(posts)
            H_train, H_test = split(H)
        """), {(4, "PG001"), (6, "PG004")})

    def test_named_group_aggregation_before_split(self):
        self.assertEqual(findings(SPLIT + """\
            df["avg"] = df.groupby("city")["price"].transform("mean")
            df["rank"] = df.groupby("city")["price"].rank()
            train, test = split(df)
        """), {(2, "PG003")})

    def test_statistic_over_train_and_test_files(self):
        self.assertEqual(findings("""\
            import pandas as pd
            train = pd.read_csv("input/train.csv")
            test = pd.read_csv("input/test.csv")
            full = pd.concat([train, test])
            full = full.fillna(full.mean())
            X = full[:len(train)]
            model.fit(X, y)
        """), {(5, "PG003")})

    def test_dummy_encoding_over_train_and_test_files(self):
        # get_dummies creates a column for every category in the rows, test rows included.
        self.assertEqual(findings("""\
            import pandas as pd
            train = pd.read_csv("train.csv")
            test = pd.read_csv("test.csv")
            full = pd.get_dummies(pd.concat([train, test]))
            X = full[:len(train)]
            model.fit(X, y)
        """), {(4, "PG002")})

    def test_literal_mapping_over_train_and_test_files_is_clean(self):
        self.assertEqual(findings("""\
            import pandas as pd
            full = pd.concat([pd.read_csv("train.csv"), pd.read_csv("test.csv")])
            full["Sex"] = full["Sex"].map({"male": 0, "female": 1})
            X = full[:891]
            model.fit(X, y)
        """), set())

    def test_scaler_fitted_on_train_and_test_files(self):
        self.assertEqual(findings("""\
            import pandas as pd
            from sklearn.preprocessing import StandardScaler
            full = pd.concat([pd.read_csv("train.csv"), pd.read_csv("test.csv")])
            StandardScaler().fit(full)
        """), {(4, "PG002")})


class MultiTestTests(unittest.TestCase):
    def test_comparing_models_on_test(self):
        self.assertEqual(findings(SPLIT + """\
            X_train, X_test, y_train, y_test = split(X, y)
            lr.fit(X_train, y_train)
            rf.fit(X_train, y_train)
            print(lr.score(X_test, y_test))
            print(rf.score(X_test, y_test))
        """), {(6, "PG006")})

    def test_selection_loop_with_metric(self):
        self.assertEqual(findings(SPLIT + """\
            from sklearn.metrics import f1_score
            X_train, X_test, y_train, y_test = split(X, y)
            for depth in depths:
                model = Tree(max_depth=depth).fit(X_train, y_train)
                print(f1_score(y_test, model.predict(X_test)))
        """), {(6, "PG006")})

    def test_one_model_many_metrics_is_clean(self):
        self.assertEqual(findings(SPLIT + """\
            from sklearn.metrics import accuracy_score, f1_score
            X_train, X_test, y_train, y_test = split(X, y)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            print(accuracy_score(y_test, y_pred), f1_score(y_test, y_pred))
        """), set())

    def test_predictions_without_a_metric_are_not_evaluations(self):
        self.assertEqual(findings(SPLIT + """\
            X_train, X_test, y_train, y_test = split(X, y)
            first.fit(X_train, y_train)
            first.predict(X_test[:3])
            second.fit(X_train, y_train)
            second.predict(X_test)
        """), set())

    def test_separate_single_model_test_set_suppresses_report(self):
        # Yang et al.: report only when no held-out set is used as a test set once.
        self.assertEqual(findings(SPLIT + """\
            X_rest, X_test, y_rest, y_test = split(X, y)
            X_train, X_valid, y_train, y_valid = split(X_rest, y_rest)
            lr.fit(X_train, y_train)
            rf.fit(X_train, y_train)
            print(lr.score(X_valid, y_valid), rf.score(X_valid, y_valid))
            print(rf.score(X_test, y_test))
        """), set())


class SuppressionTests(unittest.TestCase):
    COMPARISON = SPLIT + """\
        X_train, X_test, y_train, y_test = split(X, y)
        lr.fit(X_train, y_train)
        rf.fit(X_train, y_train)
        print(lr.score(X_test, y_test))
        print(rf.score(X_test, y_test)){comment}
    """

    def test_inline_comments(self):
        for comment, expected in (
            ("  # pipeguard: ignore[PG006]", set()),
            ("  # pipeguard: ignore", set()),
            ("  # pipeguard: ignore[PG001, PG002]", {(6, "PG006")}),
            ("  # see 'pipeguard: ignore'", {(6, "PG006")}),
        ):
            with self.subTest(comment=comment):
                self.assertEqual(findings(self.COMPARISON.format(comment=comment)), expected)

    def test_comment_like_string_does_not_suppress(self):
        source = code(self.COMPARISON.format(comment="")) + 'note = "# pipeguard: ignore"\n'
        self.assertEqual(findings(source), {(6, "PG006")})

    def run_main(self, source, *options):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "training.py"
            path.write_text(code(source), encoding="utf-8")
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                try:
                    status = main([*options, str(path)])
                except SystemExit as error:
                    status = error.code
        return status, stdout.getvalue(), stderr.getvalue()

    def test_ignore_option(self):
        source = self.COMPARISON.format(comment="")
        self.assertEqual(self.run_main(source, "--ignore", "pg006")[:2], (0, ""))
        status, output, _ = self.run_main(source, "--ignore", "PG001")
        self.assertEqual(status, 1)
        self.assertIn("PG006", output)
        self.assertEqual(self.run_main(source, "--ignore", "PG6")[0], 2)


class NumpyStatisticTests(unittest.TestCase):
    def codes(self, expression):
        return {code for _, code in findings(
            "import numpy as np\nfrom sklearn.model_selection import train_test_split\n"
            f"X = {expression}\ntrain, test = train_test_split(X)\n")}

    def test_statistics_over_all_rows(self):
        for expression in ("(X - np.mean(X, axis=0)) / np.std(X, axis=0)",
                           "X.fillna(np.nanmedian(X))", "np.where(X > np.percentile(X, 99), 0, X)"):
            with self.subTest(expression):
                self.assertEqual(self.codes(expression), {"PG003"})

    def test_values_within_a_row_or_a_literal_are_clean(self):
        for expression in ("X / np.max(X, axis=1)", "X / np.mean(X, 1)", "X / np.max([1, 255])",
                           "X / np.percentile(X, 50, 1)"):
            with self.subTest(expression):
                self.assertEqual(self.codes(expression), set())

    def test_axes_within_one_image_or_series_are_clean(self):
        for expression in ("X - X.mean(axis=(1, 2), keepdims=True)", "X / X.max(axis=-1)",
                           "X / np.std(X, axis=(-2, -1), keepdims=True)", "X / X.std(axis=2)",
                           "X - X.mean(dim=1)"):
            with self.subTest(expression):
                self.assertEqual(self.codes(expression), set())
        for expression in ("X - X.mean(axis=(0, 1))", "X - np.mean(X, axis=(0, 2))",
                           "X - X.mean(axis=-2)", "X / X.max(axis=0)"):
            with self.subTest(expression):
                self.assertEqual(self.codes(expression), {"PG003"})


class SplitInLoopTests(unittest.TestCase):
    MODEL = "    model = Ridge(a).fit(X_train, y_train)\n    print(model.score(X_test, y_test))\n"
    PARTS = "    X_train, X_test, y_train, y_test = "

    def codes(self, source):
        return {code for _, code in findings(SPLIT + source)}

    def test_new_held_out_rows_in_each_round(self):
        for loop in ("for city in cities:\n    part = df[df.city == city]\n"
                     f"{self.PARTS}split(part[cols], part.y)\n",
                     f"for seed in range(5):\n{self.PARTS}split(X, y, random_state=seed)\n"):
            with self.subTest(loop):
                self.assertEqual(self.codes(loop + self.MODEL), set())

    def test_repeated_use_of_the_same_rows(self):
        seeded = f"for a in alphas:\n{self.PARTS}split(X, y, random_state=0)\n"
        varying = f"for seed in range(5):\n{self.PARTS}split(X, y, random_state=seed)\n"
        inner = "    for a in alphas:\n" + textwrap.indent(self.MODEL, "    ")
        for source in (seeded + self.MODEL, varying + inner,
                       varying + "for a in alphas:\n" + self.MODEL):
            with self.subTest(source):
                self.assertEqual(self.codes(source), {"PG006"})


class RecordStatisticTests(unittest.TestCase):
    """A statistic of one image, signal or list describes one row of the data built from it."""

    HEAD = ("import cv2\nimport numpy as np\nimport pandas as pd\n"
            "from sklearn.model_selection import cross_val_score, train_test_split\n"
            "def features(image):\n    return [np.mean(image), image.std()]\n"
            "def standardize(column):\n    return (column - column.mean()) / column.std()\n")

    def codes(self, source):
        return {code for _, code in findings(
            self.HEAD + textwrap.dedent(source) + "train, test = train_test_split(X)\n")}

    def test_records(self):
        for source in (
            "X = np.array([features(cv2.imread(path)) for path in paths])\n",
            "X = np.array([[np.mean(s), s.max()] for s in signals])\n",
            "X = np.stack([standardize(image) for image in images])\n",
            "X = pd.DataFrame({'m': np.mean(row)} for row in df.values)\n",
            "X = np.zeros((len(paths), 2))\n"
            "for i, path in enumerate(paths):\n    X[i] = features(cv2.imread(path))\n",
            "X['m'] = X['scores'].apply(lambda s: np.mean(s))\n",
            "F = np.zeros(len(X))\nfor i in range(len(X)):\n    F[i] = np.mean(X[i, :])\nX = F\n",
            "X = np.array([X.iloc[i].max() for i in range(len(X))])\n",
        ):
            with self.subTest(source):
                self.assertEqual(self.codes(source), set())
        self.assertEqual(findings(self.HEAD + "X = np.array([features(s) for s in signals])\n"
                                  "print(cross_val_score(model, X, y))\n"), set())

    def test_columns_frames_and_groups(self):
        for source in (
            "X = pd.concat([standardize(X[c]) for c in X.columns], axis=1)\n",
            "X = X.fillna({c: X[c].median() for c in numeric})\n",
            "for c in numeric:\n    X[c] = standardize(X[c])\n",
            "for name, column in X.items():\n    X[name] = column.fillna(column.mean())\n",
            "X = np.array([standardize(c) for c in X.T]).T\n",
            "for c in cities:\n    X[c] = X.groupby(c)['y'].transform('mean')\n",
            "X = pd.concat([f.fillna(f.mean()) for f in frames])\n",
            "for f in (X, other):\n    X['a'] = f['a'].fillna(f['a'].mean())\n",
            "X['m'] = X.groupby('city')['price'].apply(lambda s: s / s.mean())\n",
            "X = X.apply(lambda c: c.fillna(c.mean()))\n",
            "for i in range(len(names)):\n    X[names[i]] = standardize(X[names[i]])\n",
            "for i in range(X.shape[1]):\n    X[:, i] = standardize(X[:, i])\n",
        ):
            with self.subTest(source):
                self.assertEqual(self.codes(source), {"PG003"})


class NotebookTests(unittest.TestCase):
    def test_non_python_notebooks_are_skipped(self):
        notebook = json.dumps({
            "metadata": {"kernelspec": {"language": "R", "name": "ir"}},
            "cells": [{"cell_type": "code", "source": "library(tidymodels)\nx <- 1"}],
        })
        self.assertEqual(findings(notebook, "lesson.ipynb"), set())

    def test_invalid_escape_warning_is_not_printed(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(findings('pattern = "\\s+"\n'), set())
        self.assertEqual(stderr.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
