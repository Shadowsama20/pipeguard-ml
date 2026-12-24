"""Statistics and calibration before cross-validation (PG004), and unused fits (PG001)."""

from pathlib import Path
from tempfile import TemporaryDirectory
import textwrap
import unittest

from pipeguard.cli import scan


HEADER = """\
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.calibration import CalibratedClassifierCV
"""
LINES = HEADER.count("\n")


def findings(source, index_splits=()):
    """Findings of a snippet, with line numbers counted from the line after HEADER."""
    with TemporaryDirectory() as directory:
        path = Path(directory) / "training.py"
        path.write_text(HEADER + textwrap.dedent(source), encoding="utf-8")
        diagnostics, errors = scan(path, index_splits)
    if errors:
        raise AssertionError(errors)
    return {(d.line - LINES, d.code) for d in diagnostics}


class StatisticsBeforeCrossValidationTests(unittest.TestCase):
    def check(self, source, *expected):
        self.assertEqual(findings(source), set(expected))

    def test_imputation_and_standardization(self):
        self.check("""\
            X = df.fillna(df.median())
            cross_val_score(model, X, y)
        """, (1, "PG004"))
        self.check("""\
            mu = df.mean()
            sigma = df.std()
            X = (df - mu) / sigma
            cross_val_score(model, X, y)
        """, (1, "PG004"), (2, "PG004"))

    def test_training_partition(self):
        self.check("""\
            a, b = train_test_split(df)
            med = a.median()
            a = a.fillna(med)
            b = b.fillna(med)
            GridSearchCV(model, grid).fit(a, y)
        """, (2, "PG004"))

    def test_in_place_and_column_changes(self):
        self.check("""\
            df.fillna(df.median(), inplace=True)
            cross_val_score(model, df, y)
        """, (1, "PG004"))
        self.check("""\
            df["age"] = df["age"].fillna(df["age"].mean())
            df["fare"].fillna(df["fare"].mean(), inplace=True)
            cross_val_score(model, df[["age", "fare"]], df["y"])
        """, (1, "PG004"), (2, "PG004"))

    def test_row_level_aggregates(self):
        self.check("""\
            X = df.groupby("city")[["a", "b"]].transform("mean")
            cross_val_score(model, X, y)
        """, (1, "PG004"))
        self.check("""\
            df["bin"] = pd.qcut(df["fare"], 4)
            cross_val_score(model, df, y)
        """, (1, "PG004"))
        self.check("""\
            df["m"] = df["city"].map(df.groupby("city")["price"].mean())
            cross_val_score(model, df, y)
        """, (1, "PG004"))

    def test_statistic_in_helper(self):
        self.check("""\
            def prepare(frame):
                return frame.fillna(frame.mean())
            cross_val_score(model, prepare(df), y)
        """, (2, "PG004"))

    def test_split_and_cross_validation_are_both_reported(self):
        self.check("""\
            X = df.fillna(df.median())
            a, b, ya, yb = train_test_split(X, y)
            cross_val_score(model, X, y)
        """, (1, "PG003"), (1, "PG004"))

    def test_statistics_that_do_not_reach_the_features(self):
        self.check("""\
            med = df.median()
            print(df.mean())
            cross_val_score(model, df, y)
        """)
        self.check("""\
            X = df.sub(df.mean(axis=1), axis=0)
            cross_val_score(model, X, y)
        """)
        self.check("""\
            y = y > y.median()
            cross_val_score(model, X, y)
        """)

    def test_statistics_only_in_the_target_column(self):
        target = 'df["high"] = df["price"] > df["price"].median()\n'
        for features in ('X = df.drop("high", axis=1)', 'X = df.drop(columns=["high"])',
                         'X = df[["a", "b"]]', 'cols = ["a", "b"]\nX = df[cols]',
                         'X = df.loc[:, ["a", "b"]]',
                         'df.drop(columns="high", inplace=True)\nX = df',
                         'del df["high"]\nX = df', 'y = df.pop("high")\nX = df'):
            with self.subTest(features=features):
                self.assertEqual(
                    findings(f"{target}{features}\ncross_val_score(model, X, y)\n"), set())
        self.assertEqual(findings(
            f'{target}X = df[["a", "high"]]\ncross_val_score(model, X, y)\n'), {(1, "PG004")})

    def test_dropped_source_column_of_a_kept_feature(self):
        self.check("""\
            df["age"] = df["age"].fillna(df["age"].mean())
            df["old"] = df["age"] > 60
            X = df.drop(columns=["age"])
            cross_val_score(model, X, y)
        """, (1, "PG004"))

    def test_unrelated_reference_data(self):
        self.check("""\
            med = reference.median()
            X = df.fillna(med)
            cross_val_score(model, X, y)
        """)
        self.check("""\
            reference = pd.read_csv(folder + "reference.csv")
            df = pd.read_csv(folder + "rows.csv")
            cross_val_score(model, df.fillna(reference.median()), y)
        """)

    def test_one_row_per_entity(self):
        # Each row summarizes one customer, so no row holds a statistic of another.
        self.check("""\
            X = df.groupby("customer").mean()
            cross_val_score(model, X, y)
        """)
        self.check("""\
            for name in names:
                part = df[df["name"] == name]
                table = table.append({"name": name, "spread": part["x"].std()}, ignore_index=True)
            cross_val_score(model, table, y)
        """)
        self.check("""\
            X = df.groupby("customer").mean()
            X = X.fillna(X.median())
            cross_val_score(model, X, y)
        """, (2, "PG004"))


class CalibrationTests(unittest.TestCase):
    def check(self, source, *expected):
        self.assertEqual(findings(source), set(expected))

    def test_calibration_is_cross_validation(self):
        self.check("""\
            X = StandardScaler().fit_transform(X)
            CalibratedClassifierCV(model, cv=5).fit(X, y)
        """, (1, "PG004"))
        self.check("""\
            Z = df.fillna(df.median())
            calibrated = CalibratedClassifierCV(estimator=model)
            calibrated.fit(X=Z, y=y)
        """, (1, "PG004"))

    def test_fitted_estimators_are_not_cross_validated(self):
        for call in ('CalibratedClassifierCV(model, cv="prefit")',
                     'CalibratedClassifierCV(model, "sigmoid", "prefit")',
                     'CalibratedClassifierCV(FrozenEstimator(model))'):
            with self.subTest(call=call):
                self.assertEqual(findings(
                    "from sklearn.frozen import FrozenEstimator\n"
                    "X = StandardScaler().fit_transform(X)\n"
                    f"{call}.fit(X, y)\n"), set())

    def test_pipeline_inside_calibration(self):
        self.check("""\
            from sklearn.pipeline import make_pipeline
            CalibratedClassifierCV(make_pipeline(StandardScaler(), model), cv=3).fit(X, y)
        """)

    def test_calibrated_model_is_still_evaluated(self):
        self.check("""\
            a, b, ya, yb = train_test_split(X, y)
            for c in [0.1, 1, 10]:
                calibrated = CalibratedClassifierCV(Model(c), cv=3)
                calibrated.fit(a, ya)
                print(calibrated.score(b, yb))
        """, (5, "PG006"))


class UnusedFitTests(unittest.TestCase):
    def check(self, source, *expected, index_splits=()):
        self.assertEqual(findings(source, index_splits), set(expected))

    def test_state_never_used(self):
        self.check("""\
            s = StandardScaler().fit(X)
            a, b = train_test_split(X)
        """)
        self.check("""\
            s = StandardScaler()
            unused = s.fit_transform(X)
            a, b = train_test_split(X)
            model.fit(a, y)
        """)
        self.check("""\
            s = StandardScaler()
            print(s.fit(X))
            a, b = train_test_split(X)
        """)

    def test_helper_that_discards_its_fit(self):
        self.check("""\
            def prepare(rows):
                s = StandardScaler().fit(rows)
                return rows
            a, b = train_test_split(prepare(X))
        """)

    def test_refitted_before_use(self):
        self.check("""\
            s = StandardScaler().fit(X)
            a, b = train_test_split(X)
            a = s.fit_transform(a)
            b = s.transform(b)
        """)
        self.check("""\
            from project import holdout
            s = StandardScaler().fit(X)
            i, j = holdout(X)
            s.fit(X.iloc[i])
            Z = s.transform(X.iloc[j])
        """, index_splits=["project.holdout"])

    def test_state_used_after_the_split(self):
        for use in ("s.transform(b)", "s.transform(a)", "Pipeline([('s', s)]).predict(b)",
                    "make_pipeline(s, model).predict(b)", "joblib.dump(s, path)", "s.mean_",
                    "b.apply(lambda row: s.transform(row))"):
            with self.subTest(use=use):
                self.check(f"""\
                    from sklearn.pipeline import Pipeline, make_pipeline
                    s = StandardScaler().fit(X)
                    a, b = train_test_split(X)
                    result = {use}
                """, (2, "PG001"))

    def test_used_before_refit_or_accumulated(self):
        self.check("""\
            s = StandardScaler().fit(X)
            a, b = train_test_split(X)
            b = s.transform(b)
            s.fit(a)
        """, (1, "PG001"))
        self.check("""\
            s = StandardScaler().fit(X)
            a, b = train_test_split(X)
            s.partial_fit(a)
            b = s.transform(b)
        """, (1, "PG001"))

    def test_transformed_rows_used_with_split_indices(self):
        self.check("""\
            from project import holdout
            s = StandardScaler()
            Z = s.fit_transform(X)
            i, j = holdout(X, y)
            model.fit(Z[i], y[i])
        """, (3, "PG001"), index_splits=["project.holdout"])

    def test_estimator_returned_by_a_helper(self):
        helper = """\
def fitted(rows):
    s = StandardScaler()
    return s.fit(rows)
s = fitted(X)
a, b = train_test_split(X)
"""
        self.assertEqual(findings(helper), set())
        self.assertEqual(findings(helper + "s.transform(b)\n"), {(3, "PG001")})

    def test_returned_to_unknown_code(self):
        self.check("""\
            def prepare(X):
                s = StandardScaler().fit(X)
                a, b = train_test_split(X)
                return a, b, s
        """, (2, "PG001"))

    def test_target_encoder_used_later(self):
        # The encoder saw only the target, however it is used after the split.
        self.check("""\
            from sklearn.preprocessing import LabelEncoder
            encoder = LabelEncoder()
            y = encoder.fit_transform(y)
            a, b, ya, yb = train_test_split(X, y)
            print(encoder.inverse_transform(model.predict(b)))
        """)


if __name__ == "__main__":
    unittest.main()
