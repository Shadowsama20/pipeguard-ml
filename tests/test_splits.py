"""Splits written by hand: slices, sample and drop, masks, index arrays, fold loops."""

import textwrap
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pipeguard.cli import scan


PRELUDE = """\
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold, StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
df = pd.read_csv("data.csv")
"""
FIRST = PRELUDE.count("\n")


class SplitCase(unittest.TestCase):
    def check(self, source, *expected):
        """Compare (line, code) findings; line 1 is the first line after the imports."""
        with TemporaryDirectory() as folder:
            path = Path(folder) / "train.py"
            path.write_text(PRELUDE + textwrap.dedent(source))
            diagnostics, errors = scan(path)
        self.assertEqual(errors, [])
        self.assertEqual(sorted((d.line - FIRST, d.code) for d in diagnostics), sorted(expected))


class SliceTests(SplitCase):
    def test_scaler_before_slices(self):
        self.check("""\
            X = StandardScaler().fit_transform(df[cols])
            y = df["y"]
            n = int(len(X) * 0.8)
            X_train, X_test = X[:n], X[n:]
            y_train, y_test = y[:n], y[n:]
            model.fit(X_train, y_train)
            print(model.score(X_test, y_test))
        """, (1, "PG001"))

    def test_statistic_before_iloc_slices(self):
        self.check("""\
            df["a"] = df["a"].fillna(df["a"].mean())
            train, test = df.iloc[:-100], df.iloc[-100:]
            model.fit(train[cols], train["y"])
            print(accuracy_score(test["y"], model.predict(test[cols])))
        """, (1, "PG003"))

    def test_columns_selected_with_the_rows(self):
        self.check("""\
            data = StandardScaler().fit_transform(df)
            model.fit(data[:800, :-1], data[:800, -1])
            print(model.score(data[800:, :-1], data[800:, -1]))
        """, (1, "PG001"))

    def test_scaler_fitted_on_test_slice(self):
        self.check("""\
            train, test = df[:800], df[800:]
            scaler = StandardScaler()
            X_train = scaler.fit_transform(train[cols])
            X_test = scaler.fit_transform(test[cols])
            model.fit(X_train, train["y"])
            print(model.score(X_test, test["y"]))
        """, (4, "PG002"))

    def test_several_models_on_one_test_slice(self):
        self.check("""\
            X_train, X_test = X[:800], X[800:]
            y_train, y_test = y[:800], y[800:]
            first.fit(X_train, y_train)
            second.fit(X_train, y_train)
            print(first.score(X_test, y_test))
            print(accuracy_score(y_test, second.predict(X_test)))
        """, (6, "PG006"))

    def test_first_rows_held_out(self):
        self.check("""\
            order = np.random.permutation(len(df))
            test_index, train_index = order[:200], order[200:]
            scaler = StandardScaler().fit(X[test_index])
            model.fit(X[train_index], y[train_index])
            print(model.score(X[test_index], y[test_index]))
        """, (3, "PG002"))

    def test_leak_free_slices(self):
        self.check("""\
            train, test = df[:800], df[800:]
            scaler = StandardScaler().fit(train[cols])
            model.fit(scaler.transform(train[cols]), train["y"])
            print(model.score(scaler.transform(test[cols]), test["y"]))
        """)

    def test_training_statistics_applied_to_all_rows(self):
        self.check("""\
            mean = X[:800].mean(axis=0)
            X = (X - mean) / X[:800].std(axis=0)
            model.fit(X[:800], y[:800])
            print(model.score(X[800:], y[800:]))
        """)

    def test_validation_and_test_slices(self):
        self.check("""\
            train, valid, test = df[:600], df[600:800], df[800:]
            for model in models:
                model.fit(train[cols], train["y"], eval_set=[(valid[cols], valid["y"])])
                print(model.score(valid[cols], valid["y"]))
            print(best.score(test[cols], test["y"]))
        """)

    def test_monitoring_slice_is_validation(self):
        self.check("""\
            X_val, X_part = X_train[:1000], X_train[1000:]
            y_val, y_part = y_train[:1000], y_train[1000:]
            model.fit(X_part, y_part, validation_data=(X_val, y_val))
            print(model.score(X_val, y_val))
        """)

    def test_validation_part_trains_a_second_model(self):
        self.check("""\
            train, valid, test = df[:600], df[600:800], df[800:]
            model.fit(train[cols], train["y"])
            print(model.score(valid[cols], valid["y"]))
            blender.fit(model.predict(valid[cols]), valid["y"])
            print(blender.score(model.predict(test[cols]), test["y"]))
        """)

    def test_smaller_training_slice(self):
        self.check("""\
            quick.fit(X[:100], y[:100])
            model.fit(X[:800], y[:800])
            print(model.score(X[800:], y[800:]))
            print(quick.predict(X[800:]))
        """)

    def test_walk_forward_is_not_multi_test(self):
        self.check("""\
            for end in range(100, 1000, 100):
                model.fit(X[:end], y[:end])
                print(model.score(X[end:], y[end:]))
        """)

    def test_encoded_target(self):
        self.check("""\
            y = LabelEncoder().fit_transform(df["y"])
            X = df[cols]
            model.fit(X[:800], y[:800])
            print(model.score(X[800:], y[800:]))
        """)

    def test_slices_inside_function(self):
        self.check("""\
            def evaluate(X, y):
                n = len(X) - 100
                model.fit(X[:n], y[:n])
                return model.score(X[n:], y[n:])
            X = StandardScaler().fit_transform(df[cols])
            evaluate(X, df["y"])
        """, (5, "PG001"))


class NotASplitTests(SplitCase):
    def test_display_slice(self):
        self.check("""\
            X = StandardScaler().fit_transform(df)
            print(X[:5])
            model.fit(X, y)
        """)

    def test_unscored_slices(self):
        self.check("""\
            X = StandardScaler().fit_transform(df)
            head, tail = X[:5], X[5:]
            model.fit(head)
            print(tail)
        """)

    def test_submission_rows(self):
        self.check("""\
            X = StandardScaler().fit_transform(df)
            model.fit(X[:891], y)
            submission["y"] = model.predict(X[891:])
        """)

    def test_different_cuts(self):
        self.check("""\
            X = StandardScaler().fit_transform(df)
            model.fit(X[:800], y1)
            print(model.score(X[10:], y2))
        """)

    def test_column_slices(self):
        self.check("""\
            data = StandardScaler().fit_transform(df)
            model.fit(data[:, :4], data[:, 4:])
            print(model.score(data[:, :4], data[:, 4:]))
        """, (3, "PG007"))  # scored on its own rows; the columns are not a split

    def test_two_models_for_two_masks(self):
        self.check("""\
            df["a"] = df["a"].fillna(df["a"].mean())
            men, women = df[male], df[~male]
            first.fit(men[cols], men["y"])
            print(first.score(men[cols], men["y"]))
            second.fit(women[cols], women["y"])
            print(second.score(women[cols], women["y"]))
        """, (4, "PG007"), (6, "PG007"))

    def test_sample_of_other_data(self):
        self.check("""\
            df["a"] = df["a"].fillna(df["a"].mean())
            surplus = df[df["y"] == 0].sample(frac=0.5)
            df = df.drop(surplus.index)
            model.fit(df[cols], df["y"])
        """)


class SampleAndMaskTests(SplitCase):
    def test_sample_and_drop(self):
        self.check("""\
            df["a"] = df["a"].fillna(df["a"].median())
            train = df.sample(frac=0.8, random_state=0)
            test = df.drop(train.index)
        """, (1, "PG003"))

    def test_sampled_test_rows(self):
        self.check("""\
            test = df.sample(frac=0.2)
            train = df.drop(test.index)
            StandardScaler().fit(train[cols])
            StandardScaler().fit(test[cols])
        """, (4, "PG002"))

    def test_rows_not_in_the_sample(self):
        self.check("""\
            df[cols] = StandardScaler().fit_transform(df[cols])
            train = df.sample(frac=0.8)
            test = df[~df.index.isin(train.index)]
        """, (1, "PG001"))

    def test_mask_and_its_negation(self):
        self.check("""\
            X = StandardScaler().fit_transform(df[cols])
            mask = np.random.rand(len(df)) < 0.8
            model.fit(X[mask], y[mask])
            print(model.score(X[~mask], y[~mask]))
        """, (1, "PG001"))

    def test_opposite_comparisons(self):
        self.check("""\
            df["a"] = df["a"].fillna(df["a"].mean())
            train, test = df[df["year"] < 2015], df.loc[df["year"] >= 2015]
            model.fit(train[cols], train["y"])
            print(model.score(test[cols], test["y"]))
        """, (1, "PG003"))


class IndexArrayTests(SplitCase):
    def test_split_positions(self):
        self.check("""\
            X = StandardScaler().fit_transform(df[cols])
            train, test = train_test_split(np.arange(len(df)))
            X_train, X_test = X[train], X[test]
        """, (1, "PG001"))

    def test_split_range_with_iloc(self):
        self.check("""\
            train, test = train_test_split(range(len(df)))
            StandardScaler().fit(df.iloc[train])
            StandardScaler().fit(df.iloc[test, 2:])
        """, (3, "PG002"))

    def test_training_mean_fills_every_row(self):
        self.check("""\
            train, test = train_test_split(range(len(df)))
            df = df.fillna(df.iloc[train].mean())
            X_train, X_test = df.iloc[train], df.iloc[test]
        """)

    def test_columns_of_the_training_part(self):
        self.check("""\
            df = pd.get_dummies(df)
            train, test = train_test_split(other)
            print(df[train.columns])
        """)


class FoldLoopTests(SplitCase):
    def test_learning_before_the_loop(self):
        self.check("""\
            df["a"] = df["a"].fillna(df["a"].mean())
            X = StandardScaler().fit_transform(df[cols])
            for train, test in KFold(5).split(X):
                model.fit(X[train], y[train])
                print(model.score(X[test], y[test]))
        """, (1, "PG004"), (2, "PG004"))

    def test_enumerated_stored_folds(self):
        self.check("""\
            X = StandardScaler().fit_transform(df[cols])
            folds = list(KFold(n_splits=5).split(df))
            for fold, (train, test) in enumerate(folds):
                model.fit(X[train], y[train])
        """, (1, "PG004"))

    def test_scaler_fitted_on_the_held_out_fold(self):
        self.check("""\
            for train, test in KFold(5).split(df):
                scaler = StandardScaler()
                model.fit(scaler.fit_transform(df.iloc[train]), y.iloc[train])
                print(model.score(scaler.fit_transform(df.iloc[test]), y.iloc[test]))
        """, (4, "PG002"))

    def test_leak_free_loop(self):
        self.check("""\
            y = LabelEncoder().fit_transform(df["y"])
            for train, test in KFold(5).split(df, y):
                scaler = StandardScaler().fit(df.iloc[train])
                for model in models:
                    model.fit(scaler.transform(df.iloc[train]), y[train])
                    print(model.score(scaler.transform(df.iloc[test]), y[test]))
        """)

    def test_unused_learned_data(self):
        self.check("""\
            scaled = StandardScaler().fit_transform(df[cols])
            plot(scaled)
            for train, test in KFold(5).split(df):
                model.fit(df.iloc[train][cols], y[train])
        """)

    def test_single_shuffle_split_is_a_holdout(self):
        self.check("""\
            X = StandardScaler().fit_transform(df[cols])
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2)
            for train, test in splitter.split(X, y):
                X_train, X_test = X[train], X[test]
                model.fit(X_train, y[train])
                print(model.score(X_test, y[test]))
        """, (1, "PG001"))

    def test_encoded_column_that_is_not_a_feature(self):
        self.check("""\
            df["y"] = LabelEncoder().fit_transform(df["y"])
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2)
            for train, test in splitter.split(df, df["y"]):
                rows, held_out = df.loc[train], df.loc[test]
            model.fit(rows.drop(columns=["y"]), rows["y"])
            print(model.score(held_out.drop(columns=["y"]), held_out["y"]))
        """)


if __name__ == "__main__":
    unittest.main()
