"""Time-series leakage (PG008): shuffled lag features and future-looking features."""

from pathlib import Path
from tempfile import TemporaryDirectory
import textwrap
import unittest

from pipeguard.cli import scan


HEADER = """\
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import (
    GridSearchCV, GroupKFold, GroupShuffleSplit, KFold, RepeatedKFold, ShuffleSplit,
    StratifiedKFold, TimeSeriesSplit, cross_val_score, train_test_split)
df = pd.read_csv("sales.csv", parse_dates=["date"]).sort_values("date")
"""


def lines(source, codes=None):
    """Lines of PG008 findings, or (line, code) for several codes, counted after the header."""
    with TemporaryDirectory() as directory:
        path = Path(directory) / "training.py"
        path.write_text(HEADER + textwrap.dedent(source), encoding="utf-8")
        diagnostics, errors = scan(path)
    if errors:
        raise AssertionError(errors)
    first = HEADER.count("\n")
    if codes:
        return [(d.line - first, d.code) for d in diagnostics if d.code in codes]
    return [d.line - first for d in diagnostics if d.code == "PG008"]


class ShuffledSplitTests(unittest.TestCase):
    def test_every_lag_operation_before_a_shuffled_split(self):
        for operation in ("shift(1)", "shift()", "shift(periods=7)", "rolling(7).mean()",
                          "ewm(span=3).mean()", "expanding().max()", "diff()", "pct_change()",
                          "shift(1).rolling(3).std()"):
            with self.subTest(operation):
                self.assertEqual(lines(f"""\
                    df["lag"] = df["sales"].{operation}
                    df = df.dropna()
                    X, y = df.drop(columns=["sales"]), df["sales"]
                    a, b, c, d = train_test_split(X, y, test_size=0.2, random_state=0)
                """), [4])

    def test_time_ordered_splits_are_clean(self):
        for split in ("train_test_split(X, y, shuffle=False)",
                      "next(TimeSeriesSplit(5).split(X))",
                      "cross_val_score(Ridge(), X, y, cv=TimeSeriesSplit(5))",
                      "cross_val_score(Ridge(), X, y, cv=5)",
                      "cross_val_score(Ridge(), X, y, cv=KFold(5))",
                      "(X[:80], X[80:])"):
            with self.subTest(split):
                self.assertEqual(lines(f"""\
                    df["lag"] = df["sales"].shift(1)
                    X, y = df.drop(columns=["sales"]), df["sales"]
                    parts = {split}
                """), [])

    def test_shuffled_cross_validation(self):
        for call in ("cross_val_score(Ridge(), X, y, cv=KFold(5, shuffle=True))",
                     "cross_val_score(Ridge(), X, y, cv=ShuffleSplit(5))",
                     "GridSearchCV(Ridge(), {}, cv=RepeatedKFold()).fit(X, y)",
                     "list(StratifiedKFold(5, shuffle=True).split(X, y))"):
            with self.subTest(call):
                self.assertEqual(lines(f"""\
                    df["lag"] = df.sales.shift(1)
                    X, y = df.drop("sales", axis=1), df["sales"]
                    {call}
                """), [3])

    def test_splitter_and_search_reached_through_names(self):
        self.assertEqual(lines("""\
            df["lag"] = df["sales"].shift(1)
            X, y = df[["price", "lag"]], df["sales"]
            folds = KFold(n_splits=5, shuffle=True, random_state=1)
            search = GridSearchCV(Ridge(), {"alpha": [1, 2]}, cv=folds)
            search.fit(X, y)
            for train, test in folds.split(X):
                pass
        """), [5, 6])

    def test_unknown_shuffle_is_silent(self):
        self.assertEqual(lines("""\
            df["lag"] = df["sales"].shift(1)
            X, y = df[["price", "lag"]], df["sales"]
            train_test_split(X, y, shuffle=options.shuffle)
            train_test_split(X, y, **options)
            ordered = False
            train_test_split(X, y, shuffle=ordered)
        """), [])

    def test_group_aware_splits_are_clean(self):
        self.assertEqual(lines("""\
            df["lag"] = df.groupby("store")["sales"].shift(1)
            X, y = df[["price", "lag"]], df["sales"]
            next(GroupShuffleSplit().split(X, y, df["store"]))
            cross_val_score(Ridge(), X, y, cv=GroupKFold(5), groups=df["store"])
        """), [])

    def test_lag_columns_left_out_of_the_features(self):
        for features in ('df[["price", "stock"]]', 'df.drop(columns=["lag_1", "sales"])',
                         'df.drop(["lag_1", "sales"], axis=1)', "df[features]",
                         'df.drop(columns=unwanted + ["sales"])', 'df.drop("lag_1", axis=1)',
                         "df[others]", 'df.loc[:, ["price"]]', "df.price", "df[unknown()]"):
            with self.subTest(features):
                self.assertEqual(lines(f"""\
                    features = ["price", "stock"]
                    unwanted = ["lag_1"]
                    df["lag_1"] = df["sales"].shift(1)
                    others = [c for c in df.columns if c not in ["lag_1", "sales"]]
                    X = {features}
                    train_test_split(X, df["sales"])
                """), [])

    def test_lag_columns_selected_through_lists(self):
        for features in ('["price", "lag_1"]', '["price"] + [f"lag_{i}" for i in range(1, 8)]',
                         '[c for c in df.columns if c not in ("date", "sales")]',
                         '[c for c in df.columns if c != "sales"]',
                         'df.columns.difference(["sales"])', 'df.columns.drop("sales")',
                         '[c for c in df.columns if "lag" in c]'):
            with self.subTest(features):
                self.assertEqual(lines(f"""\
                    for i in range(1, 8):
                        df[f"lag_{{i}}"] = df["sales"].shift(i)
                    features = {features}
                    X_train, X_test = train_test_split(df[features])
                """), [4])

    def test_feature_list_grown_in_place(self):
        self.assertEqual(lines("""\
            features = ["price"]
            for i in (1, 7):
                df["lag_" + str(i)] = df["sales"].shift(i)
                features.append("lag_" + str(i))
            train_test_split(df[features], df["sales"])
        """), [5])
        self.assertEqual(lines("""\
            features = ["price"]
            df["lag"] = df["sales"].shift(1)
            features += ["lag"]
            train_test_split(df[features], df["sales"])
        """), [4])

    def test_columns_removed_in_place(self):
        for removal in ('df.drop(columns=["lag"], inplace=True)', 'del df["lag"]',
                        'df.pop("lag")', 'df["lag"] = 0'):
            with self.subTest(removal):
                self.assertEqual(lines(f"""\
                    df["lag"] = df["sales"].shift(1)
                    {removal}
                    train_test_split(df.drop(columns=["sales"]), df["sales"])
                """), [])

    def test_lagged_value_only_in_the_target(self):
        self.assertEqual(lines("""\
            df["change"] = df["sales"].diff()
            df["target"] = np.where(df["change"] > 0, 1, 0)
            X = df.drop(columns=["change", "target"])
            train_test_split(X, df["target"])
        """), [])

    def test_aggregated_lags_are_not_row_level(self):
        # One row per customer: a random split of customers separates nothing in time.
        self.assertEqual(lines("""\
            df["gap"] = df.groupby("customer")["date"].diff().dt.days
            features = df.groupby("customer").agg({"gap": "mean", "sales": "sum"})
            train_test_split(features, labels)
            train_test_split(df.groupby("customer")["gap"].mean(), labels)
            last = df.groupby("customer").tail(1)
            train_test_split(last, labels)
            latest = df.drop_duplicates("customer", keep="last")
            train_test_split(latest, labels)
        """), [])

    def test_signal_summaries_are_clean(self):
        self.assertEqual(lines("""\
            rows = []
            for name, signal in df.groupby("recording"):
                step = signal["value"].diff()
                rows.append([step.mean(), step.std(), np.max(step), step.iloc[-1]])
            X = pd.DataFrame(rows)
            train_test_split(X, labels)
        """), [])

    def test_lags_used_as_row_filters_or_run_ids(self):
        self.assertEqual(lines("""\
            df = df[df["sales"] != df["sales"].shift()]
            mask = df["date"].diff() > limit
            df = df[mask]
            df = df.loc[df["price"].diff().notna()]
            df = df.drop(df[df["sales"].diff() < 0].index)
            run = (df["state"] != df["state"].shift()).cumsum()
            df["length"] = df.groupby(run)["state"].transform("size")
            train_test_split(df.drop(columns=["sales"]), df["sales"])
        """), [])

    def test_differences_across_columns(self):
        self.assertEqual(lines("""\
            X = df.diff(axis=1)
            Z = df.T.rolling(5).mean().T
            train_test_split(X, y)
            train_test_split(Z, y)
            train_test_split(np.diff(spectra), y)
        """), [])

    def test_frames_built_from_lags(self):
        self.assertEqual(lines("""\
            X = pd.DataFrame({"lag": df["sales"].shift(1), "price": df["price"]})
            train_test_split(X, df["sales"])
            train_test_split(X[["price"]], df["sales"])
            Z = df.assign(lag=df["sales"].shift(1), back=lambda d: d["sales"].shift(2))
            train_test_split(Z.drop(columns=["lag"]), df["sales"])
            train_test_split(Z.drop(columns=["lag", "back"]), df["sales"])
        """), [2, 5])

    def test_chained_assign_and_renamed_lags(self):
        self.assertEqual(lines("""\
            Z = df.assign(lag=lambda d: d["sales"].shift(1)).dropna().reset_index(drop=True)
            train_test_split(Z.drop(columns="sales"), Z["sales"])
            lagged = df[["sales"]].shift(1).rename(columns={"sales": "lag"})
            both = pd.concat([df, lagged], axis=1)
            train_test_split(both[["price"]], df["sales"])
            train_test_split(both[["price", "lag"]], df["sales"])
        """), [2, 6])

    def test_difference_stored_as_the_target_of_one_frame(self):
        self.assertEqual(lines("""\
            df["target"] = df["sales"].diff() > 0
            train, test = train_test_split(df)
            df["target_lag_1"] = df["target"].shift(1)
            train, test = train_test_split(df)
        """), [4])

    def test_supervised_series_helper(self):
        self.assertEqual(lines("""\
            def supervise(data, window, ahead):
                cols = list()
                for i in range(window, 0, -1):
                    cols.append(data.shift(i))
                cols.append(data.shift(-ahead))
                return pd.concat(cols, axis=1)
            series = supervise(df, 30, 7)
            X = series.drop("target", axis=1)
            train_test_split(X, series["target"])
        """), [9])

    def test_grouped_and_lambda_lags(self):
        self.assertEqual(lines("""\
            df["mean_7"] = df.groupby("store")["sales"].transform(lambda s: s.shift(1).rolling(7).mean())
            train_test_split(df.drop(columns=["sales"]), df["sales"])
        """), [2])


class FutureFeatureTests(unittest.TestCase):
    def test_shift_back_as_target_is_clean(self):
        for prepare in ('X = df.drop(columns=["target"])', 'X = df[["price", "sales"]]',
                        'X = df.drop("target", axis=1)', "X = df.iloc[:, :-1]",
                        "X = df[features]", "X = df.drop(columns=skipped())",
                        'X = df.drop(columns=[name])',
                        'X = df.drop(columns=["target"]).to_numpy()'):
            for split in ("train_test_split(X, y)", "train_test_split(X, y, shuffle=False)",
                          "Ridge().fit(X, y)", "Ridge().fit(X[:80], y[:80])",
                          "cross_val_score(Ridge(), X, y, cv=TimeSeriesSplit(5))"):
                with self.subTest(prepare=prepare, split=split):
                    self.assertEqual(lines(f"""\
                        name = "target"
                        df[name] = df["sales"].shift(-1)
                        df = df.dropna()
                        y = df["target"]
                        {prepare}
                        {split}
                    """), [])

    def test_uncertain_targets_are_silent(self):
        self.assertEqual(lines("""\
            df["next"] = df["sales"].shift(-1)
            train, test = train_test_split(df, shuffle=False)
            Ridge().fit(df, df["next"])
            shifted = df["sales"].shift(-1)
            Ridge().fit(df["sales"].to_frame(), shifted)
            df["label"] = df["sales"].shift(-1)
            Ridge().fit(df.drop(columns=["next"]), labels)
        """), [])

    def test_future_column_left_in_the_features(self):
        for operation in ("shift(-1)", "shift(periods=-3)", "diff(-1)", "pct_change(-5)",
                          "shift(-horizon)"):
            for sink in ("train_test_split(X, y, shuffle=False)", "Ridge().fit(X, y)",
                         "cross_val_score(Ridge(), X, y, cv=TimeSeriesSplit(5))"):
                with self.subTest(operation=operation, sink=sink):
                    self.assertEqual(lines(f"""\
                        df["tomorrow"] = df["sales"].{operation}
                        df["target"] = (df["tomorrow"] > df["sales"]).astype(int)
                        X, y = df.drop(columns=["target"]), df["target"]
                        {sink}
                    """), [1])

    def test_both_columns_dropped(self):
        self.assertEqual(lines("""\
            df["tomorrow"] = df["sales"].shift(-1)
            df["target"] = (df["tomorrow"] > df["sales"]).astype(int)
            X, y = df.drop(columns=["target", "tomorrow"]), df["target"]
            train_test_split(X, y)
        """), [])

    def test_known_calendar_features_and_descending_data(self):
        self.assertEqual(lines("""\
            df["tomorrow_holiday"] = df["is_holiday"].shift(-1)
            train_test_split(df.drop(columns=["sales"]), df["sales"])
            df = df[["price", "sales"]].sort_values("date", ascending=False)
            df["previous"] = df["sales"].shift(-1)
            Ridge().fit(df[["price", "previous"]], df["sales"])
        """), [])

    def test_centered_window(self):
        self.assertEqual(lines("""\
            df["smooth"] = df["sales"].rolling(7, center=True).mean()
            X = df[["price", "smooth"]]
            train_test_split(X, df["sales"], shuffle=False)
            train_test_split(df[["price"]], df["sales"], shuffle=False)
        """), [1])
        self.assertEqual(lines("""\
            df["target"] = df["sales"].rolling(7, center=True).mean()
            df["past"] = df["sales"].rolling(7, center=False).mean()
            train_test_split(df[["price", "past"]], df["target"], shuffle=False)
        """), [])

    def test_backfill_needs_lag_evidence(self):
        for fill in ("df.bfill()", 'df.fillna(method="bfill")', "df.backfill()"):
            with self.subTest(fill):
                self.assertEqual(lines(f"""\
                    df = {fill}
                    df["lag"] = df["sales"].shift(1)
                    X, y = df.drop(columns=["sales"]), df["sales"]
                    train_test_split(X, y, shuffle=False)
                """), [1])
                self.assertEqual(lines(f"""\
                    df = {fill}
                    X, y = df.drop(columns=["sales"]), df["sales"]
                    train_test_split(X, y)
                """), [])

    def test_backfill_in_place_and_after_forward_fill(self):
        self.assertEqual(lines("""\
            df["lag"] = df["sales"].shift(1)
            df.fillna(method="bfill", inplace=True)
            train_test_split(df.drop(columns=["sales"]), df["sales"], shuffle=False)
        """), [2])
        for fill in ("df = df.ffill().bfill()",
                     'df.fillna(method="ffill", inplace=True); df.fillna(method="bfill", inplace=True)'):
            with self.subTest(fill):
                self.assertEqual(lines(f"""\
                    {fill}
                    df["lag"] = df["sales"].shift(1)
                    train_test_split(df.drop(columns=["sales"]), df["sales"], shuffle=False)
                """), [])

    def test_shuffled_split_and_future_column_are_two_findings(self):
        self.assertEqual(lines("""\
            df["lag"] = df["sales"].shift(1)
            df["ahead"] = df["sales"].shift(-1)
            train_test_split(df.drop(columns=["sales"]), df["sales"])
        """), [2, 3])


class TrailingWindowTests(unittest.TestCase):
    def codes(self, feature, split):
        return lines(f"""\
            df["feature"] = {feature}
            X, y = df[["feature"]], df["sales"]
            a, b, c, d = train_test_split(X, y{split})
        """, codes=("PG003", "PG004", "PG008"))

    def test_windows_over_earlier_rows_are_not_statistics_of_all_rows(self):
        for feature in ('df["sales"].rolling(7).mean()', 'df["sales"].expanding().max()',
                        'df.groupby("shop")["sales"].rolling(7).std().values'):
            with self.subTest(feature):
                self.assertEqual(self.codes(feature, ", shuffle=False"), [])
                self.assertEqual(self.codes(feature, ""), [(3, "PG008")])

    def test_a_statistic_of_a_window_result_is_still_one(self):
        self.assertEqual(self.codes(
            'df["sales"] / df["sales"].rolling(7).mean().max()', ", shuffle=False"), [(1, "PG003")])


class UnrelatedCodeTests(unittest.TestCase):
    def test_other_shift_and_diff_methods(self):
        self.assertEqual(lines("""\
            import arrow, torch
            when = arrow.utcnow().shift(days=-1)
            X = build(when)
            Z = torch.diff(X)
            train_test_split(X, y)
            train_test_split(Z, y)
        """), [])

    def test_splits_of_lag_free_data(self):
        self.assertEqual(lines("""\
            df["date"] = pd.to_datetime(df["date"])
            df["month"] = df["date"].dt.month
            print(df["sales"].rolling(7).mean())
            train_test_split(df.drop(columns=["sales"]), df["sales"])
        """), [])


class ColumnRoleTests(unittest.TestCase):
    """A split of a whole frame: only the columns a model learns from count."""

    SPLITS = {
        "train_test_split": "train, test = train_test_split(df)",
        "ordered": "train, test = train_test_split(df, shuffle=False)",
        "slices": "train, test = df[:80], df[80:]",
        "nested": "rest, test = train_test_split(df)\ntrain, val = train_test_split(rest)",
    }

    def check(self, columns, split, expected):
        self.assertEqual(lines(
            'df["prev"] = df["sales"].shift(1)\n'
            'df["trend"] = df["sales"].rolling(21, center=True).mean()\n'
            'df["up"] = (df["trend"] > df["sales"]).astype(int)\n'
            f'{split}\nmodel = Ridge().fit(train[{columns}], train["up"])\n'
            f'print(model.score(test[{columns}], test["up"]))\n'), expected)

    def test_columns_no_model_learns_from(self):
        for name, split in self.SPLITS.items():
            with self.subTest(name):
                self.check('["price", "stock"]', split, [])

    def test_columns_a_model_learns_from(self):
        for name, split in self.SPLITS.items():
            with self.subTest(name):
                self.check('["price", "trend"]', split, [2] if name in ("ordered", "slices") else [2, 4])
        self.check('["price", "prev"]', self.SPLITS["train_test_split"], [4])
        self.check('["price", "prev"]', self.SPLITS["ordered"], [])

    def test_unknown_columns_or_no_model(self):
        self.check("features", self.SPLITS["train_test_split"], [2, 4])
        self.assertEqual(lines("""\
            df["prev"] = df["sales"].shift(1)
            train, test = train_test_split(df)
        """), [2])

    def test_smoothed_target_in_a_manual_split(self):
        self.assertEqual(lines("""\
            X, y = df[["price"]], df["sales"].rolling(7, center=True).mean()
            model = Ridge().fit(X[:80], y[:80])
            print(model.score(X[80:], y[80:]))
        """), [])
        self.assertEqual(lines("""\
            df["label"] = df["sales"].rolling(7, center=True).mean()
            train, test = train_test_split(df[["price", "label"]], shuffle=False)
        """), [])


if __name__ == "__main__":
    unittest.main()
