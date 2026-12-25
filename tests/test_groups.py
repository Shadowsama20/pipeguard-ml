"""PG009: the same patient, user or star on both sides of a split."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pipeguard.cli import scan


CV = ("from sklearn.model_selection import (GridSearchCV, GroupKFold, GroupShuffleSplit, KFold,"
      " RepeatedKFold, ShuffleSplit, StratifiedKFold, TimeSeriesSplit, cross_val_score,"
      " cross_validate, learning_curve, train_test_split)\n")


def findings(source):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "training.py"
        path.write_text(source, encoding="utf-8")
        diagnostics, errors = scan(path)
    if errors:
        raise AssertionError(errors)
    return [(d.line, d.code) for d in diagnostics]


def pg009(source):
    """Lines reported as PG009, counting the import above the snippet as line 1."""
    lines = source.strip("\n").split("\n")
    indent = len(lines[0]) - len(lines[0].lstrip())
    body = "\n".join(line[indent:] for line in lines)
    return sorted(line for line, code in findings(CV + body + "\n") if code == "PG009")


class IgnoredGroupsTests(unittest.TestCase):
    def test_groups_with_default_integer_or_none_cv(self):
        self.assertEqual(pg009("""
            cross_val_score(model, X, y, groups=g)
            cross_validate(model, X, y, groups=g, cv=5)
            cross_val_score(model, X, y, groups=g, cv=None)
            folds = 5
            learning_curve(model, X, y, groups=g, cv=folds)
        """), [2, 3, 4, 6])

    def test_groups_with_a_splitter_that_ignores_them(self):
        self.assertEqual(pg009("""
            cross_val_score(model, X, y, groups=g, cv=StratifiedKFold(5))
            cv = KFold(5)
            cross_val_score(model, X, y, groups=g, cv=cv)
        """), [2, 4])

    def test_group_aware_and_unknown_splitters_are_clean(self):
        self.assertEqual(pg009("""
            cross_val_score(model, X, y, groups=g, cv=GroupKFold(5))
            cross_val_score(model, X, y, groups=g, cv=make_folds())
            cross_val_score(model, X, y, groups=g, cv=GroupKFold(5) if g is not None else KFold(5))
            cross_val_score(model, X, y, groups=None, cv=5)
            cross_val_score(model, X, y, cv=5)
        """), [])

    def test_groups_passed_to_split(self):
        self.assertEqual(pg009("""
            for train, test in KFold(5).split(X, y, g):
                pass
            folds = KFold(5).split(X, groups=g)
            for train, test in GroupKFold(5).split(X, y, g):
                pass
            for train, test in KFold(5).split(X, y):
                pass
        """), [2, 4])

    def test_groups_passed_to_a_parameter_search(self):
        self.assertEqual(pg009("""
            GridSearchCV(model, grid, cv=5).fit(X, y, groups=g)
            search = GridSearchCV(model, grid, cv=GroupKFold(5))
            search.fit(X, y, groups=g)
            search = GridSearchCV(model, grid, cv=make_folds())
            search.fit(X, y, groups=g)
        """), [2])

    def test_default_none_groups_in_a_called_helper(self):
        self.assertEqual(pg009("""
            def score(X, y, groups=None, cv=5):
                return cross_val_score(model, X, y, groups=groups, cv=cv)
            score(X, y)
        """), [])


    def test_unknown_keyword_arguments_are_clean(self):
        self.assertEqual(pg009("""
            cross_val_score(model, X, y, groups=g, **options)
            GridSearchCV(model, grid, **options).fit(X, y, groups=g)
            KFold(5, **options).split(X, y)
            next(GroupShuffleSplit(1).split(X, y, g))
            train, test = train_test_split(X, **options)
        """), [])

    def test_permutation_test_uses_groups_itself(self):
        # Its groups= also restricts the permutations, whatever the splitter does with it.
        self.assertEqual(pg009("""
            from sklearn.model_selection import permutation_test_score
            permutation_test_score(model, X, y, groups=g, cv=StratifiedKFold(2))
        """), [])


class EntityColumnTests(unittest.TestCase):
    def test_row_level_entity_feature_before_a_random_split(self):
        for feature in (
            'df.groupby("patient_id")["bp"].transform("mean")',
            'df.groupby("userId").amount.shift(1)',
            'df.groupby(["CustomerID", "month"])["amount"].cumsum()',
            'df.groupby(by="kepid")["flux"].rolling(3).mean().reset_index(0, drop=True)',
            'df.groupby(df["subject"])["x"].transform(lambda s: s - s.mean())',
            'df.groupby("user_id")["x"].apply(lambda s: s.rolling(3).mean())',
        ):
            with self.subTest(feature):
                self.assertEqual(pg009(f"""
                    df["feature"] = {feature}
                    X = df.drop(columns=["y"])
                    X_train, X_test = train_test_split(X, random_state=0)
                """), [4])

    def test_named_groupby_and_named_column(self):
        self.assertEqual(pg009("""
            ID = "patient_id"
            visits = df.groupby(ID)
            df["last"] = visits["bp"].shift()
            train, test = train_test_split(df)
        """), [5])

    def test_shuffled_cross_validation(self):
        self.assertEqual(pg009("""
            df["last"] = df.groupby("patient_id")["bp"].shift()
            cross_val_score(model, df, y, cv=KFold(5, shuffle=True))
            GridSearchCV(model, grid, cv=RepeatedKFold()).fit(df, y)
            train, test = next(ShuffleSplit(1).split(df))
        """), [3, 4, 5])

    def test_ordered_and_group_aware_splits_are_clean(self):
        self.assertEqual(pg009("""
            df["last"] = df.groupby("patient_id")["bp"].shift()
            train, test = train_test_split(df, shuffle=False)
            cross_val_score(model, df, y, cv=TimeSeriesSplit(5))
            cross_val_score(model, df, y, cv=5)
            cross_val_score(model, df, y, cv=KFold(5))
            next(GroupShuffleSplit(1).split(df, y, df["patient_id"]))
        """), [])

    def test_an_id_column_alone_is_not_evidence(self):
        self.assertEqual(pg009("""
            df["customer_id"] = df["customer_id"].astype(str)
            print(df.groupby("customer_id")["amount"].shift())
            X = df.drop(columns=["customer_id"])
            train, test = train_test_split(X)
        """), [])

    def test_categories_and_known_places_are_not_entities(self):
        for column in ("Pclass", "Neighborhood", "store_id", "category_id", "date_id", "valid"):
            with self.subTest(column):
                self.assertEqual(pg009(f"""
                    df["m"] = df.groupby("{column}")["x"].transform("mean")
                    train, test = train_test_split(df)
                """), [])

    def test_one_row_per_entity_is_clean(self):
        for collapse in (
            'df = df.groupby("patient_id").last()',
            'df = df.drop_duplicates("patient_id")',
            'df = df["patient_id"].unique()',
            'df = list(set(df["patient_id"]))',
            'df = np.unique(df["patient_id"])',
            'df = df[df["n"] == 1]',
            'df = df[df.n == 1]',
            'df = df.query("n == 1")',
            'df = df.loc[df["n"].eq(1), :]',
            'df = df[df.groupby("patient_id")["n"].rank().eq(1)]',
            'df.drop(df[df["n"] > 1].index, inplace=True)',
            'df = df[df["patient_id"] == 7]',
        ):
            with self.subTest(collapse):
                self.assertEqual(pg009(f"""
                    import numpy as np
                    df["n"] = df.groupby("patient_id").cumcount()
                    {collapse}
                    train, test = train_test_split(df)
                """), [])

    def test_a_filter_on_the_entity_aggregate_is_not_evidence(self):
        self.assertEqual(pg009("""
            df = df[df["date"] == df.groupby("patient_id")["date"].transform("max")]
            train, test = train_test_split(df)
        """), [])
        self.assertEqual(pg009("""
            last = df.groupby("patient_id")["date"].transform("max")
            df = df[df["date"] == last]
            train, test = train_test_split(df)
        """), [])

    def test_a_filter_on_one_entity_column_clears_the_others(self):
        for order, keep in (
            ('df.groupby("user_id")["date"].rank(ascending=False)', 'df[df["order"] == 1]'),
            ('df.groupby("user_id")["date"].transform("max") == df["date"]', 'df[df["order"]]'),
            ('0', 'df[df.groupby("user_id")["date"].cumcount() == 0]'),
        ):
            with self.subTest(keep):
                self.assertEqual(pg009(f"""
                    df["total"] = df.groupby("user_id")["amount"].transform("sum")
                    df["order"] = {order}
                    latest = {keep}
                    train, test = train_test_split(latest)
                """), [])

    def test_stratifying_by_the_entity_is_deliberate(self):
        self.assertEqual(pg009("""
            df["last"] = df.groupby("subject")["x"].shift()
            train, test = train_test_split(df, stratify=df["subject"])
        """), [])


class MixedSplitTests(unittest.TestCase):
    def test_random_split_of_data_also_split_by_group(self):
        self.assertEqual(pg009("""
            train, test = train_test_split(X)
            a, b = next(GroupShuffleSplit(1).split(X, y, g))
        """), [2])
        self.assertEqual(pg009("""
            cross_val_score(model, X, y, groups=g, cv=GroupKFold(5))
            train, test = train_test_split(range(len(y)))
        """), [3])

    def test_group_folds_inside_a_random_holdout(self):
        self.assertEqual(pg009("""
            X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(X, y, g)
            search = GridSearchCV(model, grid, cv=GroupKFold(5))
            search.fit(X_train, y_train, groups=g_train)
        """), [2])

    def test_random_split_inside_a_group_holdout(self):
        self.assertEqual(pg009("""
            a, b = next(GroupShuffleSplit(1).split(X, y, g))
            X_train = X.iloc[a]
            X_fit, X_val = train_test_split(X_train)
        """), [4])

    def test_other_data_and_splits_of_the_entities_are_clean(self):
        self.assertEqual(pg009("""
            import numpy as np
            X, other = np.array(a), np.array(b)
            cross_val_score(model, X, y, groups=g, cv=GroupKFold(5))
            train, test = train_test_split(other)
            ids, held_out = train_test_split(np.unique(g))
            cross_val_score(model, X, y, cv=5)
        """), [])

    def test_split_of_an_entity_table_merged_into_the_rows_is_clean(self):
        self.assertEqual(pg009("""
            train_patients, test_patients = train_test_split(patients)
            rows = images.merge(patients, on="patient_id")
            cross_val_score(model, rows, y, groups=rows["patient_id"], cv=GroupKFold(5))
        """), [])

    def test_alternative_branches_are_clean(self):
        self.assertEqual(pg009("""
            if g is not None:
                a, b = next(GroupShuffleSplit(1).split(X, y, g))
            else:
                a, b = train_test_split(X)
        """), [])
        self.assertEqual(pg009("""
            def split(X, y, g):
                if g is not None:
                    return next(GroupShuffleSplit(1).split(X, y, g))
                return train_test_split(X)
            split(X, y, g)
            split(X, z, h)
        """), [])
        self.assertEqual(pg009("""
            if method == "group":
                a, b = next(GroupShuffleSplit(1).split(X, y, g))
            if method == "random":
                a, b = train_test_split(X)
        """), [])
        self.assertEqual(pg009("""
            try:
                a, b = next(GroupShuffleSplit(1).split(X, y, g))
            except ValueError:
                a, b = train_test_split(X)
        """), [])

    def test_one_finding_per_split(self):
        self.assertEqual(len([1 for _, code in findings(CV + (
            'df["last"] = df.groupby("patient_id")["bp"].shift()\n'
            'next(GroupShuffleSplit(1).split(df, y, g))\n'
            'cross_val_score(model, df, y, groups=g, cv=KFold(5, shuffle=True))\n'
        )) if code == "PG009"]), 1)


if __name__ == "__main__":
    unittest.main()
