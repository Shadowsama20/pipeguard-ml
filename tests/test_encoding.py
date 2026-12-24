"""Categorical encoding: pandas dummies and target encoders."""

import textwrap
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pipeguard.cli import scan

HEADER = """\
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
df = pd.read_csv("data.csv")
"""


def findings(body):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "train.py"
        path.write_text(HEADER + textwrap.dedent(body))
        diagnostics, errors = scan(path)
        assert not errors, errors
        return {(d.line, d.code) for d in diagnostics}


class DummyEncodingTests(unittest.TestCase):
    def test_dummies_before_split(self):
        self.assertEqual(findings("""\
            X = pd.get_dummies(df.drop(columns=["y"]))
            X_train, X_test, y_train, y_test = train_test_split(X, df["y"])
        """), {(5, "PG001")})

    def test_dummies_with_data_keyword(self):
        self.assertEqual(findings("""\
            X = pd.get_dummies(data=df, columns=["city"])
            X_train, X_test = train_test_split(X)
        """), {(5, "PG001")})

    def test_dummies_matches_one_hot_encoder(self):
        self.assertEqual(findings("""\
            X = OneHotEncoder().fit_transform(df)
            X_train, X_test = train_test_split(X)
        """), {(5, "PG001")})

    def test_dummies_after_split_is_clean(self):
        self.assertEqual(findings("""\
            train, test = train_test_split(df)
            X_train = pd.get_dummies(train)
            model.fit(X_train, train["y"])
        """), set())

    def test_dummies_on_target_only(self):
        self.assertEqual(findings("""\
            X = df.drop(columns=["category"])
            y = pd.get_dummies(df["category"]).values
            X_train, X_test, y_train, y_test = train_test_split(X, y)
        """), set())

    def test_dummies_on_held_out_part_alone(self):
        self.assertEqual(findings("""\
            X_train, X_valid = train_test_split(df)
            X_train = pd.get_dummies(X_train)
            X_valid = pd.get_dummies(X_valid)
        """), set())

    def test_dummies_before_cross_validation(self):
        self.assertEqual(findings("""\
            from sklearn.model_selection import cross_val_score
            X = pd.get_dummies(df.drop(columns=["y"]))
            cross_val_score(model, X, df["y"])
        """), {(6, "PG004")})


class TargetEncoderTests(unittest.TestCase):
    def test_encoded_target_variable_is_clean(self):
        self.assertEqual(findings("""\
            X, y = df.drop(columns=["label"]), df["label"]
            y = LabelEncoder().fit_transform(y)
            X_train, X_test, y_train, y_test = train_test_split(X, y)
        """), set())

    def test_encoded_target_column_dropped_from_features(self):
        self.assertEqual(findings("""\
            df["label"] = LabelEncoder().fit_transform(df["label"])
            X = df.drop("label", axis=1)
            y = df["label"]
            X_train, X_test, y_train, y_test = train_test_split(X, y)
        """), set())

    def test_encoded_target_column_with_columns_keyword(self):
        self.assertEqual(findings("""\
            encoder = LabelEncoder()
            df["label"] = encoder.fit_transform(df["label"])
            X_train, X_test, y_train, y_test = train_test_split(df.drop(columns=["label"]), df["label"])
        """), set())

    def test_encoded_target_column_not_selected(self):
        self.assertEqual(findings("""\
            df["label"] = LabelEncoder().fit_transform(df["label"])
            X_train, X_test, y_train, y_test = train_test_split(df[["age", "city"]], df["label"])
        """), set())

    def test_label_encoder_on_feature_column(self):
        self.assertEqual(findings("""\
            df["city"] = LabelEncoder().fit_transform(df["city"])
            X = df.drop("label", axis=1)
            X_train, X_test, y_train, y_test = train_test_split(X, df["label"])
        """), {(5, "PG001")})

    def test_shared_encoder_on_features_and_target(self):
        self.assertEqual(findings("""\
            le = LabelEncoder()
            df["city"] = le.fit_transform(df["city"])
            df["label"] = le.fit_transform(df["label"])
            X = df.drop(["label"], axis=1)
            X_train, X_test, y_train, y_test = train_test_split(X, df["label"])
        """), {(6, "PG001")})

    def test_encoded_target_kept_in_features(self):
        self.assertEqual(findings("""\
            df["label"] = LabelEncoder().fit_transform(df["label"])
            X_train, X_test = train_test_split(df)
        """), {(5, "PG001")})

    def test_dropping_rows_by_label_keeps_the_fit(self):
        # Without axis=1 or columns=, drop removes rows, not the encoded column.
        self.assertEqual(findings("""\
            df["label"] = LabelEncoder().fit_transform(df["label"])
            X = df.drop("label")
            X_train, X_test, y_train, y_test = train_test_split(X, df["label"])
        """), {(5, "PG001")})

    def test_other_encoders_on_target_are_still_reported(self):
        self.assertEqual(findings("""\
            from sklearn.preprocessing import StandardScaler
            X, y = df.drop(columns=["price"]), df[["price"]]
            y = StandardScaler().fit_transform(y)
            X_train, X_test, y_train, y_test = train_test_split(X, y)
        """), {(7, "PG001")})

    def test_encoding_the_held_out_target(self):
        self.assertEqual(findings("""\
            X_train, X_test, y_train, y_test = train_test_split(df[["age"]], df["label"])
            le = LabelEncoder()
            y_train = le.fit_transform(y_train)
            y_test = le.fit_transform(y_test)
        """), set())
        self.assertEqual(findings("""\
            X, y = df[["age"]], df["label"]
            X_train, X_test, y_train, y_test = X[:80], X[80:], y[:80], y[80:]
            model = Model().fit(X_train, y_train)
            print(model.score(X_test, LabelEncoder().fit_transform(y_test)))
        """), set())

    def test_encoding_a_held_out_feature(self):
        self.assertEqual(findings("""\
            X_train, X_test, y_train, y_test = train_test_split(df[["city"]], df["label"])
            X_test["city"] = LabelEncoder().fit_transform(X_test["city"])
        """), {(6, "PG002")})
        self.assertEqual(findings("""\
            train, test = df[:80], df[80:]
            model = Model().fit(train[["city"]], train["label"])
            test["city"] = LabelEncoder().fit_transform(test["city"])
            print(model.score(test[["city"]], test["label"]))
        """), {(7, "PG002")})


if __name__ == "__main__":
    unittest.main()
