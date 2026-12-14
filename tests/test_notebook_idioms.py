"""Idioms found in labelled real notebooks (Draoui et al. development split)."""

import textwrap
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pipeguard.cli import scan


def findings(source):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "notebook.py"
        path.write_text(textwrap.dedent(source))
        diagnostics, errors = scan(path)
        assert not errors, errors
        return {(d.line, d.code) for d in diagnostics}


class LegacyImportTests(unittest.TestCase):
    def test_cross_validation_module(self):
        self.assertEqual(findings("""\
            import pandas as pd
            from sklearn.cross_validation import train_test_split
            X = pd.get_dummies(pd.read_csv("data.csv"))
            X_train, X_test = train_test_split(X)
        """), {(3, "PG001")})

    def test_grid_search_module(self):
        self.assertEqual(findings("""\
            from sklearn.grid_search import GridSearchCV
            from sklearn.preprocessing import StandardScaler
            X = StandardScaler().fit_transform(X)
            GridSearchCV(model, grid).fit(X, y)
        """), {(3, "PG004")})


class FitThenTransformTests(unittest.TestCase):
    def test_same_column_fitted_then_transformed(self):
        self.assertEqual(findings("""\
            import pandas as pd
            from sklearn.model_selection import train_test_split
            from sklearn.preprocessing import LabelEncoder
            df = pd.read_csv("data.csv")
            le = LabelEncoder()
            le.fit(df["city"])
            df["city"] = le.transform(df["city"])
            X_train, X_test, y_train, y_test = train_test_split(df.drop(columns=["y"]), df["y"])
        """), {(6, "PG001")})

    def test_vectorizer_fitted_then_transformed(self):
        self.assertEqual(findings("""\
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.model_selection import train_test_split
            tfidf = TfidfVectorizer()
            tfidf.fit(df["text"])
            X = tfidf.transform(df["text"])
            X_train, X_test, y_train, y_test = train_test_split(X, df["label"])
        """), {(4, "PG001")})

    def test_transforming_other_data_is_not_linked(self):
        self.assertEqual(findings("""\
            from sklearn.model_selection import train_test_split
            from sklearn.preprocessing import StandardScaler
            X_train, X_test = train_test_split(X)
            scaler = StandardScaler()
            scaler.fit(X_train)
            X_test = scaler.transform(X_test)
        """), set())


class BinningTests(unittest.TestCase):
    def test_quantile_bins_before_split(self):
        self.assertEqual(findings("""\
            import pandas as pd
            from sklearn.model_selection import train_test_split
            data["Fare_Range"] = pd.qcut(data["Fare"], 4)
            train, test = train_test_split(data)
        """), {(3, "PG003")})

    def test_equal_width_bins_by_count(self):
        self.assertEqual(findings("""\
            import pandas as pd
            from sklearn.model_selection import train_test_split
            data["Age_band"] = pd.cut(data["Age"], 5)
            train, test = train_test_split(data)
        """), {(3, "PG003")})

    def test_explicit_bin_edges_are_clean(self):
        self.assertEqual(findings("""\
            import pandas as pd
            from sklearn.model_selection import train_test_split
            data["Age_band"] = pd.cut(data["Age"], bins=[0, 18, 65, 120])
            train, test = train_test_split(data)
        """), set())


class AppendTests(unittest.TestCase):
    def test_train_append_test_file(self):
        self.assertEqual(findings("""\
            import pandas as pd
            train = pd.read_csv("train.csv")
            test = pd.read_csv("test.csv")
            full = train.append(test, ignore_index=True)
            full["Age"] = full.Age.fillna(full.Age.mean())
            X = full[:891]
            model.fit(X, y)
        """), {(5, "PG003")})

    def test_list_append_is_unchanged(self):
        self.assertEqual(findings("""\
            from sklearn.model_selection import train_test_split
            scores = []
            X_train, X_test, y_train, y_test = train_test_split(X, y)
            model.fit(X_train, y_train)
            scores.append(model.score(X_test, y_test))
        """), set())


class CallbackTests(unittest.TestCase):
    def test_apply_lambda_imputation(self):
        self.assertEqual(findings("""\
            from sklearn.model_selection import train_test_split
            numeric = numeric.apply(lambda x: x.fillna(x.median()), axis=0)
            X_train, X_test = train_test_split(numeric)
        """), {(2, "PG003")})

    def test_groupby_transform_lambda(self):
        self.assertEqual(findings("""\
            from sklearn.model_selection import train_test_split
            df["Age"] = df.groupby("Title")["Age"].transform(lambda x: x.fillna(x.mean()))
            train, test = train_test_split(df)
        """), {(2, "PG003")})

    def test_row_wise_apply_is_clean(self):
        self.assertEqual(findings("""\
            from sklearn.model_selection import train_test_split
            df["share"] = df.apply(lambda row: row["a"] / row.sum(), axis=1)
            train, test = train_test_split(df)
        """), set())

    def test_apply_after_split_is_clean(self):
        self.assertEqual(findings("""\
            from sklearn.model_selection import train_test_split
            train, test = train_test_split(df)
            train = train.apply(lambda x: x.fillna(x.median()))
        """), set())


class CategoryEncodersTests(unittest.TestCase):
    def test_binary_encoder_before_split(self):
        self.assertEqual(findings("""\
            import category_encoders as ce
            from sklearn.model_selection import train_test_split
            X = ce.BinaryEncoder(cols=["Region"]).fit_transform(df)
            X_train, X_test = train_test_split(X)
        """), {(3, "PG001")})


if __name__ == "__main__":
    unittest.main()
