"""PG007: a model scored only on the rows it was trained on."""

from pathlib import Path
from tempfile import TemporaryDirectory
import textwrap
import unittest

from pipeguard.cli import scan


HEADER = """\
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("data.csv")
X = df[["a", "b"]]
y = df["y"]
"""
OFFSET = HEADER.count("\n")


def scan_files(files):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "pyproject.toml").write_text("")
        for name, source in files.items():
            (root / name).write_text(source, encoding="utf-8")
        diagnostics, errors = scan(root / "training.py")
    if errors:
        raise AssertionError(errors)
    return diagnostics


def lines(source, code="PG007"):
    """Lines of the snippet (counted from 1, after HEADER) with this finding."""
    diagnostics = scan_files({"training.py": HEADER + textwrap.dedent(source)})
    return sorted(d.line - OFFSET for d in diagnostics if d.code == code)


class TrainingScoreTests(unittest.TestCase):
    def reported(self, source, *expected):
        self.assertEqual(lines(source), list(expected))

    def clean(self, source):
        self.assertEqual(lines(source), [])

    def test_score_without_a_split(self):
        self.reported("""\
            m = LogisticRegression()
            m.fit(X, y)
            print(m.score(X, y))
        """, 3)

    def test_metric_on_training_predictions(self):
        self.reported("""\
            m = LogisticRegression()
            m.fit(X, y)
            pred = m.predict(X)
            print(accuracy_score(y, pred))
        """, 4)
        self.reported("""\
            m = LogisticRegression().fit(X, y)
            print(np.sqrt(mean_squared_error(y, m.predict(X))))
        """, 2)
        self.reported("print(LogisticRegression().fit(X, y).score(X, y))\n", 1)

    def test_hand_written_accuracy(self):
        for score in ("(pred == y).mean()", "np.mean(y == pred)", "sum(pred != y)"):
            with self.subTest(score):
                self.reported(f"""\
                    m = LogisticRegression().fit(X, y)
                    pred = m.predict(X)
                    print({score})
                """, 3)
        self.clean("""\
            m = LogisticRegression().fit(X, y)
            print(X[m.predict(X) != y])
            print((m.predict(X) == 1).mean())
        """)

    def test_training_partition_only(self):
        self.reported("""\
            X_train, X_test, y_train, y_test = train_test_split(X, y)
            m = LogisticRegression()
            m.fit(X_train, y_train)
            print(m.score(X_train, y_train))
        """, 4)

    def test_reported_once_at_the_first_evaluation(self):
        self.reported("""\
            m = LogisticRegression()
            m.fit(X, y)
            print(m.score(X, y))
            print(accuracy_score(y, m.predict(X)))
        """, 3)

    def test_held_out_score_of_the_same_model_is_clean(self):
        self.clean("""\
            X_train, X_test, y_train, y_test = train_test_split(X, y)
            m = LogisticRegression()
            m.fit(X_train, y_train)
            print(m.score(X_train, y_train), m.score(X_test, y_test))
        """)
        self.clean("""\
            X_train, X_test, y_train, y_test = train_test_split(X, y)
            m = LogisticRegression()
            model = m.fit(X_train, y_train)
            print(m.score(X_train, y_train))
            print(accuracy_score(y_test, model.predict(X_test)))
        """)

    def test_other_model_held_out_does_not_excuse_this_one(self):
        self.reported("""\
            X_train, X_test, y_train, y_test = train_test_split(X, y)
            a = LogisticRegression().fit(X_train, y_train)
            b = RandomForestClassifier().fit(X_train, y_train)
            print(a.score(X_test, y_test))
            print(b.score(X_train, y_train))
        """, 5)

    def test_same_rows_through_columns_and_transforms(self):
        self.reported("""\
            m = LinearRegression()
            m.fit(df[["a"]], df["y"])
            print(m.score(df[["a"]], df["y"]))
        """, 3)
        self.reported("""\
            m = LinearRegression()
            m.fit(df.iloc[:, :3].values, y)
            print(m.score(df.iloc[:, :3].values, y))
        """, 3)
        self.reported("""\
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
            m = LinearRegression()
            m.fit(Xs, y)
            print(m.score(scaler.transform(X), y))
        """, 5)

    def test_different_rows_of_one_frame_are_clean(self):
        for first, second in (
                ("df[:100]", "df[100:]"), ("df.iloc[tr]", "df.iloc[te]"),
                ("df[mask]", "df[~mask]"), ("df['train']", "df['test']"),
                ("df.X_train", "df.X_test"), ("df[df.t < 3]", "df[df.t >= 3]"),
                ("df[np.random.rand(9) < .8]", "df[np.random.rand(9) < .8]")):
            with self.subTest(first):
                self.clean(f"""\
                    m = LinearRegression()
                    m.fit({first}, y)
                    print(m.score({second}, y))
                """)

    def test_subset_of_the_training_rows(self):
        self.reported("""\
            m = LinearRegression()
            m.fit(X, y)
            print(mean_squared_error(y[:50], m.predict(X[:50])))
        """, 3)

    def test_mutated_name_is_not_the_same_rows(self):
        self.clean("""\
            m = LinearRegression()
            data = pd.read_csv("a.csv")
            m.fit(data, y)
            data = pd.read_csv("b.csv")
            print(m.score(data, y))
        """)

    def test_cross_validated_model_is_clean(self):
        self.clean("""\
            m = LogisticRegression()
            print(cross_val_score(m, X, y))
            m.fit(X, y)
            print(m.score(X, y))
        """)
        self.clean("""\
            m = LogisticRegression()
            m.fit(X, y)
            print(m.score(X, y))
            print(cross_val_score(LogisticRegression(), X, y))
        """)
        self.clean("""\
            m = LogisticRegression()
            m.fit(X, y)
            print(m.score(X, y))
            print(cross_val_score(make_pipeline(StandardScaler(), m), X, y))
        """)

    def test_search_and_its_choice_are_clean(self):
        self.clean("""\
            from sklearn.model_selection import GridSearchCV
            search = GridSearchCV(LogisticRegression(), {"C": [1, 2]})
            search.fit(X, y)
            print(search.score(X, y))
            best = search.best_estimator_
            best.fit(X, y)
            print(best.score(X, y))
            again = LogisticRegression(**search.best_params_).fit(X, y)
            print(again.score(X, y))
        """)

    def test_cross_val_predict_is_clean(self):
        self.clean("""\
            from sklearn.model_selection import cross_val_predict
            m = LogisticRegression()
            m.fit(X, y)
            print(accuracy_score(y, cross_val_predict(m, X, y)))
        """)

    def test_unsupervised_models_are_clean(self):
        self.clean("""\
            from sklearn.cluster import KMeans
            from sklearn.decomposition import PCA
            from sklearn.ensemble import IsolationForest
            km = KMeans(3).fit(X)
            print(km.score(X))
            print(accuracy_score(y, km.predict(X)))
            print(PCA().fit(X, y).score(X, y))
            f = IsolationForest()
            f.fit(X)
            print(accuracy_score(y, f.predict(X)))
        """)

    def test_autoencoder_is_clean(self):
        self.clean("""\
            m = build()
            m.fit(X, X)
            print(mean_squared_error(X, m.predict(X)))
        """)

    def test_predictions_never_scored_are_clean(self):
        self.clean("""\
            m = LogisticRegression()
            m.fit(X, y)
            print(m.predict(X))
        """)

    def test_refit_on_all_rows_after_held_out_score(self):
        self.clean("""\
            X_train, X_test, y_train, y_test = train_test_split(X, y)
            m = LogisticRegression()
            m.fit(X_train, y_train)
            print(m.score(X_test, y_test))
            m.fit(X, y)
            print(m.score(X, y))
        """)
        self.clean("""\
            X_train, X_test, y_train, y_test = train_test_split(X, y)
            m = LogisticRegression()
            m.fit(X_train, y_train)
            print(m.score(X_test, y_test))
            final = LogisticRegression(C=2)
            final.fit(X, y)
            print(final.score(X, y))
        """)

    def test_only_a_scored_model_excuses_a_refit(self):
        self.reported("""\
            a = LinearRegression().fit(X, y)
            print(a.score(X, y))
            b = LinearRegression().fit(X, y)
            curve = b.predict(points())
        """, 2)

    def test_refit_changes_the_training_rows(self):
        self.clean("""\
            A, B = load()
            m = LogisticRegression()
            m.fit(A, y)
            m.fit(B, y)
            print(m.score(A, y))
        """)

    def test_unpacked_parts_of_an_unknown_loader(self):
        self.clean("""\
            X_train, y_train, X_test, y_test = load()
            m = LogisticRegression()
            m.fit(X_train.values, y_train)
            print(m.score(X_train.values, y_train), m.score(X_test.values, y_test))
        """)
        self.reported("""\
            X_train, y_train, X_test, y_test = load()
            m = LogisticRegression()
            m.fit(X_train, y_train)
            print(m.score(X_train, y_train))
        """, 4)

    def test_rebound_variable_is_another_model(self):
        self.reported("""\
            X_train, X_test, y_train, y_test = train_test_split(X, y)
            m = LogisticRegression()
            m.fit(X_train, y_train)
            print(m.score(X_test, y_test))
            m = RandomForestClassifier()
            m.fit(X_train, y_train)
            print(m.score(X_train, y_train))
        """, 7)

    def test_kaggle_test_file_has_no_labels(self):
        source = """\
            test = pd.read_csv("test.csv")
            m = LogisticRegression()
            m.fit(X, y)
            print(accuracy_score(y, m.predict(X)))
            sub = m.predict(test)
        """
        source = source.rstrip(" ")
        self.reported(source + "            pd.DataFrame({'p': sub}).to_csv('s.csv')\n", 4)
        self.clean(source + "            print(np.mean(sub == test['y']))\n")
        self.clean(source + "            print(rmse(test['y'], sub))\n")

    def test_unknown_rows_may_be_held_out(self):
        self.clean("""\
            other = load()
            m = LogisticRegression()
            m.fit(X, y)
            print(m.score(X, y))
            print(rmse(m.predict(other)))
        """)

    def test_literal_rows_are_not_an_evaluation(self):
        self.reported("""\
            m = LinearRegression()
            m.fit(X, y)
            print(m.score(X, y))
            print(m.predict([[1, 2]]))
            grid = m.predict(np.linspace(0, 1, 9).reshape(-1, 1))
            plt.plot(m.intercept_ + grid)
        """, 3)

    def test_lists_filled_later_are_different_rows(self):
        self.clean("""\
            train, test = [], []
            for path in paths:
                train.append(load(path))
                test.append(load(path))
            m = LogisticRegression()
            m.fit(np.array(train), y)
            print(accuracy_score(y, m.predict(np.array(test))))
        """)
        self.clean("""\
            rows = np.zeros((9, 2))
            for i, path in enumerate(paths):
                rows[i] = load(path)
            m = LinearRegression().fit(X, y)
            print(m.score(X, y))
            compare(m.predict(rows))
        """)
        self.reported("""\
            points = np.array([[1], [2], [3]])
            m = LinearRegression().fit(points, [1, 2, 3])
            print(m.score(points, [1, 2, 3]))
        """, 3)

    def test_models_in_loops(self):
        self.reported("""\
            for m in [LogisticRegression(), RandomForestClassifier()]:
                m.fit(X, y)
                print(m.score(X, y))
        """, 3)
        self.clean("""\
            X_train, X_test, y_train, y_test = train_test_split(X, y)
            a = LogisticRegression().fit(X_train, y_train)
            print(a.score(X_train, y_train))
            b = RandomForestClassifier().fit(X_train, y_train)
            print(b.score(X_train, y_train))
            for m in (a, b):
                print(m.score(X_test, y_test))
        """)
        self.clean("""\
            X_train, X_test, y_train, y_test = train_test_split(X, y)
            models = {}
            models["a"] = LogisticRegression().fit(X_train, y_train)
            m = RandomForestClassifier().fit(X_train, y_train)
            print(m.score(X_train, y_train))
            models["b"] = m
            for name, each in models.items():
                print(each.score(X_test, y_test))
        """)
        self.clean("""\
            X_train, X_test, y_train, y_test = train_test_split(X, y)
            m = RandomForestClassifier().fit(X_train, y_train)
            print(m.score(X_train, y_train))
            print([each.score(X_test, y_test) for each in [m]])
        """)

    def test_hand_written_folds_are_clean(self):
        self.clean("""\
            from sklearn.model_selection import KFold
            for tr, te in KFold(5).split(X):
                m = LogisticRegression()
                m.fit(X.iloc[tr], y.iloc[tr])
                print(m.score(X.iloc[tr], y.iloc[tr]), m.score(X.iloc[te], y.iloc[te]))
        """)

    def test_pipelines(self):
        self.reported("""\
            pipe = make_pipeline(StandardScaler(), LogisticRegression())
            pipe.fit(X, y)
            print(pipe.score(X, y))
        """, 3)

    def test_stacked_features_score_only_the_final_model(self):
        self.clean("""\
            X_train, X_test, y_train, y_test = train_test_split(X, y)
            base = RandomForestClassifier().fit(X_train, y_train)
            stack = np.c_[X_train, base.predict(X_train)]
            stack_test = np.c_[X_test, base.predict(X_test[:3])]
            top = LogisticRegression().fit(stack, y_train)
            print(accuracy_score(y_test, top.predict(stack_test)))
        """)
        self.reported("""\
            base = RandomForestClassifier().fit(X, y)
            stack = np.c_[X, base.predict(X)]
            top = LogisticRegression().fit(stack, y)
            print(top.score(stack, y))
        """, 4)

    def test_agreement_of_two_models_is_not_a_score(self):
        self.clean("""\
            a = LogisticRegression().fit(X, y)
            b = RandomForestClassifier().fit(X, y)
            print(accuracy_score(a.predict(X), b.predict(X)))
        """)

    def test_prediction_columns(self):
        self.reported("""\
            a = LogisticRegression().fit(X, y)
            b = RandomForestClassifier().fit(X, y)
            df["pa"] = a.predict(X)
            df["pb"] = b.predict(X)
            print(df["pa"].head())
            print(accuracy_score(df["y"], df["pb"]))
        """, 6)

    def test_validation_during_fit_is_held_out(self):
        for extra in ("validation_split=0.2", "validation_data=(Xv, yv)", "eval_set=[(Xv, yv)]"):
            with self.subTest(extra):
                self.clean(f"""\
                    m = build()
                    m.fit(X, y, {extra})
                    print(m.score(X, y))
                """)

    def test_out_of_bag_and_internal_cross_validation(self):
        self.clean("""\
            from sklearn.linear_model import LassoCV
            m = RandomForestClassifier(oob_score=True).fit(X, y)
            print(m.score(X, y), m.oob_score_)
            print(LassoCV().fit(X, y).score(X, y))
        """)

    def test_keras_evaluate(self):
        self.reported("""\
            m = build()
            m.fit(X, y, epochs=3)
            print(m.evaluate(X, y))
        """, 3)
        self.clean("""\
            X_train, X_test, y_train, y_test = train_test_split(X, y)
            m = build()
            m.fit(X_train, y_train, epochs=3)
            print(m.evaluate(X_train, y_train), m.evaluate(X_test, y_test))
        """)

    def test_unknown_code_may_evaluate_the_model(self):
        self.clean("""\
            m = LogisticRegression().fit(X, y)
            print(m.score(X, y))
            full_report(m)
        """)
        self.reported("""\
            import joblib
            m = LogisticRegression().fit(X, y)
            print(m.score(X, y))
            joblib.dump(m, "m.pkl")
        """, 3)

    def test_helper_functions(self):
        helper = """\
            def show(model, features, target):
                print(accuracy_score(target, model.predict(features)))
        """
        helper = helper.rstrip(" ")
        self.reported(helper + """\
            m = LogisticRegression().fit(X, y)
            show(m, X, y)
        """, 2)
        self.clean(helper + """\
            X_train, X_test, y_train, y_test = train_test_split(X, y)
            m = LogisticRegression().fit(X_train, y_train)
            show(m, X_train, y_train)
            show(m, X_test, y_test)
        """)

    def test_uncalled_function_with_parameters_is_clean(self):
        self.clean("""\
            def train(features, target):
                m = LogisticRegression().fit(features, target)
                print(m.score(features, target))
        """)
        self.clean("""\
            def train():
                m = LogisticRegression().fit(X, y)
                print(m.score(X, y))
                return m
        """)
        self.reported("""\
            @command
            def main():
                m = LogisticRegression().fit(X, y)
                print(m.score(X, y))
        """, 4)

    def test_imported_helper(self):
        found = scan_files({
            "helpers.py": "def show(model, X, y):\n    print(model.score(X, y))\n",
            "training.py": HEADER + "from helpers import show\n"
                           "m = LogisticRegression().fit(X, y)\nshow(m, X, y)\n",
        })
        self.assertEqual([(Path(d.path).name, d.line, d.code, d.via) for d in found],
                         [("helpers.py", 2, "PG007", f"line {OFFSET + 3}")])

    def test_suppression(self):
        self.clean("""\
            m = LogisticRegression().fit(X, y)
            print(m.score(X, y))  # pipeguard: ignore[PG007]
        """)

    def test_best_model_picked_from_a_container(self):
        loops = (
            "for name, model in models.items():\n    model.fit(X, y)\n"
            "    results[name] = model.score(X, y)\n",
            "for name in models:\n    models[name].fit(X, y)\n"
            "    results[name] = models[name].score(X, y)\n",
        )
        for models in ('{"lr": LogisticRegression(), "rf": RandomForestClassifier()}', "load_models()"):
            for loop in loops:
                with self.subTest(models=models, loop=loop):
                    source = f"models = {models}\nresults = {{}}\n{loop}best = models[max(results)]\n"
                    self.clean(source + "print(best.score(X_test, y_test))\n")
                    self.reported(source + "print(best.score(X, y))\n", 5)


if __name__ == "__main__":
    unittest.main()
