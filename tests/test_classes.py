"""Methods of project classes, followed with the state they keep on self."""

import textwrap
import time
import unittest

from test_interprocedural import Project


IMPORTS = """\
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
"""


def findings(body, imports=IMPORTS, **files):
    """Findings of one file as (source line, code), so tests need no line numbers."""
    source = imports + textwrap.dedent(body)
    lines = source.splitlines()
    with Project({"main.py": source}) as project:
        return {(lines[line - 1].strip(), code) for _, line, code in project.findings("main.py")}


def project_findings(files, entry="main.py"):
    with Project(files) as project:
        return project.findings(entry)


TRAINER = """
class Trainer:
    def __init__(self, df, scale=True):
        self.df = df
        self.scale = scale
        self.scaler = StandardScaler()

    def prepare(self):
        self.X = self.df.drop(columns=["y"])
        if self.scale:
            self.X = self.scaler.fit_transform(self.X)
        return self

    def split(self):
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.X, self.df["y"])
"""
PREPARE = ("self.X = self.scaler.fit_transform(self.X)", "PG001")


class StateTests(unittest.TestCase):
    def test_state_is_carried_between_methods(self):
        self.assertEqual(findings(TRAINER + """
t = Trainer(pd.read_csv("a.csv"))
t.prepare()
t.split()
"""), {PREPARE})

    def test_chained_calls_and_method_calling_methods(self):
        self.assertEqual(findings(TRAINER + """
    def run(self):
        self.prepare()
        self.split()

Trainer(pd.read_csv("a.csv")).run()
"""), {PREPARE})
        self.assertEqual(findings(TRAINER + """
Trainer(pd.read_csv("a.csv")).prepare().split()
"""), {PREPARE})

    def test_scaling_after_the_split_is_clean(self):
        self.assertEqual(findings("""
        class Trainer:
            def __init__(self, df):
                self.X, self.y = df.drop(columns=["y"]), df["y"]
                self.scaler = StandardScaler()

            def split(self):
                self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.X, self.y)

            def prepare(self):
                self.X_train = self.scaler.fit_transform(self.X_train)
                self.X_test = self.scaler.transform(self.X_test)

            def evaluate(self):
                self.model = LogisticRegression().fit(self.X_train, self.y_train)
                return self.model.score(self.X_test, self.y_test)

        t = Trainer(pd.read_csv("a.csv"))
        t.split()
        t.prepare()
        t.evaluate()
        """), set())

    def test_literal_constructor_flag_selects_the_branch(self):
        self.assertEqual(findings(TRAINER + """
t = Trainer(pd.read_csv("a.csv"), scale=False)
t.prepare()
t.split()
"""), set())

    def test_flag_changed_by_another_method_is_unknown(self):
        self.assertEqual(findings(TRAINER + """
    def enable(self):
        self.scale = True

t = Trainer(pd.read_csv("a.csv"), scale=False)
t.prepare()
t.split()
"""), {PREPARE})

    def test_flag_changed_from_outside_is_followed(self):
        self.assertEqual(findings(TRAINER + """
t = Trainer(pd.read_csv("a.csv"), scale=False)
t.scale = True
t.prepare()
t.split()
"""), {PREPARE})

    def test_two_instances_do_not_share_state(self):
        self.assertEqual(findings(TRAINER + """
a = Trainer(pd.read_csv("a.csv"))
b = Trainer(pd.read_csv("b.csv"), scale=False)
a.prepare()
b.prepare()
b.split()
"""), set())

    def test_aliases_share_state(self):
        self.assertEqual(findings(TRAINER + """
def prepare_all(trainer):
    trainer.prepare()

a = Trainer(pd.read_csv("a.csv"))
b = a
prepare_all(a)
b.split()
"""), {PREPARE})

    def test_held_out_rows_are_followed_through_attributes(self):
        self.assertEqual(findings("""
        class Data:
            def __init__(self, df):
                self.train, self.test = train_test_split(df)

        class Model:
            def __init__(self, data):
                self.data = data

            def prepare(self):
                self.scaled = StandardScaler().fit_transform(self.data.test)

        Model(Data(pd.read_csv("a.csv"))).prepare()
        """), {("self.scaled = StandardScaler().fit_transform(self.data.test)", "PG002")})

    def test_columns_changed_in_place_reach_every_reference(self):
        body = """
        class Prep:
            def __init__(self, df):
                self.df = df

            def impute(self):
                self.df["a"] = self.df["a"].fillna(self.df["a"].mean())

        df = pd.read_csv("a.csv")
        prep = Prep(df)
        prep.impute()
        train, test = train_test_split({})
        """
        line = 'self.df["a"] = self.df["a"].fillna(self.df["a"].mean())'
        for argument in ("df", "prep.df"):
            with self.subTest(argument=argument):
                self.assertEqual(findings(body.format(argument)), {(line, "PG003")})

    def test_inplace_fillna_on_an_attribute(self):
        self.assertEqual(findings("""
        class Prep:
            def __init__(self, df):
                self.df = df
                self.df.fillna(self.df.median(), inplace=True)

        train, test = train_test_split(Prep(pd.read_csv("a.csv")).df)
        """), {("self.df.fillna(self.df.median(), inplace=True)", "PG003")})

    def test_unrelated_attribute_does_not_taint_the_split(self):
        self.assertEqual(findings("""
        class Prep:
            def __init__(self, df):
                self.df = df
                self.summary = df.mean()
                self.scaled = StandardScaler().fit_transform(df[["a"]])

            def split(self):
                return train_test_split(self.df)

        Prep(pd.read_csv("a.csv")).split()
        """), set())

    def test_same_expression_in_two_methods_is_not_the_same_data(self):
        # Both methods call their argument X, but only one of them receives test rows.
        self.assertEqual(findings("""
        class Prep:
            def __init__(self):
                self.scaler = StandardScaler()

            def learn(self, X):
                self.scaler.fit(X)

            def apply(self, X):
                return self.scaler.transform(X)

        first, second = pd.read_csv("a.csv"), pd.read_csv("b.csv")
        prep = Prep()
        prep.learn(first)
        train, test = train_test_split(prep.apply(second))
        """), set())


    def test_same_columns_of_the_same_frame_in_two_methods(self):
        source = """
        class Prep:
            def __init__(self):
                self.scaler = StandardScaler()

            def fit(self, frame):
                self.scaler.fit(frame[["a"]])

            def transform(self, frame):
                return self.scaler.transform(frame[["a"]])

        df = pd.read_csv("a.csv")
        prep = Prep()
        prep.fit(df)
        train, test = train_test_split(prep.transform({}))
        """
        self.assertEqual(findings(source.format("df")),
                         {('self.scaler.fit(frame[["a"]])', "PG001")})
        self.assertEqual(findings(source.format('pd.read_csv("b.csv")')), set())


class ClassFeatureTests(unittest.TestCase):
    def test_inherited_methods_and_super(self):
        self.assertEqual(findings("""
        class Base:
            def __init__(self, df):
                self.df = df

            def run(self):
                self.X = self.prepare()
                return train_test_split(self.X)

            def prepare(self):
                return self.df

        class Clean(Base):
            pass

        class Leaky(Base):
            def __init__(self, df, name):
                super().__init__(df)
                self.name = name

            def prepare(self):
                return StandardScaler().fit_transform(super().prepare())

        Clean(pd.read_csv("a.csv")).run()
        Leaky(pd.read_csv("a.csv"), "x").run()
        """), {("return StandardScaler().fit_transform(super().prepare())", "PG001")})

    def test_static_class_and_property_methods(self):
        self.assertEqual(findings("""
        class Prep:
            def __init__(self, df):
                self.df = df

            @classmethod
            def load(cls, path):
                return cls(pd.read_csv(path))

            @staticmethod
            def scale(X):
                return StandardScaler().fit_transform(X)

            @property
            def features(self):
                return self.scale(self.df)

        train, test = train_test_split(Prep.load("a.csv").features)
        """), {("return StandardScaler().fit_transform(X)", "PG001")})
        self.assertEqual(findings("""
        class Prep:
            @staticmethod
            def scale(X):
                return StandardScaler().fit_transform(X)

        train, test = train_test_split(Prep.scale(pd.read_csv("a.csv")))
        """), {("return StandardScaler().fit_transform(X)", "PG001")})

    def test_dataclass_fields(self):
        self.assertEqual(findings("""
        from dataclasses import dataclass

        @dataclass
        class Split:
            train: object
            test: object
            name: str = "holdout"

        def make(df):
            train, test = train_test_split(df)
            return Split(train, test=test)

        split = make(pd.read_csv("a.csv"))
        StandardScaler().fit(split.train)
        StandardScaler().fit(split.test)
        """), {("StandardScaler().fit(split.test)", "PG002")})

    def test_callable_objects(self):
        self.assertEqual(findings("""
        class Scale:
            def __call__(self, X):
                return StandardScaler().fit_transform(X)

        class Prep:
            def __init__(self):
                self.step = Scale()

            def run(self, X):
                return self.step(X)

        train, test = train_test_split(Prep().run(pd.read_csv("a.csv")))
        """), {("return StandardScaler().fit_transform(X)", "PG001")})

    def test_unknown_decorator_is_not_followed(self):
        self.assertEqual(findings("""
        class Prep:
            @register
            def scale(self, X):
                return StandardScaler().fit_transform(X)

        train, test = train_test_split(Prep().scale(pd.read_csv("a.csv")))
        """), set())

    def test_class_body_does_not_change_module_names(self):
        self.assertEqual(findings("""
        X = StandardScaler().fit_transform(pd.read_csv("a.csv"))

        class Config:
            X = "features"

            def train_test_split(self):
                pass

        train, test = train_test_split(X)
        """), {('X = StandardScaler().fit_transform(pd.read_csv("a.csv"))', "PG001")})

    def test_classes_in_other_files(self):
        files = {
            "pyproject.toml": "",
            "lib/__init__.py": "",
            "lib/base.py": """\
                from sklearn.preprocessing import StandardScaler
                class Base:
                    def scale(self, X):
                        return StandardScaler().fit_transform(X)
                """,
            "lib/prep.py": """\
                from .base import Base
                class Prep(Base):
                    def run(self, X):
                        return self.scale(X)
                """,
            "main.py": """\
                import pandas as pd
                from sklearn.model_selection import train_test_split
                from lib.prep import Prep
                train, test = train_test_split(Prep().run(pd.read_csv("a.csv")))
                """,
        }
        self.assertEqual(project_findings(files), {("lib/base.py", 4, "PG001")})
        files["main.py"] = files["main.py"].replace("from lib.prep import Prep", "import lib.prep").replace(
            "Prep().", "lib.prep.Prep().")
        self.assertEqual(project_findings(files), {("lib/base.py", 4, "PG001")})


class ModelTests(unittest.TestCase):
    def test_models_kept_on_self_are_told_apart(self):
        source = """
        class Trainer:
            def __init__(self, df):
                parts = train_test_split(df.drop(columns=["y"]), df["y"])
                self.X_train, self.X_test, self.y_train, self.y_test = parts
                self.rf = RandomForestClassifier()
                self.lr = LogisticRegression()

            def fit(self):
                self.rf.fit(self.X_train, self.y_train)
                self.lr.fit(self.X_train, self.y_train)

            def compare(self):
                print(accuracy_score(self.y_test, self.rf.predict(self.X_test)))
                print(accuracy_score(self.y_test, self.{}.predict(self.X_test)))

        t = Trainer(pd.read_csv("a.csv"))
        t.fit()
        t.compare()
        """
        self.assertEqual(findings(source.format("lr")), {("t.compare()", "PG006")})
        self.assertEqual(findings(source.format("rf")), set())

    def test_fit_on_all_rows_then_scored_on_held_out_rows(self):
        self.assertEqual(findings("""
        class Trainer:
            def __init__(self, X, y):
                self.X, self.y = X, y
                self.model = LogisticRegression()

            def train(self):
                self.model.fit(self.X, self.y)

            def evaluate(self):
                X_train, X_test, y_train, y_test = train_test_split(self.X, self.y)
                return self.model.score(X_test, y_test)

        df = pd.read_csv("a.csv")
        t = Trainer(df[["a"]], df["y"])
        t.train()
        t.evaluate()
        """), {("return self.model.score(X_test, y_test)", "PG005")})

    def test_hand_written_models_still_count_as_models(self):
        source = """
        class Nearest:
            def __init__(self, k):
                self.k = k

            def fit(self, X, y):
                self.X, self.y = X, y

            def predict(self, X):
                out = []
                for row in X:
                    out.append(self.y[0])
                return out

        df = pd.read_csv("a.csv")
        X_train, X_test, y_train, y_test = train_test_split(df[["a"]], df["y"])
        a, b = Nearest(1), Nearest(3)
        a.fit(X_train, y_train)
        b.fit(X_train, y_train)
        print(accuracy_score(y_test, a.predict(X_test)))
        print(accuracy_score(y_test, {}.predict(X_test)))
        """
        self.assertEqual(findings(source.format("b")),
                         {("print(accuracy_score(y_test, b.predict(X_test)))", "PG006")})
        self.assertEqual(findings(source.format("a")), set())

    def test_the_result_of_fit_is_the_same_model(self):
        self.assertEqual(findings("""
        class Trainer:
            def __init__(self, df):
                self.df = df
                self.models = {"rf": RandomForestClassifier()}

            def evaluate(self, name):
                X_train, X_test, y_train, y_test = train_test_split(self.df[["a"]], self.df["y"])
                learner = self.models[name]
                model = learner.fit(X_train, y_train)
                print(accuracy_score(y_test, model.predict(X_test)))
                print(learner.score(X_test, y_test))

        Trainer(pd.read_csv("a.csv")).evaluate("rf")
        """), set())

    def test_cross_validation_inside_a_method(self):
        self.assertEqual(findings("""
        class Tuner:
            def __init__(self, X, y):
                self.X = StandardScaler().fit_transform(X)
                self.y = y

            def tune(self):
                return GridSearchCV(LogisticRegression(), {}).fit(self.X, self.y)

        df = pd.read_csv("a.csv")
        Tuner(df[["a"]], df["y"]).tune()
        """), {("self.X = StandardScaler().fit_transform(X)", "PG004")})


SCALER = """
class MyScaler(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.mean_ = X.mean(axis=0)
        return self

    def transform(self, X):
        return X - self.mean_

df = pd.read_csv("a.csv")
"""
LEARNS = ("self.mean_ = X.mean(axis=0)", "PG003")
SKLEARN_BASE = IMPORTS + "from sklearn.base import BaseEstimator, TransformerMixin\n"


class TransformerTests(unittest.TestCase):
    def check(self, body, expected, scaler=SCALER):
        self.assertEqual(findings(scaler + textwrap.dedent(body), SKLEARN_BASE), expected)

    def test_fit_transform_before_the_split(self):
        self.check("""
        train, test = train_test_split(MyScaler().fit_transform(df))
        """, {LEARNS})

    def test_fit_and_transform_before_the_split(self):
        self.check("""
        scaler = MyScaler()
        scaler.fit(df)
        train, test = train_test_split(scaler.transform(df))
        """, {LEARNS})

    def test_fit_before_and_transform_after_the_split(self):
        self.check("""
        scaler = MyScaler().fit(df)
        train, test = train_test_split(df)
        train = scaler.transform(train)
        """, {LEARNS})

    def test_fit_before_the_split_and_never_used(self):
        self.check("""
        scaler = MyScaler().fit(df)
        train, test = train_test_split(df)
        """, set())

    def test_refit_on_training_rows(self):
        self.check("""
        scaler = MyScaler().fit(df)
        train, test = train_test_split(df)
        train = scaler.fit(train).transform(train)
        test = scaler.transform(test)
        """, set())

    def test_fit_on_training_rows(self):
        self.check("""
        train, test = train_test_split(df)
        scaler = MyScaler()
        train = scaler.fit_transform(train)
        test = scaler.transform(test)
        """, set())

    def test_wrapped_preprocessor(self):
        scaler = """
class Wrapped:
    def __init__(self):
        self.scaler = StandardScaler()

    def fit(self, X):
        self.scaler.fit(X)
        return self

    def transform(self, X):
        return self.scaler.transform(X)

df = pd.read_csv("a.csv")
"""
        self.check("""
        scaler = Wrapped().fit(df)
        train, test = train_test_split(df)
        train = scaler.transform(train)
        """, {("self.scaler.fit(X)", "PG001")}, scaler)
        self.check("""
        train, test = train_test_split(df)
        scaler = Wrapped().fit(train)
        train, test = scaler.transform(train), scaler.transform(test)
        """, set(), scaler)

    def test_stateless_transformer(self):
        self.check("""
        train, test = train_test_split(Ratio().fit_transform(df))
        """, set(), """
class Ratio(TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.assign(r=X["a"] / X["b"])

df = pd.read_csv("a.csv")
""")


class LimitTests(unittest.TestCase):
    def test_methods_never_called_are_still_checked_alone(self):
        method = """
            def prepare(self, df):
                X = StandardScaler().fit_transform(df)
                return train_test_split(X)
        """
        expected = {("X = StandardScaler().fit_transform(df)", "PG001")}
        for use in ("", "\nTrainer()\n", "\nmake(Trainer)\n"):
            with self.subTest(use=use):
                self.assertEqual(findings("class Trainer:" + textwrap.indent(
                    textwrap.dedent(method), "    ") + use), expected)

    def test_recursive_methods_and_self_references_terminate(self):
        self.assertEqual(findings("""
        class Node:
            def __init__(self, parent=None):
                self.me = self
                self.child = Node(self)

            def walk(self, X):
                self.me.me.walk(X)
                self["k"] = X
                return StandardScaler().fit_transform(X)

        class Loop(Loop):
            pass

        class A(B): pass
        class B(A): pass

        Loop().walk(1)
        B().walk(1)
        train, test = train_test_split(Node().walk(pd.read_csv("a.csv")))
        """), {("return StandardScaler().fit_transform(X)", "PG001")})

    def test_a_class_that_inherits_a_preprocessor_is_one(self):
        self.assertEqual(findings("""
        class Scaler(StandardScaler):
            label = "ours"

        class Own(StandardScaler):
            def fit_transform(self, X):
                return X

        X = Scaler().fit_transform(pd.read_csv("a.csv"))
        Z = Own().fit_transform(pd.read_csv("b.csv"))
        X_train, X_test, Z_train, Z_test = train_test_split(X, Z)
        """), {('X = Scaler().fit_transform(pd.read_csv("a.csv"))', "PG001")})

    def test_extreme_nesting_in_an_uncalled_method_is_an_error_not_a_crash(self):
        source = "class A:\n    def f(self):\n        return " + "+".join(["1"] * 900) + "\n"
        with Project({"main.py": source}) as project:
            status, _, stderr = project.run("main.py")
        self.assertEqual(status, 2)
        self.assertIn("too deeply nested to analyze", stderr)

    def test_deep_method_chains_stay_fast(self):
        methods = "".join(
            f"    def m{n}(self, X):\n" + f"        X = self.m{n + 1}(X)\n" * 10 + "        return X\n"
            for n in range(12))
        started = time.perf_counter()
        findings("class Deep:\n" + methods + "\nDeep().m0(pd.read_csv('a.csv'))\n")
        self.assertLess(time.perf_counter() - started, 5)


if __name__ == "__main__":
    unittest.main()
