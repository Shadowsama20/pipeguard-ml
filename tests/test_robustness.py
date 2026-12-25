"""Valid but unusual code must neither crash the analysis nor cut it short."""

import textwrap
import unittest

from test_classes import findings


FIT_THEN_SPLIT = """
    X = StandardScaler().fit_transform(X)
    return train_test_split(X, y)
"""
LEAK = {("X = StandardScaler().fit_transform(X)", "PG001")}


class UnusualCodeTests(unittest.TestCase):
    def test_split_without_positional_arguments(self):
        self.assertEqual(findings("""
        parts = train_test_split(**options)
        X_train, X_test = train_test_split()
        """), set())

    def test_len_is_known_at_module_level(self):
        # len(df) is a number, even though df holds a lag filled from later rows.
        self.assertEqual(findings("""
        df["lag"] = df["sales"].shift(1)
        df.fillna(method="bfill", inplace=True)
        order = np.random.permutation(len(df))
        test, train = order[:200], order[200:]
        model.fit(X[train], y[train])
        print(model.score(X[test], y[test]))
        """), set())


class FollowedCallTests(unittest.TestCase):
    """A return inside a nested scope or one case does not end the function being followed."""

    def check(self, start):
        body = "def main(X, y, kind):\n" + textwrap.indent(textwrap.dedent(start), "    ")
        self.assertEqual(findings(body + FIT_THEN_SPLIT + "main(X, y, kind)\n"), LEAK)

    def test_nested_function_and_class(self):
        self.check("""
        def helper(value):
            return value
        """)
        self.check("""
        async def helper(value):
            raise ValueError(value)
        """)
        self.check("""
        class Helper:
            def run(self):
                return self
        """)

    def test_match_statement(self):
        self.check("""
        match kind:
            case "none":
                return None
            case [first, *_] if first:
                raise ValueError(kind)
            case _:
                pass
        """)
        self.check("""
        match kind:
            case "none":
                return None
        """)

    def test_code_after_an_exhaustive_match_is_not_reached(self):
        self.assertEqual(findings("""
        def main(X, y, kind):
            match kind:
                case "none":
                    return None
                case _:
                    return y
            X = StandardScaler().fit_transform(X)
            return train_test_split(X, y)
        main(X, y, kind)
        """), set())

    def test_super_calls_the_parent_method(self):
        self.assertEqual(findings("""
        class Base:
            def prepare(self, X):
                return StandardScaler().fit_transform(X)

        class Child(Base):
            def prepare(self, X):
                return super().prepare(X)

        X_train, X_test = train_test_split(Child().prepare(X))
        """), {("return StandardScaler().fit_transform(X)", "PG001")})


if __name__ == "__main__":
    unittest.main()
