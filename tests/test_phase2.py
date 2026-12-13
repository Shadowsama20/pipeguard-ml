"""Additional regressions for Phase 2 analysis and declarative configuration."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest
from unittest.mock import patch

from pipeguard.cli import main


IMPORTS = ("from sklearn.preprocessing import StandardScaler as S\n"
           "from sklearn.model_selection import train_test_split as split, cross_val_score as cv\n")


class PhaseTwoTests(unittest.TestCase):
    def scan(self, source, *, config=None, options=(), default_config=False):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "case.py"
            path.write_text(IMPORTS + dedent(source).lstrip(), encoding="utf-8")
            config_path = root / (".pipeguard.json" if default_config else "project.json")
            if config is not None:
                config_path.write_text(config, encoding="utf-8")
            args = list(options)
            if config is not None and not default_config:
                args.extend(("--config", str(config_path)))
            out, err = io.StringIO(), io.StringIO()
            with patch("pipeguard.cli.Path.cwd", return_value=root), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                status = main([*args, str(path)])
            return status, out.getvalue(), err.getvalue()

    def assert_rule(self, result, rule, location):
        status, out, err = result
        self.assertEqual((status, err), (1, ""))
        self.assertIn(f"case.py:{location}: {rule}", out)

    def assert_clean(self, result):
        self.assertEqual(result, (0, "", ""))

    def test_straight_line_assignments(self):
        self.assert_rule(self.scan('''
            def preprocess(x):
                """Return features."""
                obj = S()
                obj = obj.fit(x)
                scaled = obj.transform(x)
                return scaled
            a, b = split(preprocess(data))
        '''), "PG001", "6:11")

    def test_standalone_local_fit_inside_helper(self):
        self.assert_rule(self.scan('''
            def preprocess(x):
                s = S()
                s.fit(x)
                return s.transform(x)
            a, b = split(preprocess(X))
        '''), "PG001", "5:5")

    def test_standalone_fit_helper_on_training_only(self):
        self.assert_clean(self.scan('''
            def preprocess(x):
                s = S()
                s.fit(x)
                return s.transform(x)
            a, b = split(X)
            Z = preprocess(a)
        '''))

    def test_helper_assignment_limit(self):
        source = "def preprocess(x):\n    scaler = S()\n"
        for i in range(8):
            source += f"    value{i} = x\n"
        source += "    return scaler.fit_transform(x)\na, b = split(preprocess(X))\n"
        # Unsupported helper shape; clean output here is a scope control,
        # not evidence that the snippet is free of leakage.
        self.assert_clean(self.scan(source))

    def test_helper_conditional_and_mutation_not_expanded(self):
        for source in ('''
            def preprocess(x):
                if flag:
                    return S().fit_transform(x)
                return x
            a, b = split(preprocess(X))
        ''', '''
            def preprocess(x):
                x[:] = S().fit_transform(x)
                return x
            a, b = split(preprocess(X))
        '''):
            with self.subTest(source=source):
                self.assert_clean(self.scan(source))

    def test_prefit_used_after_split(self):
        self.assert_rule(self.scan('''
            s = S().fit(X)
            a, b = split(X)
            alias = s
            model.fit(alias.transform(a), y)
        '''), "PG001", "3:5")

    def test_partial_fit_does_not_discard_previous_state(self):
        self.assert_rule(self.scan('''
            s = S().partial_fit(X)
            a, b = split(X)
            s.partial_fit(a)
            model.fit(s.transform(a), y)
        '''), "PG001", "3:5")

    def test_clean_partial_fit_on_training(self):
        self.assert_clean(self.scan('''
            a, b = split(X)
            s = S().partial_fit(a)
            s.partial_fit(a)
            s.transform(b)
        '''))

    def test_refit_discarded_state(self):
        self.assert_clean(self.scan('''
            s = S().fit(X)
            a, b = split(X)
            alias = s
            alias.fit(a)
            model.fit(s.transform(a), y)
            s.transform(b)
        '''))

    def test_calibration_frozen_estimator_not_cv(self):
        self.assert_clean(self.scan('''
            from sklearn.calibration import CalibratedClassifierCV as Cal
            from sklearn.frozen import FrozenEstimator
            z = S().fit_transform(calibration_data)
            Cal(estimator=FrozenEstimator(model)).fit(z, labels)
        '''))

    def test_pandas_reference_vs_related(self):
        self.assert_clean(self.scan('''
            Z = df.fillna(independent.median())
            cv(model, Z, y)
        '''))
        self.assert_rule(self.scan('''
            train, test = split(df)
            m = train.median()
            Z = train.fillna(m)
            cv(model, Z, y)
        '''), "PG004", "4:5")

    def test_project_config_without_flag(self):
        source = '''
            from project.validation import partition as holdout
            X = S().fit_transform(X)
            a, b = holdout(X, y, g)
        '''
        config = json.dumps({"index_splits": ["project.validation.partition"]})
        self.assert_rule(self.scan(source, config=config, default_config=True), "PG001", "4:5")
        self.assert_rule(self.scan(source, config=config), "PG001", "4:5")
        self.assert_clean(self.scan(source, config=config, default_config=True,
                                    options=("--no-config",)))
        # Opaque imported helpers remain opaque without a declared contract.
        self.assert_clean(self.scan(source))

    def test_config_and_cli_names_merge(self):
        result = self.scan('''
            from project.validation import partition
            from project.validation import secondary
            A = S().fit_transform(A)
            a, b = partition(A, y, groups)
            B = S().fit_transform(B)
            c, d = secondary(B, y, groups)
        ''', config=json.dumps({"index_splits": ["project.validation.partition"]}),
            options=("--index-split", "project.validation.secondary"))
        self.assert_rule(result, "PG001", "5:5")
        self.assertIn("case.py:7:5: PG001", result[1])

    def test_invalid_config_fails_closed(self):
        for config in ('{', '[]', '{"unknown": []}', '{"index_splits": "x.y"}',
                       '{"index_splits": [3]}', '{"index_splits": ["invalid"]}'):
            with self.subTest(config=config):
                status, out, err = self.scan('a, b = split(X)', config=config)
                self.assertEqual((status, out), (2, ""))
                self.assertIn("project.json", err)

    def test_missing_explicit_config(self):
        status, out, err = self.scan('a, b = split(X)', options=("--config", "not-present.json"))
        self.assertEqual((status, out), (2, ""))
        self.assertIn("not-present.json", err)


if __name__ == "__main__":
    unittest.main()
