import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from pipeguard.cli import main, scan
from pipeguard.fixes import fix_source, write_atomically


HEADER = """\
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("data.csv")
X = df.drop(columns=["y"])
y = df["y"]
"""
SPLIT = "X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)\n"


class FixCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "pyproject.toml").write_text("")
        self.path = self.root / "train.py"

    def fix(self, body, header=HEADER):
        source = header + body
        self.path.write_text(source, encoding="utf-8")
        fixed, codes = fix_source(self.path, source, lambda text: scan(self.path, source=text))
        self.assertTrue(fixed.startswith(header) or "make_pipeline" in fixed, fixed)
        return fixed[len(header):] if fixed.startswith(header) else fixed, codes

    def fixes(self, body, expected, code="PG001", header=HEADER):
        fixed, codes = self.fix(body, header)
        self.assertEqual(fixed, expected)
        self.assertEqual(codes, [code])

    def refuses(self, body, header=HEADER):
        source = header + body
        fixed, codes = self.fix(body, header)
        self.assertEqual((fixed, codes), (body, []), source)
        self.assertTrue(scan(self.path, source=source)[0], "the case must have a finding")

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = main([*arguments, str(self.path)])
        return status, out.getvalue(), err.getvalue()


class MoveAfterSplitTests(FixCase):
    def test_anonymous_scaler(self):
        self.fixes(
            "X = StandardScaler().fit_transform(X)\n" + SPLIT,
            SPLIT + "scaler = StandardScaler()\nX_train = scaler.fit_transform(X_train)\n"
            "X_test = scaler.transform(X_test)\n")

    def test_named_scaler_new_name_and_later_rebinding(self):
        self.fixes(
            "sc = StandardScaler()\nXs = sc.fit_transform(X)  # scale\n\nprint(X.shape)\n"
            "a, b, c, d = train_test_split(\n    Xs, y,  # both\n    stratify=y)\n"
            "Xs = sc.transform(X)\nprint(Xs)\n",
            "sc = StandardScaler()\n\nprint(X.shape)\n"
            "a, b, c, d = train_test_split(\n    X, y,  # both\n    stratify=y)\n"
            "a = sc.fit_transform(a)  # scale\nb = sc.transform(b)\n"
            "Xs = sc.transform(X)\nprint(Xs)\n")

    def test_expression_input(self):
        self.fixes(
            "Xs = StandardScaler().fit_transform(df.drop('y', axis=1))\n"
            "a, b = train_test_split(Xs)\n",
            "a, b = train_test_split(df.drop('y', axis=1))\nscaler = StandardScaler()\n"
            "a = scaler.fit_transform(a)\nb = scaler.transform(b)\n")

    def test_fit_then_transform(self):
        after = ("a, b = train_test_split(X)\na = sc.fit_transform(a)\nb = sc.transform(b)\n")
        self.fixes("sc = StandardScaler()\nsc.fit(X)\nXs = sc.transform(X)\n"
                   "a, b = train_test_split(Xs)\n", "sc = StandardScaler()\n" + after)
        self.fixes("sc = StandardScaler().fit(X)\nXs = sc.transform(X)\n"
                   "a, b = train_test_split(Xs)\n", "sc = StandardScaler()\n" + after)
        self.fixes("Xs = StandardScaler().fit(X).transform(X)\na, b = train_test_split(Xs)\n",
                   "a, b = train_test_split(X)\nscaler = StandardScaler()\n"
                   "a = scaler.fit_transform(a)\nb = scaler.transform(b)\n")

    def test_inside_function_and_unused_name(self):
        self.fixes(
            "scaler = None\ndef run(X, y):\n    X = StandardScaler().fit_transform(X)\n    "
            + SPLIT + "    return X_train\nrun(X, y)\n",
            "scaler = None\ndef run(X, y):\n    " + SPLIT
            + "    scaler_2 = StandardScaler()\n    X_train = scaler_2.fit_transform(X_train)\n"
            "    X_test = scaler_2.transform(X_test)\n    return X_train\nrun(X, y)\n")

    def test_two_steps_keep_their_order(self):
        fixed, codes = self.fix(
            "a = StandardScaler()\nb = StandardScaler()\nX = a.fit_transform(X)\n"
            "X = b.fit_transform(X)\nl, r = train_test_split(X)\n")
        self.assertEqual(codes, ["PG001", "PG001"])
        self.assertEqual(fixed, (
            "a = StandardScaler()\nb = StandardScaler()\nl, r = train_test_split(X)\n"
            "l = a.fit_transform(l)\nr = a.transform(r)\n"
            "l = b.fit_transform(l)\nr = b.transform(r)\n"))

    def test_refusals(self):
        scale = "X = StandardScaler().fit_transform(X)\n"
        for name, body in {
            "used after": scale + SPLIT + "print(X[0])\n",
            "used between": scale + "print(X[0])\n" + SPLIT,
            "changed between": "Xs = StandardScaler().fit_transform(X)\nX['z'] = 1\n"
                               "a, b = train_test_split(Xs)\n",
            "unknown call between": scale + "helper()\n" + SPLIT,
            "used in a function": "def show():\n    print(X)\n" + scale + SPLIT,
            "used in a lambda": "show = lambda: X\n" + scale + SPLIT,
            "in a loop": "for i in range(3):\n    " + scale + "    " + SPLIT,
            "dynamic names": scale + SPLIT + "print(globals())\n",
            "code in a string": scale + SPLIT + "df.eval('a + @X')\n",
            "encoder may fail on unseen categories":
                "X = OneHotEncoder().fit_transform(X)\n" + SPLIT,
            "vocabulary can shrink": "X = TfidfVectorizer().fit_transform(df['text'])\n" + SPLIT,
            "components can shrink": "X = PCA(0.9).fit_transform(X)\n" + SPLIT,
            "option not known to be safe": "X = StandardScaler(copy=False).fit_transform(X)\n" + SPLIT,
            "stratified on it": scale + SPLIT.replace("random_state=0", "stratify=X[:, 0]"),
            "split again": scale + SPLIT + "c, d = train_test_split(X)\n",
            "underscore targets": scale + "X_train, _, y_train, _ = train_test_split(X, y)\n",
            "result not unpacked": scale + "parts = train_test_split(X, y)\n",
            "other branch": "if len(df):\n    " + scale + SPLIT,
            "same line": scale[:-1] + "; print(1)\n" + SPLIT,
            "shadowed class": "class StandardScaler(StandardScaler):\n    pass\n" + scale + SPLIT,
            "star import": "from tools import *\n" + scale + SPLIT,
            "scaler from elsewhere": "sc = StandardScaler()\nif len(df):\n    sc = PCA()\n"
                                     "X = sc.fit_transform(X)\n" + SPLIT,
            "changes the frame in the split call": "X = StandardScaler().fit_transform(df)\n"
                "a, b, c, d = train_test_split(X, df.pop('y'))\n",
            "would report another rule": scale + SPLIT + "cross_val_score(m, X_train, y_train)\n",
        }.items():
            with self.subTest(name):
                self.refuses(body)

    def test_refuses_when_another_file_imports_the_module(self):
        (self.root / "app.py").write_text("from train import X_scaled\n")
        self.refuses("X_scaled = StandardScaler().fit_transform(X)\n"
                     "a, b = train_test_split(X_scaled)\n")

    def test_suppressed_finding_is_left_alone(self):
        body = "X = StandardScaler().fit_transform(X)  # pipeguard: ignore\n" + SPLIT
        self.assertEqual(self.fix(body), (body, []))


class TransformTestTests(FixCase):
    def test_second_fit_becomes_transform(self):
        body = SPLIT + ("sc = StandardScaler()\nX_train = sc.fit_transform(X_train)\n"
                        "X_test = sc.fit_transform(X_test)  # test\n")
        self.fixes(body, body.replace("fit_transform(X_test)", "transform(X_test)"), "PG002")

    def test_vectorizer(self):
        body = SPLIT + ("v = TfidfVectorizer(min_df=2)\nv.fit(X_train['t'])\n"
                        "b = v.fit_transform(X_test['t'])\n")
        self.fixes(body, body.replace("v.fit_transform", "v.transform"), "PG002")

    def test_wrapped_columns_and_matching_steps(self):
        body = SPLIT + (
            "cols = ['a']\nsc = StandardScaler()\nX_train = X_train.fillna(0)\n"
            "X_test = X_test.fillna(0)\nX_train[cols] = sc.fit_transform(X_train[cols])\n"
            "print(X_test.shape)\nX_test[cols] = sc.fit_transform(X_test[cols])\n")
        self.fixes(body, body.replace("sc.fit_transform(X_test", "sc.transform(X_test"), "PG002")

    def test_refusals(self):
        fit = "X_train = sc.fit_transform(X_train)\n"
        bad = "X_test = sc.fit_transform(X_test)\n"
        start = SPLIT + "sc = StandardScaler()\n"
        for name, body in {
            "never fitted on train": start + bad,
            "fitted on something else": start + "sc.fit(y_train)\n" + bad,
            "refitted in between": start + fit + "sc.fit(y_train)\n" + bad,
            "different scalers": start + fit + "sc = StandardScaler()\n" + bad,
            "test changed": start + fit + "X_test = X_test.fillna(0)\n" + bad,
            "different columns": start + "X_train = sc.fit_transform(X_train[['a']])\n"
                                         "X_test = sc.fit_transform(X_test[['b']])\n",
            "columns changed": start + "c = ['a']\nX_train = sc.fit_transform(X_train[c])\n"
                                       "c = ['b']\nX_test = sc.fit_transform(X_test[c])\n",
            "conditional": start + fit + "if len(df):\n    " + bad,
            "unseen categories": SPLIT + "sc = OneHotEncoder()\n" + fit + bad,
            "other split": start + "a, b = train_test_split(X)\na = sc.fit_transform(a)\n" + bad,
        }.items():
            with self.subTest(name):
                self.refuses(body)


class PipelineTests(FixCase):
    def test_scaler_moves_into_pipeline(self):
        fixed, codes = self.fix(
            "Xs = StandardScaler().fit_transform(X)\nmodel = LogisticRegression()\n"
            "print(cross_val_score(model, Xs, y, cv=5).mean())\n")
        self.assertEqual(codes, ["PG004"])
        marker = "import cross_val_score, train_test_split\n"
        self.assertEqual(fixed, HEADER.replace(
            marker, marker + "from sklearn.pipeline import make_pipeline\n") + (
            "model = LogisticRegression()\n"
            "print(cross_val_score(make_pipeline(StandardScaler(), model), X, y, cv=5).mean())\n"))

    def test_named_scaler_and_existing_import(self):
        header = HEADER + "from sklearn.pipeline import make_pipeline as mp\n"
        self.fixes(
            "sc = StandardScaler()\n# scale\nX = sc.fit_transform(X)\n"
            "s = cross_val_score(LogisticRegression(C=2), X=X, y=y)\n",
            "sc = StandardScaler()\n# scale\n"
            "s = cross_val_score(mp(sc, LogisticRegression(C=2)), X=X, y=y)\n", "PG004", header)

    def test_refusals(self):
        scale = "Xs = StandardScaler().fit_transform(X)\n"
        for name, body in {
            "used after": scale + "cross_val_score(m, Xs, y)\nm.fit(Xs, y)\n",
            "scaler used after": "sc = StandardScaler()\nXs = sc.fit_transform(X)\n"
                                 "cross_val_score(m, Xs, y)\nsc.transform(X)\n",
            "fit parameters": scale + "cross_val_score(m, Xs, y, fit_params={'a': 1})\n",
            "custom scorer": scale + "cross_val_score(m, Xs, y, scoring=score)\n",
            "in a loop": scale + "for m in models:\n    cross_val_score(m, Xs, y)\n",
            "comment would be lost": scale[:-1] + "  # note\n" + "cross_val_score(m, Xs, y)\n",
            "name taken": "def make_pipeline():\n    pass\n" + scale + "cross_val_score(m, Xs, y)\n",
        }.items():
            with self.subTest(name):
                self.refuses(body)


class CommandTests(FixCase):
    BODY = "X = StandardScaler().fit_transform(X)\n" + SPLIT

    def test_fix_preserves_bytes_outside_the_edit(self):
        text = "# -*- coding: latin-1 -*-\n# caf\xe9\n" + HEADER + "s = '\xe9'; \x0c\n" + self.BODY + "z = 1  "
        raw = text.replace("\n", "\r\n").encode("latin-1")
        self.path.write_bytes(raw)
        status, out, err = self.run_cli("--fix")
        self.assertEqual((status, out), (0, ""))
        self.assertIn("fixed 1 finding (PG001)", err)
        expected = text.replace(self.BODY, SPLIT + (
            "scaler = StandardScaler()\nX_train = scaler.fit_transform(X_train)\n"
            "X_test = scaler.transform(X_test)\n"))
        self.assertEqual(self.path.read_bytes(), expected.replace("\n", "\r\n").encode("latin-1"))

    def test_utf8_bom_wide_characters_and_no_final_newline(self):
        text = "\ufeff" + HEADER + "É = X\n\U0001f600 = 0\n".replace("\U0001f600", "ß") + (
            "a, b = train_test_split(StandardScaler().fit_transform(X))\n") + (
            "É = StandardScaler().fit_transform(É)\nç, b = train_test_split(É)")
        self.path.write_bytes(text.encode("utf-8"))
        self.run_cli("--fix")
        fixed = self.path.read_bytes().decode("utf-8")
        self.assertTrue(fixed.startswith("\ufeffimport"))
        self.assertTrue(fixed.endswith(
            "ç, b = train_test_split(É)\nscaler = StandardScaler()\n"
            "ç = scaler.fit_transform(ç)\nb = scaler.transform(b)"), fixed)

    def test_diff_writes_nothing(self):
        source = (HEADER + self.BODY).encode()
        self.path.write_bytes(source)
        status, out, _ = self.run_cli("--diff")
        self.assertEqual(status, 1)
        self.assertEqual(self.path.read_bytes(), source)
        self.assertIn("-X = StandardScaler().fit_transform(X)\n", out)
        self.assertIn("+X_test = scaler.transform(X_test)\n", out)

    def test_ignored_code_is_not_fixed(self):
        source = (HEADER + self.BODY).encode()
        self.path.write_bytes(source)
        self.run_cli("--fix", "--ignore", "PG001")
        self.assertEqual(self.path.read_bytes(), source)

    def test_unfixable_file_is_byte_identical(self):
        source = (HEADER + self.BODY + "print(X)\r\n").encode()
        self.path.write_bytes(source)
        status, out, _ = self.run_cli("--fix")
        self.assertEqual(status, 1)
        self.assertIn("PG001", out)
        self.assertEqual(self.path.read_bytes(), source)


class ReviewRegressionTests(FixCase):
    """Rewrites that ran, or were reported as fixed, but broke the script."""

    SCALE = "Xs = StandardScaler().fit_transform(X)\n"
    RANGE = ("from sklearn.preprocessing import MinMaxScaler\nimport numpy as np\n"
             "Xs = MinMaxScaler().fit_transform(X)\n")
    PARTS = "X_train, X_test = train_test_split(Xs)\n"

    def test_first_part_is_not_the_training_part(self):
        for body in (
            self.SCALE + "X_test, X_train = train_test_split(Xs, test_size=0.8)\n",
            self.SCALE + "X_train, y_train, X_test, y_test = train_test_split(Xs, y)\n",
            self.SCALE + "a, b, c, d = train_test_split(Xs, y)\nLogisticRegression().fit(b, d)\n",
            self.SCALE + "Xte, Xtr = train_test_split(Xs, test_size=0.8)\n",
            "X_te, X_tr = train_test_split(X, test_size=0.8)\nsc = StandardScaler()\n"
            "X_te = sc.fit_transform(X_te)\nX_tr = sc.fit_transform(X_tr)\n",
        ):
            with self.subTest(body):
                self.refuses(body)

    def test_test_rows_outside_the_range_of_a_min_max_scaler(self):
        for name, body in {
            "NMF": "from sklearn.decomposition import NMF\n" + self.RANGE + self.PARTS
                   + "NMF(2).fit(X_train).transform(X_test)\n",
            "square root": self.RANGE + self.PARTS + "b = np.sqrt(X_test)\n",
            "power": self.RANGE + self.PARTS + "b = X_test ** 0.5\n",
            "function passed on": self.RANGE + self.PARTS + "b = pd.DataFrame(X_test).apply(np.log)\n",
            "bins": self.RANGE + self.PARTS + "b = (X_test * 10).astype(int)\n",
            "assertion": self.RANGE + self.PARTS + "assert X_test.min() >= 0\n",
            "box-cox": "from sklearn.preprocessing import PowerTransformer\n" + self.RANGE
                       + self.PARTS + "PowerTransformer(method='box-cox').fit(X_train)\n",
        }.items():
            with self.subTest(name):
                self.refuses(body)

    def test_min_max_scaler_is_still_fixed_when_nothing_needs_its_range(self):
        for body in (
            self.RANGE + self.PARTS + "rmse = np.sqrt(mean_squared_error(a, b))\nz = X_test ** 2\n",
            "from sklearn.decomposition import NMF\n"
            + self.RANGE.replace("MinMaxScaler()", "MinMaxScaler(clip=True)") + self.PARTS,
        ):
            with self.subTest(body):
                self.assertEqual(self.fix(body)[1], ["PG001"])

    def test_second_fit_saw_other_columns(self):
        start = "X_train, X_test = train_test_split(X)\nsc = StandardScaler()\n"
        both = "X_train = sc.fit_transform(X_train)\nX_test = sc.fit_transform(X_test)\n"
        step = "X_train = {0}(X_train{1})\nX_test = {0}(X_test{1})\n"
        for name, body in {
            "columns rebound": start + "c = ['a']\nX_train = X_train[c]\n"
                "X_train = sc.fit_transform(X_train)\nc = ['b']\nX_test = X_test[c]\n"
                "X_test = sc.fit_transform(X_test)\n",
            "columns changed in place": start + "c = ['a']\nX_train = sc.fit_transform(X_train[c])\n"
                "c.append('b')\nX_test = sc.fit_transform(X_test[c])\n",
            "dummies": start + step.format("pd.get_dummies", "") + both,
            "own helper": "def clean(d):\n    return d\n" + start + step.format("clean", "") + both,
            "encoder fitted twice": start + "e = OneHotEncoder()\n"
                + step.format("e.fit_transform", "") + both,
            "empty columns dropped": start + "X_train = X_train.dropna(axis=1)\n"
                "X_test = X_test.dropna(axis=1)\n" + both,
            "empty columns dropped in the call": start + both.replace(
                "(X_train)", "(X_train.dropna(axis=1))").replace("(X_test)", "(X_test.dropna(axis=1))"),
            "columns chosen from the rows": start + both.replace(
                "(X_train)", "(X_train.loc[:, X_train.nunique() > 1])").replace(
                "(X_test)", "(X_test.loc[:, X_test.nunique() > 1])"),
        }.items():
            with self.subTest(name):
                self.refuses(body)

    def test_same_columns_on_both_sides_are_still_fixed(self):
        body = ("import numpy as np\nX_train, X_test = train_test_split(X)\nsc = StandardScaler()\n"
                "X_train = np.log1p(X_train.drop(columns=['a']).dropna())\n"
                "X_test = np.log1p(X_test.drop(columns=['a']).dropna())\n"
                "X_train = sc.fit_transform(X_train)\nLogisticRegression().fit(X_train, y)\n"
                "X_test = sc.fit_transform(X_test)\n")
        self.fixes(body, body.replace("sc.fit_transform(X_test)", "sc.transform(X_test)"), "PG002")

    def test_variable_reached_without_its_name(self):
        for tail in ("g = globals\nprint(g()['Xs'])\n",
                     "import sys\nprint(sys.modules['__main__'].Xs)\n",
                     "import dill\ndill.dump_session('s.pkl')\n"):
            with self.subTest(tail):
                self.refuses(self.SCALE + self.PARTS + tail)

    def test_container_that_cannot_be_split(self):
        # h5py datasets raise TypeError for the shuffled rows of train_test_split.
        self.refuses("import h5py\nX = h5py.File('x.h5')['X']\n" + self.SCALE + self.PARTS)

    def test_other_ways_to_import_the_module(self):
        for text in ("try: from train import Xs\nexcept ImportError: pass\n",
                     "from \\\n    train import Xs\n",
                     "import importlib\nm = importlib.import_module('train')\n",
                     "import runpy\nv = runpy.run_path('train.py')['Xs']\n"):
            with self.subTest(text):
                (self.root / "app.py").write_text(text)
                self.refuses(self.SCALE + self.PARTS)
        (self.root / "app.py").unlink()
        for source in ('["%run ./train.py\\n", "Xs"]', '"import os\\nfrom train import Xs"'):
            with self.subTest(source):  # notebooks on one line, as some tools write them
                (self.root / "a.ipynb").write_text(
                    '{"cells":[{"cell_type":"code","source":' + source + "}]}")
                self.refuses(self.SCALE + self.PARTS)
        (self.root / "app.py").write_text("from pkg import Xs\n")
        (self.root / "pkg").mkdir()
        self.path = self.root / "pkg" / "__init__.py"
        self.refuses(self.SCALE + self.PARTS)


class FileTests(FixCase):
    BODY = "X = StandardScaler().fit_transform(X)  # scale\n# note\na, b = train_test_split(X)\n"

    def fixed_bytes(self, raw, *arguments):
        self.path.write_bytes(raw)
        self.run_cli("--fix", *arguments)
        return self.path.read_bytes()

    def test_lone_carriage_return_is_refused(self):
        # It shifts the comment lines: "# note" replaced "# scale".
        for raw in ((HEADER + "s = '''a\rb'''\n" + self.BODY).encode(),
                    (HEADER + self.BODY).replace("\n", "\r").encode()):
            self.assertEqual(self.fixed_bytes(raw), raw)

    def test_new_lines_end_like_the_line_above(self):
        body = self.BODY.replace("\n", "\r\n").encode()
        self.assertTrue(self.fixed_bytes(HEADER.encode() + body).endswith(
            b"scaler = StandardScaler()\r\na = scaler.fit_transform(a)  # scale\r\n"
            b"b = scaler.transform(b)\r\n"))

    def test_diff_has_the_bytes_of_the_file(self):
        raw = ("# coding: latin-1\n" + HEADER + self.BODY + "s = '\xe9'\n").encode("latin-1")
        self.path.write_bytes(raw)
        run = subprocess.run([sys.executable, "-m", "pipeguard", "--diff", str(self.path)],
                             capture_output=True, cwd=Path(__file__).parent.parent)
        self.assertIn(b" s = '\xe9'\n", run.stdout)
        # Applying the patch by hand gives what --fix writes.
        result, old = [], raw.splitlines(keepends=True)
        position = 0
        for line in run.stdout.splitlines(keepends=True)[2:]:
            if line.startswith(b"@@"):
                start = int(line.split()[1][1:].split(b",")[0]) - 1
                result += old[position:start]
                position = start
            elif line[:1] == b"+":
                result.append(line[1:])
            else:
                self.assertEqual(old[position], line[1:])
                position += 1
                result += [line[1:]] * (line[:1] == b" ")
        self.assertEqual(b"".join(result + old[position:]), self.fixed_bytes(raw))

    def test_write_is_atomic(self):
        raw = (HEADER + self.BODY).encode()
        self.path.write_bytes(raw)
        self.path.chmod(0o750)
        with mock.patch("pipeguard.fixes.os.replace", side_effect=OSError("disk full")):
            status, _, err = self.run_cli("--fix")
        self.assertEqual((status, self.path.read_bytes()), (2, raw))
        self.assertIn("disk full", err)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["pyproject.toml", "train.py"])
        self.run_cli("--fix")
        self.assertNotEqual(self.path.read_bytes(), raw)
        if os.name == "posix":
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o750)

    @unittest.skipIf(os.name == "nt", "symbolic links need a privilege on Windows")
    def test_symbolic_link_is_kept(self):
        real = self.root / "real.py"
        real.write_text(HEADER + self.BODY)
        self.path.symlink_to(real)
        self.run_cli("--fix")
        self.assertTrue(self.path.is_symlink())
        self.assertIn("scaler.transform(b)", real.read_text())

    def test_file_changed_during_the_fix_is_not_overwritten(self):
        self.path.write_text("edited")
        with self.assertRaises(ValueError):
            write_atomically(self.path, b"original", b"fixed")
        self.assertEqual(self.path.read_text(), "edited")

    def test_second_run_changes_nothing(self):
        once = self.fixed_bytes((HEADER + self.BODY).encode())
        self.assertEqual(self.fixed_bytes(once), once)


class HintTests(FixCase):
    def hints(self, body, header=HEADER):
        self.path.write_text(header + body, encoding="utf-8")
        _, out, _ = self.run_cli("--hints")
        return [line for line in out.splitlines() if line.startswith("    hint: ")]

    def test_hints_use_names_from_the_code(self):
        for body, words in {
            "sc = StandardScaler()\nXs = sc.fit_transform(X)\na, b = train_test_split(Xs)\n":
                ("split X first", "sc.fit_transform", "sc.transform"),
            "a, b = train_test_split(pd.get_dummies(X))\n": ("OneHotEncoder", "handle_unknown"),
            SPLIT + "s = StandardScaler()\ns.fit(X_test)\n": ("s.transform(X_test)",),
            "a, b = train_test_split(X.fillna(X.median()))\n": ("X.median()", 'strategy="median"'),
            "Xs = StandardScaler().fit_transform(X)\ncross_val_score(m, Xs, y)\n":
                ("make_pipeline(StandardScaler(), model)", "X"),
            # LabelEncoder cannot be a pipeline step.
            "from sklearn.preprocessing import LabelEncoder\nle = LabelEncoder()\n"
            "X['a'] = le.fit_transform(X['a'])\ncross_val_score(m, X, y)\n": ("OrdinalEncoder(",),
        }.items():
            with self.subTest(body):
                (hint,) = self.hints(body)
                for word in words:
                    self.assertIn(word, hint)

    def test_hints_that_would_have_misled(self):
        for body, words, absent in (
            # scale is a function: it cannot be fitted once and applied twice.
            ("from sklearn.preprocessing import scale\nX = scale(X)\n" + SPLIT,
             "one fitted StandardScaler()", "fitted scale"),
            # The other columns must stay in the features.
            ("X['a'] = StandardScaler().fit_transform(X[['a']])\ncross_val_score(m, X, y)\n",
             "make_column_transformer((StandardScaler(), columns)", "pass it X[['a']]"),
            ("X = pd.get_dummies(X)\ncross_val_score(m, X, y)\n",
             "categorical columns)", "make_pipeline(OneHotEncoder"),
            ("from sklearn.model_selection import GridSearchCV\nXs = StandardScaler().fit_transform(X)\n"
             "GridSearchCV(LogisticRegression(), {'C': [1, 2]}).fit(Xs, y)\n",
             "logisticregression__C", None),
            ("X = X - X.mean()\n" + SPLIT, "a scaler in a Pipeline", "Imputer"),
            ("X['a'] = X['a'].fillna(X['a'].mode()[0])\n" + SPLIT,
             'strategy="most_frequent"', "scaler"),
        ):
            with self.subTest(body):
                (hint,) = self.hints(body)
                self.assertIn(words, hint)
                if absent:
                    self.assertNotIn(absent, hint)

    def test_every_rule_has_a_hint(self):
        from pipeguard.analyzer import Diagnostic
        from pipeguard.fixes import hint
        for number in range(1, 10):
            code = f"PG00{number}"
            self.assertTrue(hint("f(x)\n", Diagnostic(0, 1, 1, code, "")), code)
            self.assertTrue(hint("not python (\n", Diagnostic(0, 1, 1, code, "")), code)
        self.assertEqual(hint("", Diagnostic(0, 1, 1, "PG999", "")), "")

    def test_no_hints_by_default(self):
        self.path.write_text(HEADER + CommandTests.BODY)
        self.assertNotIn("hint:", self.run_cli()[1])


if __name__ == "__main__":
    unittest.main()
