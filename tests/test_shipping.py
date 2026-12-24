import contextlib
import io
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

import pipeguard
from pipeguard import report
from pipeguard.cli import main


LEAK = """\
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
X = StandardScaler().fit_transform(X)
a, b = train_test_split(X)
"""
HELPER = """\
from sklearn.preprocessing import StandardScaler


def build(frame):
    return StandardScaler().fit_transform(frame)
"""
CALLER = """\
from sklearn.model_selection import train_test_split
from features import build
a, b = train_test_split(build(X))
"""


class ReportTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(directory.name)
        self.root = Path(directory.name)

    def write(self, **files):
        for name, source in files.items():
            Path(name + ".py").write_text(source, encoding="utf-8")

    def run_cli(self, *arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = main(list(arguments))
        return status, stdout.getvalue(), stderr.getvalue()

    def sarif(self, *arguments, status=1):
        result, output, _ = self.run_cli("--format", "sarif", *arguments)
        self.assertEqual(result, status)
        return json.loads(output)["runs"][0]

    def test_text_is_the_default_and_output_writes_the_same_text(self):
        self.write(train=LEAK)
        expected = "train.py:3:5: PG001 fit_transform learns from data before it is split\n"
        self.assertEqual(self.run_cli("train.py"), (1, expected, ""))
        self.assertEqual(self.run_cli("--format", "text", "train.py"), (1, expected, ""))
        self.assertEqual(self.run_cli("--output", "out.txt", "train.py"), (1, "", ""))
        self.assertEqual(Path("out.txt").read_text(encoding="utf-8"), expected)

    def test_json_findings(self):
        self.write(train=LEAK)
        status, output, errors = self.run_cli("--format", "json", "train.py")
        self.assertEqual((status, errors), (1, ""))
        self.assertEqual(json.loads(output), {
            "tool": "pipeguard-ml", "version": pipeguard.__version__,
            "findings": [{
                "file": "train.py", "cell": None, "line": 3, "column": 5, "code": "PG001",
                "message": "fit_transform learns from data before it is split",
                "reached_from": None,
            }],
            "errors": [],
        })

    def test_json_names_the_entry_point_of_an_imported_finding(self):
        self.write(features=HELPER, train=CALLER)
        finding, = json.loads(self.run_cli("--format", "json", ".")[1])["findings"]
        self.assertEqual((finding["file"], finding["line"]), ("features.py", 5))
        self.assertEqual(finding["reached_from"], {"file": "train.py", "location": "line 3"})

    def test_ignored_rules_are_left_out_of_every_format(self):
        self.write(train=LEAK)
        for name in ("text", "json", "sarif"):
            with self.subTest(format=name):
                status, output, _ = self.run_cli("--format", name, "--ignore", "PG001", "train.py")
                self.assertEqual(status, 0)
                self.assertNotIn("train.py", output)

    def test_errors_still_give_a_complete_document(self):
        self.write(train=LEAK, broken="if\n")
        for arguments in ((".",), ("train.py", "missing.py")):
            with self.subTest(arguments=arguments):
                status, output, errors = self.run_cli("--format", "json", *arguments)
                self.assertEqual(status, 2)
                document = json.loads(output)
                self.assertEqual(len(document["findings"]), 1)
                self.assertEqual("".join(e + "\n" for e in document["errors"]), errors)
                run = self.sarif(*arguments, status=2)
                self.assertEqual(len(run["results"]), 1)
                invocation, = run["invocations"]
                self.assertFalse(invocation["executionSuccessful"])
                self.assertEqual(len(invocation["toolExecutionNotifications"]), 1)

    def test_unwritable_output_is_an_error(self):
        self.write(train=LEAK)
        status, output, errors = self.run_cli("--output", "missing/out.txt", "train.py")
        self.assertEqual((status, output), (2, ""))
        self.assertIn("missing", errors)

    def test_sarif_result(self):
        self.write(train=LEAK)
        run = self.sarif("train.py")
        result, = run["results"]
        location = result["locations"][0]["physicalLocation"]
        self.assertEqual(location["artifactLocation"]["uri"], "train.py")
        self.assertEqual(location["region"], {"startLine": 3, "startColumn": 5})
        rules = run["tool"]["driver"]["rules"]
        self.assertEqual(rules[result["ruleIndex"]]["id"], result["ruleId"])
        self.assertEqual(run["tool"]["driver"]["version"], pipeguard.__version__)
        self.assertTrue(run["invocations"][0]["executionSuccessful"])

    def test_clean_scan_lists_no_results(self):
        self.write(train="x = 1\n")
        self.assertEqual(self.sarif("train.py", status=0)["results"], [])

    def test_uris_are_relative_and_escaped_for_every_way_to_name_a_file(self):
        folder = Path("my models")
        folder.mkdir()
        (folder / "train #1.py").write_text(LEAK, encoding="utf-8")
        for argument in ("my models", ".", str(Path.cwd()), str(self.root)):
            with self.subTest(argument=argument):
                result, = self.sarif(argument)["results"]
                uri = result["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
                self.assertEqual(uri, "my%20models/train%20%231.py")

    def test_file_outside_the_working_directory_has_an_absolute_uri(self):
        self.write(train=LEAK)
        Path("inner").mkdir()
        os.chdir("inner")
        self.addCleanup(os.chdir, "..")
        result, = self.sarif("../train.py")["results"]
        uri = result["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        self.assertTrue(uri.startswith("file:///") and uri.endswith("/train.py"), uri)

    def test_columns_count_characters_not_bytes(self):
        self.write(train=LEAK.replace("X = ", 'é = "é"; X = '))
        result, = self.sarif("train.py")["results"]
        region = result["locations"][0]["physicalLocation"]["region"]
        self.assertEqual(region["startColumn"], len('é = "é"; X = ') + 1)

    def test_imported_finding_is_one_result_that_links_every_caller(self):
        self.write(features=HELPER, train=CALLER, evaluate="\n" + CALLER)
        result, = self.sarif(".")["results"]
        location = result["locations"][0]["physicalLocation"]
        self.assertEqual(location["artifactLocation"]["uri"], "features.py")
        related = [(r["id"], r["physicalLocation"]["artifactLocation"]["uri"],
                    r["physicalLocation"]["region"]["startLine"])
                   for r in result["relatedLocations"]]
        self.assertEqual(related, [(1, "evaluate.py", 4), (2, "train.py", 3)])
        self.assertIn("[evaluate.py, line 4](1), [train.py, line 3](2)", result["message"]["text"])

    def test_notebook_finding_states_the_cell_and_points_at_the_json_line(self):
        setup, learn = LEAK.splitlines(keepends=True)[:2], LEAK.splitlines(keepends=True)[2:]
        notebook = {
            "metadata": {"cells": [{"source": ["decoy\n"]}]},
            "cells": [
                {"cell_type": "markdown", "source": ["# \"notes\" [1] {\\\n"]},
                {"cell_type": "code", "source": setup, "outputs": [{"source": ["decoy\n"]}]},
                {"cell_type": "code", "metadata": {}, "source": ["%time\n", *learn]},
            ],
        }
        text = json.dumps(notebook, indent=1)
        Path("train.ipynb").write_text(text, encoding="utf-8")
        result, = self.sarif("train.ipynb")["results"]
        self.assertIn("(cell 3, line 2)", result["message"]["text"])
        location = result["locations"][0]
        self.assertEqual(location["logicalLocations"][0]["name"], "cell 3")
        line = location["physicalLocation"]["region"]["startLine"]
        self.assertIn("StandardScaler().fit_transform", text.splitlines()[line - 1])

    def test_notebook_source_stored_as_one_string(self):
        text = json.dumps({"cells": [{"cell_type": "code", "source": LEAK}]}, indent=1)
        Path("train.ipynb").write_text(text, encoding="utf-8")
        result, = self.sarif("train.ipynb")["results"]
        line = result["locations"][0]["physicalLocation"]["region"]["startLine"]
        self.assertIn("StandardScaler().fit_transform", text.splitlines()[line - 1])

    def test_fingerprint_survives_lines_added_above(self):
        def fingerprint():
            result, = self.sarif("train.py")["results"]
            return result["partialFingerprints"]
        self.write(train=LEAK)
        before = fingerprint()
        self.write(train="# a new comment\n\n" + LEAK)
        self.assertEqual(fingerprint(), before)


class FingerprintTests(unittest.TestCase):
    """Expected values are from github/codeql-action src/fingerprints.test.ts."""

    def check(self, text, expected):
        text = report.normalize(text)
        self.assertEqual([report.line_hash(text, number + 1) for number in range(len(expected))], expected)

    def test_matches_the_hash_github_computes(self):
        self.check("", ["c129715d7a2bc9a3:1"])
        self.check(" a\nb\n  \t\tc\n d", [
            "271789c17abda88f:1", "54703d4cd895b18:1", "180aee12dab6264:1", "a23a3dc5e078b07b:1",
        ])
        self.check(" hello; \t\nworld!!!\r\n\n\r  \t\tGreetings\r End\r\n", [
            "e9496ae3ebfced30:1", "fb7c023a8b9ccb3f:1", "ce8ba1a563dcdaca:1", "e20e36e16fcb0cc8:1",
            "b3edc88f2938467e:1", "c8e28b0b4002a3a0:1", "c129715d7a2bc9a3:1",
        ])

    def test_repeated_lines_are_numbered(self):
        self.check("Lorem ipsum dolor sit amet.\n" * 10, [
            *(f"a7f2ff13bc495cf2:{n}" for n in range(1, 7)),
            "a7f2ff1481e87703:1", "a9cf91f7bbf1862b:1", "55ec222b86bcae53:1", "cc97dc7b1d7d8f7b:1",
            "c129715d7a2bc9a3:1",
        ])


class MetadataTests(unittest.TestCase):
    def test_every_rule_is_described_once(self):
        self.assertEqual(list(report.RULES), [f"PG00{n}" for n in range(1, 10)])
        names = [rule[0] for rule in report.RULES.values()]
        self.assertEqual(len(set(names)), len(names))
        used = set()
        for path in Path(pipeguard.__file__).parent.glob("*.py"):
            used |= set(re.findall(r'"(PG\d{3})"', path.read_text(encoding="utf-8")))
        self.assertLessEqual(used, set(report.RULES))

    def test_version_option(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), self.assertRaises(SystemExit) as stop:
            main(["--version"])
        self.assertEqual(stop.exception.code, 0)
        self.assertEqual(stdout.getvalue(), f"pipeguard {pipeguard.__version__}\n")


if __name__ == "__main__":
    unittest.main()
