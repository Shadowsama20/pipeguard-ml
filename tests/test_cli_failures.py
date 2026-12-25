"""The command line with unreadable input, unwritable output and odd files."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from pipeguard.analyzer import Analyzer
from pipeguard.cli import main


ROOT = Path(__file__).resolve().parents[1]
LEAK = """\
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y)
"""


class FailureTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, name, content=LEAK):
        path = self.root / name
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
        return path

    def run_main(self, *arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = main([str(argument) for argument in arguments])
        return status, stdout.getvalue(), stderr.getvalue()

    def start(self, *arguments, **options):
        environment = {**os.environ, "PYTHONPATH": str(ROOT), **options.pop("env", {})}
        return subprocess.Popen([sys.executable, "-m", "pipeguard", *map(str, arguments)],
                                stderr=subprocess.PIPE, env=environment, **options)

    # Input

    def test_unreadable_files_do_not_stop_the_scan(self):
        self.write("a_codec.py", "# -*- coding: hex -*-\nx = 1\n")
        self.write("b_deep.ipynb", "[" * 200_000)
        self.write("c_null.py", b"x = 1\0")
        self.write("d_empty.ipynb", "")
        self.write("e_good.py")
        status, output, errors = self.run_main(self.root)
        self.assertEqual(status, 2)
        self.assertEqual(output.count("PG001"), 1)
        self.assertEqual(len(errors.splitlines()), 4, errors)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "needs named pipes")
    def test_internal_error_does_not_stop_the_scan(self):
        self.write("broken.py", "crash_here = 1\n")
        self.write("leaky.py")
        original = Analyzer.visit_Assign

        def visit_assign(analyzer, node):
            if getattr(node.targets[0], "id", "") == "crash_here":
                raise KeyError("bug")
            return original(analyzer, node)

        with mock.patch.object(Analyzer, "visit_Assign", visit_assign):
            status, output, errors = self.run_main(str(self.root))
        self.assertEqual(status, 2)
        self.assertIn("PG001", output)
        self.assertIn("internal error in pipeguard: KeyError", errors)

    def test_named_pipe_is_skipped_and_broken_links_are_reported(self):
        os.mkfifo(self.root / "pipe.py")
        os.symlink("loop.py", self.root / "loop.py")
        os.symlink("missing", self.root / "dangling.py")
        self.write("good.py")
        status, output, errors = self.run_main(self.root)
        self.assertEqual(status, 2)
        self.assertEqual(output.count("PG001"), 1)
        self.assertEqual(len(errors.splitlines()), 2, errors)

    @unittest.skipIf(os.name == "nt", "needs POSIX permissions")
    def test_folder_without_access(self):
        data = self.root / "data"
        (data / "inner").mkdir(parents=True)
        self.write("a.py", "import data\ndata.load()\n" + LEAK)
        (self.root / "later").mkdir()
        self.write("later/b.py")
        denied = PermissionError(13, "Permission denied", str(data))
        stat, scandir = os.stat, os.scandir

        def inside(path):
            return isinstance(path, (str, os.PathLike)) and str(data) + os.sep in str(path) + os.sep

        def no_stat(path, *args, **options):
            if inside(path) and str(path) != str(data):  # as for a user without access
                raise denied
            return stat(path, *args, **options)

        def no_list(path="."):
            if inside(path):
                raise denied
            return scandir(path)

        with mock.patch("os.stat", no_stat), mock.patch("os.scandir", no_list):
            status, output, errors = self.run_main(self.root)
        self.assertEqual(status, 2)
        self.assertIn("a.py:6:5: PG001", output)
        self.assertIn("b.py:4:5: PG001", output)
        self.assertEqual(len(errors.splitlines()), 1, errors)

    def test_shell_commands_in_a_notebook(self):
        cells = ["!pip install pandas \\\n    scikit-learn \\\n    numpy\nx = 1\n", LEAK,
                 "files = !ls *.csv\nif files:\n    a, b = %sql SELECT 'x' \\\n  FROM t\n"]
        self.write("a.ipynb", json.dumps({"cells": [
            {"cell_type": "code", "source": source} for source in cells]}))
        status, output, errors = self.run_main(self.root)
        self.assertEqual((status, errors), (1, ""))
        self.assertIn("a.ipynb:cell 2:4:5: PG001", output)

    # Output

    def test_closed_pipe_is_silent(self):
        for number in range(400):  # more text than a pipe holds
            self.write(f"{'long_name_' * 15}{number}.py")
        for options in ([], ["--hints"], ["--format", "json"], ["--format", "sarif"]):
            with self.subTest(options=options):
                process = self.start(self.root, *options, stdout=subprocess.PIPE)
                process.stdout.readline()
                process.stdout.close()
                errors = process.stderr.read()
                process.stderr.close()
                # One large write that the pipe took in part is not an error to Python.
                self.assertIn(process.wait(), (1, 2))
                self.assertEqual(errors, b"")

    @unittest.skipUnless(os.path.exists("/dev/full"), "needs /dev/full")
    def test_full_disk_is_an_error(self):
        path = self.write("a.py")
        for options in ([], ["--format", "json"]):
            with self.subTest(options=options), open("/dev/full", "w") as full:
                process = self.start(path, *options, stdout=full)
                errors = process.stderr.read()
                process.stderr.close()
                self.assertEqual(process.wait(), 2)
                self.assertNotIn(b"Traceback", errors)

    def test_names_outside_the_terminal_encoding(self):
        self.write("données.py")
        process = self.start(self.root, stdout=subprocess.PIPE, env={"PYTHONIOENCODING": "ascii"})
        output, errors = process.communicate()
        self.assertEqual((process.returncode, errors), (1, b""))
        self.assertIn(b"donn\\xe9es.py:4:5: PG001", output)

    # Fixes

    def test_failed_fix_keeps_the_file_and_scans_the_others(self):
        first, second = self.write("a.py"), self.write("b.py")
        with mock.patch("pipeguard.fixes.os.replace", side_effect=OSError(28, "disk full")):
            status, output, errors = self.run_main(self.root, "--fix")
        self.assertEqual(status, 2)
        self.assertEqual(output.count("PG001"), 2)
        self.assertEqual(errors.count("not fixed"), 2)
        self.assertEqual((first.read_text(), second.read_text()), (LEAK, LEAK))
        self.assertEqual(sorted(os.listdir(self.root)), ["a.py", "b.py"])

    @unittest.skipIf(os.name == "nt", "needs POSIX permissions and links")
    def test_fix_keeps_mode_and_link(self):
        path = self.write("real.txt")
        path.chmod(0o751)
        link = self.root / "link.py"
        link.symlink_to(path)
        self.assertEqual(self.run_main(link, "--fix")[0], 0)
        self.assertTrue(link.is_symlink())
        self.assertEqual(path.stat().st_mode & 0o777, 0o751)
        self.assertNotEqual(path.read_text(), LEAK)
        self.assertEqual(sorted(os.listdir(self.root)), ["link.py", "real.txt"])


if __name__ == "__main__":
    unittest.main()
