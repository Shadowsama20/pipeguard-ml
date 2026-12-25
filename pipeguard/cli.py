"""Command-line entry point and source loading."""

import argparse
import contextlib
import gc
import json
import os
from pathlib import Path
import re
import sys
import tokenize

from . import __version__
from .analyzer import RULE_CODE, Analyzer, parse, suppressions
from .report import FORMATS, finding_file, to_json, to_sarif
from .fixes import fix_file, hint
from .splits import resolve_splits


SUFFIXES = {".py", ".ipynb"}
SKIP_DIRECTORIES = {"__pycache__", "build", "dist", "node_modules", "venv"}
PYTHON_CELL_MAGICS = {"capture", "debug", "prun", "time", "timeit"}
LINE_MAGIC = re.compile(r"^( *)(?:%[^%]|!|\?)")
# files = !ls and rows = %sql ... assign a value that only IPython knows.
ASSIGNED_MAGIC = re.compile(r"^( *\w+(?: *, *\w+)* *= *)[%!]")


def python_notebook(notebook):
    """Return False for notebooks whose metadata names another kernel language, such as R."""
    metadata = notebook.get("metadata")
    if not isinstance(metadata, dict):
        return True
    for section, field in (("kernelspec", "language"), ("language_info", "name")):
        value = metadata.get(section)
        if isinstance(value, dict) and isinstance(value.get(field), str):
            return value[field].lower().startswith("python")
    return True


def sources(path):
    if path.suffix == ".py":
        try:
            handle = tokenize.open(path)
        except LookupError as error:  # a codec that does not decode text, such as hex
            raise ValueError(str(error)) from error
        with handle:
            yield 0, handle.read()
        return

    try:
        notebook = json.loads(path.read_text(encoding="utf-8-sig"))
    except RecursionError as error:
        raise ValueError("too deeply nested to parse") from error
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        raise ValueError("expected a notebook with a cells array")
    if not python_notebook(notebook):
        return
    for number, cell in enumerate(notebook["cells"], 1):
        if not isinstance(cell, dict):
            raise ValueError(f"cell {number} must be an object")
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source")
        if isinstance(source, list) and all(isinstance(line, str) for line in source):
            source = "".join(source)
        if not isinstance(source, str):
            raise ValueError(f"cell {number} has invalid source")
        lines = source.splitlines(keepends=True)
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            if line.startswith("%%"):
                magic = line[2:].split()
                if not magic or magic[0] not in PYTHON_CELL_MAGICS:
                    lines = []
                else:
                    lines[index] = "\n"
            break
        continued = False
        for index, line in enumerate(lines):
            match = None if continued else LINE_MAGIC.match(line) or ASSIGNED_MAGIC.match(line)
            if match:
                lines[index] = f"{match[1]}{'object()' if '=' in match[1] else 'pass'}\n"
            elif continued:
                lines[index] = "\n"
            # A backslash carries !pip install over to the next line.
            continued = (match or continued) and line.rstrip("\r\n").endswith("\\")
        yield number, "".join(lines)


def discover(paths, onerror):
    """The files to scan; onerror is called with the error for each unreadable folder."""
    seen = set()
    for path in paths:
        if os.path.isdir(path):
            candidates = directory_files(path, onerror)
        elif not os.path.isfile(path):
            raise ValueError(f"{path} does not exist or is not a regular file")
        elif path.suffix not in SUFFIXES:
            raise ValueError(f"{path} must end in .py or .ipynb")
        else:
            candidates = (path,)
        for candidate in candidates:
            resolved = os.path.realpath(candidate)
            if resolved not in seen:
                seen.add(resolved)
                yield candidate


def directory_files(path, onerror):
    for root, dirs, files in os.walk(path, onerror=onerror):
        dirs[:] = sorted(name for name in dirs if name not in SKIP_DIRECTORIES
                         and not name.startswith("."))
        for name in sorted(files):
            if Path(name).suffix in SUFFIXES and not name.startswith("."):
                file = Path(root) / name
                # Reading a named pipe would wait forever. A dangling link is an error.
                if os.path.isfile(file) or not os.path.exists(file):
                    yield file


@contextlib.contextmanager
def collector_paused():
    """Search for reference cycles after a file, not during it.

    An analysis keeps nearly all its objects until the end, so looking for garbage
    among them again and again took a third of the time.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()
            gc.collect(0)


@collector_paused()
def internal_error(error):
    return f"not fully analyzed, internal error in pipeguard: {type(error).__name__}: {error}"


def scan(path, index_splits=(), source=None):
    """Findings and errors for a file, or for new source text of a .py file."""
    analyzer = Analyzer(index_splits, path=path)
    errors = []
    ignored = {}
    cells = []
    complete = True
    try:
        for cell, source in sources(path) if source is None else [(0, source)]:
            analyzer.cell = cell
            for line, codes in suppressions(source).items():
                ignored[cell, line] = codes
            prefix = f"{path}:cell {cell}" if cell else str(path)
            try:
                tree = parse(source, prefix)
            except (SyntaxError, ValueError) as error:
                if isinstance(error, SyntaxError):
                    prefix += f":{error.lineno or 1}:{error.offset or 1}"
                    errors.append(f"{prefix}: {error.msg}")
                else:
                    errors.append(f"{prefix}: {error}")
                continue
            except (RecursionError, MemoryError):
                # CPython's parser reports extreme nesting with these errors.
                errors.append(f"{prefix}: too deeply nested to parse")
                continue
            try:
                analyzer.visit(tree)
                cells.append((cell, tree))
            except RecursionError:
                # An interrupted visit can leave scope state inconsistent, so
                # keep earlier findings but stop analyzing this file.
                errors.append(f"{prefix}: too deeply nested to analyze")
                complete = False
                break
            except MemoryError:
                errors.append(f"{prefix}: too large to analyze")
                complete = False
                break
            except Exception as error:  # a bug here must not hide the other files' findings
                errors.append(f"{prefix}: {internal_error(error)}")
                complete = False
                break
    except (OSError, ValueError, SyntaxError) as error:
        errors.append(f"{path}: {error}")
        complete = False
    if complete:
        try:
            analyzer.finish()
            analyzer = resolve_splits(analyzer, cells)
        except RecursionError:
            # Bodies never called are only analyzed here.
            errors.append(f"{path}: too deeply nested to analyze")
        except MemoryError:
            errors.append(f"{path}: too large to analyze")
        except Exception as error:
            errors.append(f"{path}: {internal_error(error)}")

    def suppressed(diagnostic):
        # Findings in imported modules follow the comments in those modules.
        lines = (analyzer.project.suppressions.get(diagnostic.path, {})
                 if diagnostic.path else ignored)
        key = diagnostic.line if diagnostic.path else (diagnostic.cell, diagnostic.line)
        return key in lines and (lines[key] is None or diagnostic.code in lines[key])

    diagnostics = [d for d in analyzer.diagnostics if not suppressed(d)]
    return sorted(diagnostics, key=lambda d: (d.path, d)), errors


def describe(path, finding):
    """One output line; findings in imported files name the call that reached them."""
    if finding.path:
        location = finding_file(path, finding)
        suffix = f" (reached from {path}, {finding.via})" if finding.via else ""
    else:
        location = f"{path}:cell {finding.cell}" if finding.cell else str(path)
        suffix = ""
    return f"{location}:{finding.line}:{finding.column}: {finding.code} {finding.message}{suffix}"


def hint_line(path, finding, cache):
    """An indented suggestion for one finding, from the file and cell it is in."""
    origin = Path(finding.path) if finding.path else path
    if origin not in cache:
        cache[origin] = dict(sources(origin))
    return f"    hint: {hint(cache[origin].get(finding.cell, ''), finding)}"


def text_lines(path, diagnostics, hints):
    cache = {}
    for finding in diagnostics:
        yield describe(path, finding)
        if hints:
            yield hint_line(path, finding, cache)


def main(argv=None):
    try:
        status = run(argv)
        sys.stdout.flush()
        return status
    except OSError as error:
        # The report could not be written; without output, the reader closed the pipe.
        if not isinstance(error, BrokenPipeError):
            print(error, file=sys.stderr)
        # Python flushes standard output again on exit.
        with contextlib.suppress(OSError, ValueError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 2


def run(argv):
    parser = argparse.ArgumentParser(description="Find ML preprocessing data leakage.")
    parser.add_argument("paths", type=Path, nargs="+", help="Python files, notebooks, or directories")
    parser.add_argument(
        "--index-split", action="append", default=[], metavar="MODULE.FUNCTION",
        help="recognize an imported helper that takes X and returns train and test indices",
    )
    parser.add_argument(
        "--ignore", action="append", default=[], metavar="CODE",
        help="skip a rule everywhere, for example --ignore PG006 (repeatable)",
    )
    parser.add_argument(
        "--format", choices=FORMATS, default="text",
        help="output format (default: text); sarif is for GitHub code scanning",
    )
    parser.add_argument(
        "--output", type=Path, metavar="FILE",
        help="write findings to FILE instead of standard output; errors still go to standard error",
    )
    parser.add_argument("--version", action="version", version=f"pipeguard {__version__}")
    parser.add_argument("--hints", action="store_true", help="suggest a fix under each finding")
    rewrite = parser.add_mutually_exclusive_group()
    rewrite.add_argument("--fix", action="store_true",
                         help="rewrite .py files in the few simple cases that can be checked "
                              "(experimental; review --diff first)")
    rewrite.add_argument("--diff", action="store_true",
                         help="print the changes --fix would make, without writing them")
    options = parser.parse_args(argv)
    if options.hints and options.format != "text":
        parser.error("--hints requires --format text")
    if options.diff and (options.format != "text" or options.output):
        parser.error("--diff prints a patch and cannot be combined with --format or --output")
    ignored = {code.upper() for code in options.ignore}
    if any(not RULE_CODE.fullmatch(code) for code in ignored):
        parser.error("--ignore requires rule codes such as PG006")
    if any("." not in name or not all(part.isidentifier() for part in name.split("."))
           for name in options.index_split):
        parser.error("--index-split requires a fully qualified module and function")
    if not options.diff and hasattr(sys.stdout, "reconfigure"):
        # File and column names may not exist in the encoding of the terminal.
        sys.stdout.reconfigure(errors="backslashreplace")
    status = 0
    # Text goes to the terminal file by file; other reports are written once complete.
    stream = options.format == "text" and not options.output
    results, problems, unreadable = [], [], []

    def folder_error(error):
        print(error, file=sys.stderr)
        unreadable.append(str(error))

    try:
        for path in discover(options.paths, folder_error):
            def check(source=None):
                diagnostics, errors = scan(path, options.index_split, source)
                return [d for d in diagnostics if d.code not in ignored], errors

            diagnostics, errors = check()
            if diagnostics and (options.fix or options.diff):
                fixed = []
                try:
                    fixed = fix_file(path, check, write=options.fix)
                except BrokenPipeError:
                    raise
                except OSError as error:
                    errors.append(f"{path}: not fixed: {error}")
                if fixed:
                    print(f"{path}: {'fixed' if options.fix else 'can fix'} {len(fixed)} "
                          f"finding{'s' * (len(fixed) > 1)} ({', '.join(fixed)})", file=sys.stderr)
                if fixed and options.fix:
                    diagnostics, errors = check()
            results += [(path, finding) for finding in diagnostics]
            problems += errors
            if stream and not options.diff:
                for line in text_lines(path, diagnostics, options.hints):
                    print(line)
            for error in errors:
                print(error, file=sys.stderr)
            status = max(status, 2 if errors else int(bool(diagnostics)))
    except BrokenPipeError:
        raise
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        problems.append(str(error))
        status = 2
    if unreadable:
        problems += unreadable
        status = 2
    if stream:
        return status
    if options.format == "text":
        report = "".join(line + "\n" for path, finding in results
                         for line in text_lines(path, [finding], options.hints))
    else:
        report = (to_json if options.format == "json" else to_sarif)(results, problems)
    if not options.output:
        print(report, end="")
        return status
    try:
        options.output.write_text(report, encoding="utf-8", errors="backslashreplace")
    except OSError as error:
        print(error, file=sys.stderr)
        return 2
    return status
