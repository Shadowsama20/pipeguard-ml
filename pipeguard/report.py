"""Machine-readable reports: JSON, and SARIF 2.1.0 for GitHub code scanning."""

import json
import os
from pathlib import Path
import re
from urllib.parse import quote

from . import __version__


FORMATS = ("text", "json", "sarif")
HOMEPAGE = "https://github.com/Shadowsama20/pipeguard-ml"
SCHEMA = "https://docs.oasis-open.org/sarif/sarif/v2.1.0/errata01/os/schemas/sarif-schema-2.1.0.json"

# Every rule once: code, name, what it reports, and how to fix it.
RULES = {
    "PG001": (
        "PreprocessorFittedBeforeSplit",
        "A preprocessor learns from data that is split afterwards.",
        "Split first, then fit the preprocessor on the training rows only, or put it in a Pipeline.",
    ),
    "PG002": (
        "PreprocessorFittedOnTestData",
        "A preprocessor learns from held-out rows.",
        "Fit the preprocessor on the training rows and only call transform on the held-out rows.",
    ),
    "PG003": (
        "StatisticComputedBeforeSplit",
        "A statistic computed on all rows flows into data that is split afterwards.",
        "Split first, compute the statistic on the training rows, and apply that value to both parts.",
    ),
    "PG004": (
        "LearnedBeforeCrossValidation",
        "Features learned from all rows reach cross-validation, so every validation fold has "
        "influenced its own features.",
        "Put the preprocessing in a Pipeline and cross-validate the Pipeline.",
    ),
    "PG005": (
        "TrainingAndEvaluationRowsOverlap",
        "Training and evaluation can share rows, for example by oversampling before the split or "
        "by monitoring training with the test set.",
        "Resample only the training rows, and train and stop early without the test set.",
    ),
    "PG006": (
        "TestSetUsedRepeatedly",
        "The same held-out rows evaluate several models, so the test score can end up choosing one.",
        "Choose the model with a validation split or cross-validation, then score it once on the "
        "test set. A comparison that chooses nothing can be suppressed.",
    ),
    "PG007": (
        "ModelScoredOnTrainingRows",
        "A model is scored only on the rows it was trained on.",
        "Score the model on held-out rows or with cross-validation.",
    ),
    "PG008": (
        "TimeSeriesLeakage",
        "Time-ordered features use future rows, or are split in shuffled order.",
        "Split in time order, for example with TimeSeriesSplit or shuffle=False, and build "
        "features from past rows only.",
    ),
    "PG009": (
        "GroupLeakage",
        "Rows of one entity, such as a patient, can land in both training and evaluation data.",
        "Split by entity, for example with GroupKFold or GroupShuffleSplit.",
    ),
}

NEWLINE = re.compile(r"\r\n?")
JSON_TOKEN = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"|[\[\]{}:,]')
SITE = re.compile(r"(?:cell (\d+), )?line (\d+)")
# GitHub shows all related locations, so the message links only the first few.
MAX_LINKS = 3
HASH_WINDOW = 100
END_OF_FILE = 65535


def finding_file(path, finding):
    """The file a finding is in, relative when the scanned path is relative."""
    if not finding.path:
        return str(path)
    return finding.path if Path(path).is_absolute() else os.path.relpath(finding.path)


def to_json(results, errors):
    findings = [{
        "file": finding_file(path, finding),
        "cell": None if finding.path else finding.cell or None,
        "line": finding.line,
        "column": finding.column,
        "code": finding.code,
        "message": finding.message,
        "reached_from": {"file": str(path), "location": finding.via} if finding.via else None,
    } for path, finding in results]
    return json.dumps({
        "tool": "pipeguard-ml", "version": __version__, "findings": findings, "errors": errors,
    }, indent=2) + "\n"


def to_sarif(results, errors):
    codes = list(RULES)
    files, merged = {}, {}

    def source(name):
        if name not in files:
            files[name] = Source(name)
        return files[name]

    for path, finding in results:
        file = source(finding_file(path, finding))
        cell = 0 if finding.path else finding.cell
        key = file.uri, cell, finding.line, finding.column, finding.code, finding.message
        if key not in merged:
            text = finding.message
            if cell:
                text += f" (cell {cell}, line {finding.line})"
            merged[key] = {
                "ruleId": finding.code,
                "ruleIndex": codes.index(finding.code),
                "level": "warning",
                "message": {"text": text},
                "locations": [file.location(cell, finding.line, finding.column)],
                "partialFingerprints": {
                    "primaryLocationLineHash": line_hash(file.text, file.line(cell, finding.line)),
                },
            }
        if finding.via:
            # A leak in a shared module is one alert, linked to each script that reaches it.
            related = merged[key].setdefault("relatedLocations", [])
            site_cell, site_line = (int(part or 0) for part in SITE.fullmatch(finding.via).groups())
            entry = source(str(path)).location(site_cell, site_line)
            entry["id"] = len(related) + 1
            entry["message"] = {"text": f"{path}, {finding.via}"}
            related.append(entry)

    for result in merged.values():
        related = result.get("relatedLocations", ())
        if related:
            links = ", ".join(f"[{escape_link(entry['message']['text'])}]({entry['id']})"
                              for entry in related[:MAX_LINKS])
            more = f" and {len(related) - MAX_LINKS} more" if len(related) > MAX_LINKS else ""
            result["message"]["text"] += f" (reached from {links}{more})"

    invocation = {"executionSuccessful": not errors}
    if errors:
        invocation["toolExecutionNotifications"] = [
            {"level": "error", "message": {"text": error}} for error in errors
        ]
    return json.dumps({
        "$schema": SCHEMA,
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {
                "name": "Pipeguard",
                "version": __version__,
                "semanticVersion": __version__,
                "informationUri": HOMEPAGE,
                "rules": [describe_rule(code) for code in codes],
            }},
            "columnKind": "unicodeCodePoints",
            "invocations": [invocation],
            "results": list(merged.values()),
        }],
    }, indent=2) + "\n"


def describe_rule(code):
    name, summary, fix = RULES[code]
    return {
        "id": code,
        "name": name,
        "shortDescription": {"text": summary},
        "fullDescription": {"text": summary},
        "help": {"text": f"{summary} {fix}", "markdown": f"{summary}\n\n**Fix:** {fix}"},
        "helpUri": f"{HOMEPAGE}#rules",
        "defaultConfiguration": {"level": "warning"},
        "properties": {"tags": ["data-leakage", "machine-learning"]},
    }


def escape_link(text):
    return re.sub(r"([\\\[\]])", r"\\\1", text)


class Source:
    """A reported file: its URI, and where its cells and lines are on disk."""

    def __init__(self, name):
        self.uri = file_uri(name)
        try:
            self.text = normalize(Path(name).read_bytes().decode("utf-8", "replace"))
        except OSError:
            self.text = ""
        self.lines = self.text.split("\n")
        self.cells = cell_lines(self.text) if name.endswith(".ipynb") else {}

    def line(self, cell, line):
        """Notebook findings point at the line of the .ipynb file, which is what GitHub shows."""
        return self.cells.get((cell, line), 1) if cell else line

    def location(self, cell, line, column=None):
        region = {"startLine": self.line(cell, line)}
        if column and not cell and line <= len(self.lines):
            # ast counts UTF-8 bytes; SARIF counts characters.
            before = self.lines[line - 1].encode("utf-8", "replace")[:column - 1]
            region["startColumn"] = len(before.decode("utf-8", "ignore")) + 1
        location = {"physicalLocation": {"artifactLocation": {"uri": self.uri}, "region": region}}
        if cell:
            location["logicalLocations"] = [{
                "name": f"cell {cell}", "fullyQualifiedName": f"{self.uri}:cell {cell}",
            }]
        return location


def file_uri(name):
    """A URI relative to the working directory, or an absolute one for files outside it."""
    for path in (os.path.abspath(name), os.path.realpath(name)):
        try:
            relative = Path(path).relative_to(os.getcwd())
        except ValueError:
            continue
        return quote(os.fsencode(relative.as_posix()))
    return Path(os.path.abspath(name)).as_uri()


def normalize(text):
    return NEWLINE.sub("\n", text)


def cell_lines(text):
    """Map (cell number, line in the cell) to the line of the notebook file that holds it."""
    strings = {}
    path, line, end, is_key = [], 1, 0, False
    for token in JSON_TOKEN.finditer(text):
        line += text.count("\n", end, token.start())
        end = token.start()
        kind = token[0][0]
        if kind == "{":
            path.append(None)
            is_key = True
        elif kind == "[":
            path.append(0)
            is_key = False
        elif kind in "]}":
            path.pop()
        elif kind == ",":
            is_key = not isinstance(path[-1], int)
            if not is_key:
                path[-1] += 1
        elif kind == ":":
            is_key = False
        elif is_key:
            path[-1] = json.loads(token[0])
        elif len(path) in (3, 4) and path[0] == "cells" and path[2] == "source":
            strings.setdefault(path[1] + 1, []).append((normalize(json.loads(token[0])), line))

    lines = {}
    for cell, parts in strings.items():
        number, starts_line = 0, True
        for part, line in parts:
            for piece in re.findall(r"[^\n]*\n|[^\n]+", part):
                if starts_line:
                    number += 1
                    lines[cell, number] = line
                starts_line = piece.endswith("\n")
    return lines


def line_hash(text, line):
    """The primaryLocationLineHash that github/codeql-action computes for this line.

    It covers the next 100 characters except spaces and tabs, so an alert keeps its
    identity when code is added above it. The suffix numbers identical windows. Using
    the same value avoids a warning for each finding when the action uploads the file.
    """
    text = text.replace(" ", "").replace("\t", "")
    start = 0
    for _ in range(line - 1):
        start = text.find("\n", start) + 1
    # Padding as in the action: an end marker, then zeros. JavaScript hashes UTF-16 units.
    units = text[start:start + HASH_WINDOW].encode("utf-16-le", "surrogatepass")
    window = [int.from_bytes(units[i:i + 2], "little") for i in range(0, len(units), 2)]
    window = (window + [END_OF_FILE] + [0] * HASH_WINDOW)[:HASH_WINDOW]
    value = 0
    for unit in window:
        value = value * 37 + unit
    count, position = 1, 0
    same = text[start:start + HASH_WINDOW]
    while position < start:
        # A shorter window reached the end of the file, so no earlier line can equal it.
        count += len(same) == HASH_WINDOW and text.startswith(same, position)
        position = text.find("\n", position) + 1
    return f"{value % 2**64:x}:{count}"
