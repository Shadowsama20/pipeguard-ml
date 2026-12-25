"""Track common data preparation operations without executing user code."""

import ast
from collections import deque
from dataclasses import dataclass, field, replace
from itertools import count
import io
import os
from pathlib import Path
import re
import tokenize
import warnings

from .frameworks import (
    KERAS_FIT_METHODS, KERAS_TRANSFORM_METHODS, PACKAGES, SOURCE_NAMES, Frameworks,
)
from .temporal import WINDOWS, TemporalRules
from .entities import GroupLeakage
from .classes import ClassAnalysis, ProjectClass
from .learned import CALIBRATION, Flow, LearnedMixin
from .trainscore import TrainingScores
from .splits import FOLD_SPLITTERS, ManualSplits


PREPROCESSOR_MODULES = {
    "compose", "decomposition", "feature_extraction", "feature_selection", "impute",
    "kernel_approximation", "pipeline", "preprocessing", "random_projection",
}
PREPROCESSOR_FACTORIES = {
    "make_column_transformer", "make_pipeline", "make_union",
}
STATISTICS = {
    "mean", "median", "mode", "std", "var", "min", "max", "quantile",
    "value_counts",
}
# Named aggregations such as groupby(...).transform("mean") also learn across rows.
AGGREGATORS = {"transform", "agg", "aggregate"}
AGGREGATE_STATISTICS = STATISTICS | {"count", "nunique", "size", "sum"}
PANDAS_MUTATORS = {"fillna", "replace", "where", "mask", "clip"}
# Fitting these learns only input shape or random weights, not sample statistics.
# RBFSampler is excluded: gamma="scale" derives gamma from the data's variance.
STATELESS_PREPROCESSORS = {
    "Binarizer", "FunctionTransformer", "Normalizer", "PolynomialFeatures",
    "AdditiveChi2Sampler", "PolynomialCountSketch", "SkewedChi2Sampler",
    "GaussianRandomProjection", "SparseRandomProjection",
    "FeatureHasher", "HashingVectorizer", "PatchExtractor",
}
# Documented for encoding targets: fitted on the target alone they learn nothing about
# the features, so they are reported only when the result reaches the features.
TARGET_ENCODERS = {"LabelEncoder", "LabelBinarizer", "MultiLabelBinarizer"}
# Modules removed in scikit-learn 0.20 that old notebooks still import.
LEGACY_MODULES = {
    "sklearn.cross_validation": "sklearn.model_selection",
    "sklearn.grid_search": "sklearn.model_selection",
}
NUMPY_STATISTICS = {
    "amax", "amin", "average", "max", "mean", "median", "min", "percentile", "quantile", "std", "var",
}
# Methods that call a function on a frame, its columns or its groups.
FRAME_CALLBACKS = {"apply", "transform", "agg", "aggregate"}
# Iterating over these yields columns or groups of rows, not single rows.
MANY_ROWS = {"groupby", "items", "iteritems", "transpose", "values"}
CV_FUNCTIONS = {"cross_val_score", "cross_validate", "cross_val_predict"}
CV_SEARCHES = {"sklearn.model_selection.GridSearchCV", "sklearn.model_selection.RandomizedSearchCV",
               CALIBRATION}
FIT_METHODS = {"fit", "fit_transform", "partial_fit"} | KERAS_FIT_METHODS
TRANSFORM_METHODS = {"transform"} | KERAS_TRANSFORM_METHODS
MODEL_FIT_METHODS = {"fit", "partial_fit", "fit_predict"}
PREDICT_METHODS = {"predict", "predict_proba", "predict_log_proba", "decision_function"}
EVALUATION_METHODS = PREDICT_METHODS | {"score"}
# Early stopping or monitoring data passed to fit (XGBoost, LightGBM, CatBoost, Keras).
EVALUATION_KEYWORDS = {"eval_set", "validation_data"}
PANDAS_READERS = {
    "read_csv", "read_excel", "read_feather", "read_json", "read_orc", "read_parquet",
    "read_pickle", "read_table",
}
# "test" as a separate word in a file name: test.csv, X_test.parquet, test-2024.csv,
# but not latest.csv or testing.csv.
TEST_FILE = re.compile(r"(?<![a-z])test(?![a-z])")
# Methods after which positional rows no longer line up with the original pieces.
ROW_CHANGING = {
    "agg", "aggregate", "describe", "drop_duplicates", "dropna", "explode", "groupby",
    "head", "join", "melt", "merge", "pivot", "pivot_table", "query", "resample",
    "sample", "sort_index", "sort_values", "stack", "tail", "unstack",
}
HELD_OUT = {"test", "validation", "with_test"}
SPLIT_PARTITIONS = {"train", "test", "validation"}
MAX_HELPER_DEPTH = 8
# Statements analyzed inside called functions, per top-level statement or uncalled
# function and per scan, so call chains with large fan-out stay fast.
INLINE_BUDGET = 5_000
TOTAL_INLINE_BUDGET = 40_000
# Statements analyzed for calls in the top-level code of each imported module.
MODULE_BUDGET = 1_000
MAX_MODULES = 200
# Top-level packages handled by the rules themselves, never searched for in the project.
EXTERNAL_PACKAGES = {
    "catboost", "imblearn", "keras", "lightgbm", "numpy", "pandas", "scipy", "sklearn",
    "tensorflow", "torch", "xgboost",
} | PACKAGES
# Keys in the stored lineages of at least LARGE_LINEAGE keys: at most a few hundred MB.
LARGE_LINEAGE = 1_000
MAX_STORED_LINEAGE = 4_000_000
PROJECT_MARKERS = ("pyproject.toml", "setup.py", "setup.cfg", ".git")
MAX_PARENT_SEARCH = 5
SUPPRESSION = re.compile(r"#\s*pipeguard:\s*ignore(?:\[([A-Za-z0-9,\s]*)\])?")
RULE_CODE = re.compile(r"PG\d{3}")


EMPTY = frozenset()


@dataclass(frozen=True, order=True)
class Diagnostic:
    cell: int
    line: int
    column: int
    code: str
    message: str
    # Another project file the finding is in; empty for the scanned file.
    path: str = ""
    # The call in the scanned file that reached it, such as "line 12".
    via: str = field(default="", compare=False)


@dataclass(frozen=True)
class Value:
    key: int
    lineage: frozenset[int]
    statistics: frozenset[Diagnostic]
    partitions: frozenset[str]
    qualified: str = ""
    preprocessor: bool = False
    items: tuple["Value", ...] = ()
    # Statistics computed on data combined with a separate test file.
    test_statistics: frozenset[Diagnostic] = frozenset()
    # Row-wise pieces of a pandas concatenation, for recovering them by position.
    pieces: tuple["Value", ...] = ()
    # A literal value, as (value,), when known; used for flags such as fit=True.
    constant: tuple = ()

    @classmethod
    def derived(cls, parts, lineages, fields):
        """A value whose lineage is its own key and that of its parts, found when needed.

        Most values are never asked for it, and storing it in all of them takes memory
        that grows with the square of the length of a file.
        """
        value = object.__new__(cls)
        value.__dict__.update(fields, parts=parts, lineages=lineages, visited=False)
        return value

    def __getattr__(self, name):
        # Only called for attributes that are not set: the lineage of a derived value.
        if name != "lineage" or "parts" not in self.__dict__:
            raise AttributeError(name)
        return self.lineages.store(self, self.collect(True))

    def collect(self, keep):
        """The lineage, from the closest ancestors that have one.

        With keep, ancestors that an earlier search already passed store theirs.
        """
        found, seen, pending, known = {self.key}, set(), list(self.parts), []
        while pending:
            value = pending.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            state = value.__dict__
            if "lineage" in state:
                known.append(state["lineage"])
            elif state["visited"] and keep:
                # Reached before, so likely again: from now on it ends the search.
                known.append(value.lineages.store(value, value.collect(False)))
            else:
                state["visited"] = True
                found.add(value.key)
                pending.extend(value.parts)
        if not known:
            return frozenset(found)
        return max(known, key=len).union(found, *known)


class Lineages:
    """The stored lineages of derived values. The oldest can be found again if dropped."""

    def __init__(self):
        self.large = deque()
        self.size = 0

    def store(self, value, lineage):
        value.__dict__["lineage"] = lineage
        if len(lineage) >= LARGE_LINEAGE:
            self.large.append(value)
            self.size += len(lineage)
            while self.size > MAX_STORED_LINEAGE and len(self.large) > 1:
                self.size -= len(self.large.popleft().__dict__.pop("lineage"))
        return lineage


def merged(own, sets):
    """The union as a frozenset, without a copy when one of them holds all the others."""
    if own:
        sets.append(frozenset(own))
    sets = [found for found in sets if found]
    if not sets:
        return EMPTY
    largest = max(sets, key=len)
    others = [found for found in sets if found is not largest and not found <= largest]
    return largest.union(*others) if others else largest


@dataclass
class Group:
    """Rows held out by one split call, with the evaluations that use them."""
    sources: frozenset[int]
    roots: set[int]
    excluded: bool
    events: list
    train_roots: set[int] = field(default_factory=set)
    # Fits on the held-out part are reported unless the train part is also both
    # fitted and evaluated: the roles swap, as in hand-written two-fold CV.
    test_fits: list = field(default_factory=list)
    trained: bool = False
    train_evaluated: bool = False
    # The function whose body was analyzed with placeholder arguments, if any.
    origin: object = None
    # Held-out rows carved from training data: repeated use there is model selection.
    validation: bool = False
    # Loops around the split that give it other data or another seed each time.
    loop_depth: int = 0
    loops: tuple = ()

    @property
    def swapped(self):
        return bool(self.test_fits) and self.trained and self.train_evaluated


def suppressions(source):
    """Map line numbers to suppressed codes; None suppresses every rule."""
    found = {}
    if "pipeguard:" not in source:
        return found  # tokenizing is slow, and most files have no comments for Pipeguard
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                match = SUPPRESSION.search(token.string)
                if match:
                    codes = None if match[1] is None else set(RULE_CODE.findall(match[1].upper()))
                    found[token.start[0]] = codes
    except (tokenize.TokenError, SyntaxError):
        pass
    return found


def parse(source, filename):
    with warnings.catch_warnings():
        # Invalid escapes in the scanned code are not ours to report
        # (a DeprecationWarning before Python 3.12).
        warnings.simplefilter("ignore", SyntaxWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        return ast.parse(source, filename=filename)


def within_rows(axis):
    """True if a literal axis reduces each row alone: 1, "columns", -1 or (1, 2) for images."""
    if isinstance(axis, (ast.Tuple, ast.List)):
        # (-2, -1) are the sides of an image; -2 alone is usually the rows of a table.
        parts = [part.operand if negative(part) else part for part in axis.elts]
        return bool(parts) and all(map(within_rows, parts))
    if negative(axis):
        return isinstance(axis.operand, ast.Constant) and axis.operand.value == 1
    return isinstance(axis, ast.Constant) and (
        axis.value == "columns" or type(axis.value) is int and axis.value > 0)


def negative(node):
    return isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)


@dataclass
class Function:
    """A module-level function whose body can be analyzed at its call sites."""
    node: ast.FunctionDef
    analyzer: "Analyzer"
    cell: int


@dataclass
class Frame:
    """A call being analyzed: where it was made and what its body returned."""
    function: Function
    call_site: Diagnostic
    loop_depth: int
    parameters: dict
    returns: list = field(default_factory=list)
    terminated: bool = False
    number: int = 0  # tells calls of one function apart


class Project:
    """State shared by the scanned file and the project modules it imports."""

    def __init__(self, index_splits=()):
        self.keys = count()
        self.lineages = Lineages()
        self.flow = Flow()
        self.index_splits = frozenset(index_splits)
        self.modules: dict[Path, "Analyzer | None"] = {}
        self.suppressions: dict[str, dict] = {}
        self.functions: dict[int, "Function | ProjectClass"] = {}
        self.instances: dict[int, object] = {}
        # Values of names read before any assignment, such as built-in functions.
        self.unassigned: set[int] = set()
        # Values naming a module file, and names imported relative to a package.
        self.module_values: dict[int, Path] = {}
        self.aliases: dict[int, tuple[Path, str]] = {}
        self.budget = INLINE_BUDGET
        self.total = TOTAL_INLINE_BUDGET
        self.resolved: dict[tuple[Path, str], "Path | None"] = {}

    def spend(self):
        """Use one statement of the budget; False once it is exhausted."""
        if self.budget <= 0 or self.total <= 0:
            return False
        self.budget -= 1
        self.total -= 1
        return True

    @property
    def exhausted(self):
        return self.budget <= 0 or self.total <= 0

    @staticmethod
    def module_file(base, parts):
        candidate = base.joinpath(*parts)
        for path in (candidate.with_name(candidate.name + ".py"), candidate / "__init__.py"):
            if os.path.isfile(path):  # False, not an error, in a folder without access
                return path
        return None

    def resolve(self, origin, dotted):
        """Find an absolute module in the importing file's directory or its parents."""
        if not dotted or dotted.split(".")[0] in EXTERNAL_PACKAGES:
            return None
        key = (origin.parent, dotted)
        if key not in self.resolved:
            found, base = None, origin.parent
            for _ in range(MAX_PARENT_SEARCH):
                found = self.module_file(base, dotted.split("."))
                if found or any(os.path.exists(base / marker) for marker in PROJECT_MARKERS):
                    break
                if base.parent == base:
                    break
                base = base.parent
            self.resolved[key] = found
        return self.resolved[key]

    def resolve_relative(self, origin, level, dotted):
        base = origin.parent
        for _ in range(level - 1):
            base = base.parent
        if not dotted:
            init = base / "__init__.py"
            return init if os.path.isfile(init) else None
        return self.module_file(base, dotted.split("."))

    def load(self, path):
        """Analyze an imported project module once; None if it cannot be used."""
        path = Path(os.path.realpath(path))
        if path in self.modules:
            return self.modules[path]  # None while loading: a circular import
        if len(self.modules) >= MAX_MODULES:
            return None
        self.modules[path] = None
        try:
            source = path.read_text(encoding="utf-8")
            tree = parse(source, str(path))
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError, RecursionError, MemoryError):
            return None
        module = Analyzer(project=self, path=path)
        # Top-level code of an imported module gets its own budget. Taking it from the
        # scanned file's budget would hide leaks there when an import is expensive.
        saved = (self.budget, self.total)
        self.total = MODULE_BUDGET
        try:
            module.visit(tree)
        except RecursionError:
            return None
        finally:
            self.budget, self.total = saved
        self.suppressions[str(path)] = suppressions(source)
        self.modules[path] = module
        return module


class Analyzer(Frameworks, TemporalRules, GroupLeakage, ClassAnalysis, LearnedMixin, ManualSplits, ast.NodeVisitor):
    def __init__(self, index_splits=(), *, project=None, path=None):
        self.project = project or Project(index_splits)
        # Imported modules report findings at their own path; the scanned file uses "".
        self.path = Path(os.path.realpath(path)) if path else None
        self.file = "" if project is None else str(self.path)
        self.cell = 0
        self.index_splits = self.project.index_splits
        self.bindings: dict[str, Value] = {}
        self.diagnostics: set[Diagnostic] = set()
        self.fits: dict[int, set[Diagnostic]] = {}
        self.fitted_inputs: dict[int, tuple[int, Value]] = {}
        # The expression each preprocessor was fitted on: enc.fit(df["c"]) and a later
        # enc.transform(df["c"]) evaluate df["c"] twice, as different values.
        self.fitted_expressions: dict[int, tuple] = {}
        self.cv_findings: dict[int, Diagnostic] = {}
        # Target encoder instances, the findings of their fits, and the column each
        # fitted result was written to, so dropping that column drops the fit.
        self.target_encoders: set[int] = set()
        self.target_fits: set[Diagnostic] = set()
        self.column_fits: dict[int, str] = {}
        self.overlaps: dict[int, Diagnostic] = {}
        self.trained_on: dict[int, frozenset[int]] = {}
        self.predictions: dict[int, int] = {}
        self.same_models: dict[int, int] = {}  # the result of fit is the model itself
        self.groups: list[Group] = []
        self.held_out: dict[int, int] = {}
        self.parameters: frozenset[int] = frozenset()
        self.loop_depth = 0
        # Loop variables standing for one record, such as one image, of the data built.
        self.elements: frozenset[int] = frozenset()
        self.loop_variables: frozenset[int] = frozenset()
        self.row_numbers: set[int] = set()  # i in "for i in range(len(X))"
        self.frame_lists: set[ast.AST] = set()
        self.next_key = self.project.keys
        self.module_bindings = self.bindings
        self.module_statement = None
        self.frames: list[Frame] = []
        # Placeholder-argument analysis of these functions is replaced by real calls.
        self.defining = None
        self.called: set[ast.FunctionDef] = set()
        # Module-level functions analyzed with placeholder arguments only if never called.
        self.deferred: list[Function] = []
        self.mutated: dict[int, Value] = {}
        self.pending_splits: dict[int, Value] = {}
        self.start_frameworks()
        self.temporal_setup()
        self.init_entities()
        self.scores = TrainingScores(self, self.location)
        self.init_splits()

    def visit_Module(self, node):
        # Only directly declared module-level functions are eligible; nested
        # functions, methods, and conditional definitions may have other scopes.
        for statement in node.body:
            self.module_statement = statement
            self.project.budget = INLINE_BUDGET
            self.visit(statement)
        self.module_statement = None

    def value(self, parts=(), *, partitions=(), qualified="", preprocessor=False,
              statistics=(), items=(), test_statistics=(), pieces=(), constant=()):
        parts = tuple(parts)
        key = next(self.next_key)
        self.record_value(key, parts, qualified, constant)
        return Value.derived(parts, self.project.lineages, {
            "key": key,
            "statistics": merged(statistics, [part.statistics for part in parts]),
            "partitions": merged(partitions, [part.partitions for part in parts]),
            "qualified": qualified,
            "preprocessor": preprocessor,
            "items": tuple(items),
            "test_statistics": merged(test_statistics, [part.test_statistics for part in parts]),
            "pieces": tuple(pieces),
            "constant": constant,
        })

    def location(self, node, code, message):
        file = self.context_file()
        via = ""
        if file and self.frames:
            site = self.frames[0].call_site
            via = f"cell {site.cell}, line {site.line}" if site.cell else f"line {site.line}"
        return Diagnostic(self.cell, node.lineno, node.col_offset + 1, code, message, file, via)

    def context_file(self):
        """The file whose code is being analyzed: the scanned file or an imported module."""
        return self.frames[-1].function.analyzer.file if self.frames else self.file

    def name(self, name):
        if name not in self.bindings:
            self.bindings[name] = self.value()
            self.project.unassigned.add(self.bindings[name].key)
        return self.bindings[name]

    def is_builtin(self, node, *names):
        """True when node is one of these built-in functions, not a variable of that name."""
        return (isinstance(node, ast.Name) and node.id in names
                and self.name(node.id).key in self.project.unassigned)

    def visit_Import(self, node):
        for alias in node.names:
            root = alias.name.split(".")[0]
            self.bindings[alias.asname or root] = self.value(
                qualified=alias.name if alias.asname else root
            )

    def visit_ImportFrom(self, node):
        if node.level == 0 and node.module:
            for alias in node.names:
                self.bindings[alias.asname or alias.name] = self.value(
                    qualified=f"{node.module}.{alias.name}"
                )
        elif node.level > 0 and self.origin_path() is not None:
            # Relative imports name files, not importable dotted paths.
            origin = self.origin_path()
            module = self.project.resolve_relative(origin, node.level, node.module or "")
            for alias in node.names:
                value = self.value()
                self.bindings[alias.asname or alias.name] = value
                if alias.name == "*":
                    continue
                submodule = self.project.resolve_relative(
                    origin, node.level, ".".join(filter(None, (node.module, alias.name)))
                )
                if submodule is not None:
                    self.project.module_values[value.key] = submodule
                elif module is not None:
                    self.project.aliases[value.key] = (module, alias.name)

    def origin_path(self):
        analyzer = self.frames[-1].function.analyzer if self.frames else self
        return analyzer.path

    def visit_Assign(self, node):
        result = self.expression(node.value)
        self.temporal_names(node.value, result)
        for target in node.targets:
            self.bind(target, result)

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.bind(node.target, self.expression(node.value))

    def visit_AugAssign(self, node):
        result = self.value((self.expression(node.target), self.expression(node.value)))
        self.temporal_names(ast.BinOp(node.target, node.op, node.value), result)
        self.bind(node.target, result)

    def visit_Expr(self, node):
        self.expression(node.value)

    def visit_Return(self, node):
        result = self.expression(node.value) if node.value is not None else self.value()
        if self.frames:
            self.frames[-1].returns.append(result)
            self.frames[-1].terminated = True
        else:
            self.use_states((result,))  # returned to unknown code

    def visit_Raise(self, node):
        self.generic_visit(node)
        if self.frames:
            self.frames[-1].terminated = True

    def visit_block(self, statements):
        for statement in statements:
            if self.frames:
                if self.frames[-1].terminated or not self.project.spend():
                    return
            self.visit(statement)

    def visit_If(self, node):
        self.expression(node.test)
        branch = self.truth(node.test)
        if branch is not None:
            self.visit_block(node.body if branch else node.orelse)
            return
        if not self.frames:
            self.visit_block(node.body)
            self.visit_block(node.orelse)
            return
        frame = self.frames[-1]
        self.visit_block(node.body)
        body_ends, frame.terminated = frame.terminated, False
        self.visit_block(node.orelse)
        frame.terminated = body_ends and frame.terminated

    def visit_Match(self, node):
        subject = self.expression(node.subject)
        frame = self.frames[-1] if self.frames else None
        ends = True
        for case in node.cases:
            for pattern in ast.walk(case.pattern):
                if isinstance(pattern, (ast.MatchAs, ast.MatchStar)) and pattern.name:
                    self.bindings[pattern.name] = self.value((subject,))
            if case.guard is not None:
                self.expression(case.guard)
            self.visit_block(case.body)
            if frame is not None:
                ends, frame.terminated = ends and frame.terminated, False
        if frame is not None:
            # Without a final "case _:" no case may match.
            pattern = node.cases[-1].pattern
            frame.terminated = (ends and node.cases[-1].guard is None
                                and isinstance(pattern, ast.MatchAs) and pattern.pattern is None)

    def truth(self, node):
        """True or False for a literal or a literal-valued parameter, otherwise None."""
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            inner = self.truth(node.operand)
            return None if inner is None else not inner
        if isinstance(node, ast.Constant):
            return bool(node.value)
        # Only unchanged parameters of the call being analyzed: other names may
        # have been rebound on a path this analysis did not follow.
        if isinstance(node, ast.Name) and self.frames:
            value = self.frames[-1].parameters.get(node.id)
            if value is not None and self.bindings.get(node.id) is value and value.constant:
                return bool(value.constant[0])
        if isinstance(node, ast.Attribute) and self.frames:
            value = self.constant_attribute(node)
            if value is not None and value.constant:
                return bool(value.constant[0])
        return None

    def visit_With(self, node):
        for item in node.items:
            value = self.expression(item.context_expr)
            if item.optional_vars is not None:
                self.bind(item.optional_vars, value)
        self.visit_block(node.body)

    visit_AsyncWith = visit_With

    def visit_Try(self, node):
        self.visit_block(node.body)
        frame = self.frames[-1] if self.frames else None
        if frame is not None:
            frame.terminated = False  # an exception may skip the return
        for handler in node.handlers:
            self.visit_block(handler.body)
            if frame is not None:
                frame.terminated = False
        self.visit_block(node.orelse)
        if frame is not None:
            frame.terminated = False
        self.visit_block(node.finalbody)

    visit_TryStar = visit_Try

    def visit_Call(self, node):
        self.expression(node)

    def visit_For(self, node):
        depth, elements, variables = self.loop_depth, self.elements, self.loop_variables
        self.loop_depth += 1
        self.enter_loop(node)
        try:
            # Loop variables are not bound to the iterable: an element of a
            # sequence of splits would otherwise mix every partition.
            self.expression(node.test if isinstance(node, ast.While) else node.iter)
            if not isinstance(node, ast.While):
                self.scores.iterate(node.target, node.iter)
            if self.bind_folds(node):
                self.loop_depth = depth
            elif not isinstance(node, ast.While):
                self.elements |= self.loop_elements([node])
                self.loop_variables |= {self.name(name.id).key for name in ast.walk(node.target)
                                        if isinstance(name, ast.Name)}
            self.visit_block(node.body)
            self.visit_block(node.orelse)
        finally:
            self.loop_depth, self.elements, self.loop_variables = depth, elements, variables
            self.leave_loop()
            if self.frames:
                self.frames[-1].terminated = False  # the loop may not run

    visit_AsyncFor = visit_While = visit_For

    def visit_FunctionDef(self, node):
        # Plain module-level functions are analyzed where they are called. Decorators
        # may replace the function, and nested functions or methods close over other
        # scopes, so those bodies are analyzed here with placeholder arguments.
        if (isinstance(node, ast.FunctionDef) and node is self.module_statement
                and not node.decorator_list and not self.frames):
            binding = self.value()
            self.bindings[node.name] = binding
            function = Function(node, self, self.cell)
            self.project.functions[binding.key] = function
            if not self.file:  # imported modules only provide functions
                self.deferred.append(function)
            return
        # Findings inside imported modules come only from calls into them, so
        # methods, decorated and nested functions there need no analysis of their own.
        if not self.file:
            self.analyze_body(node)
        self.bindings[node.name] = self.value()

    def analyze_body(self, node):
        """Analyze a function body with placeholder values for its parameters."""
        outer_bindings, outer_fits = self.bindings, self.fits
        outer_fitted_inputs, outer_parameters = self.fitted_inputs, self.parameters
        outer_defining = self.defining
        self.bindings, self.fits = self.bindings.copy(), self.fits.copy()
        self.fitted_inputs = self.fitted_inputs.copy()
        arguments = node.args
        parameters = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
        parameters.extend(arg for arg in (arguments.vararg, arguments.kwarg) if arg)
        keys = set()
        for argument in parameters:
            self.bindings[argument.arg] = self.value()
            keys.add(self.bindings[argument.arg].key)
        # A split of data passed in by a caller is usually a validation split.
        self.parameters = outer_parameters | keys
        self.defining = outer_defining or node
        # A return in a function defined inside a followed call does not end that call.
        frame = self.frames[-1] if self.frames else Frame(None, None, 0, {})
        outer_flow, frame.returns, frame.terminated = (
            (frame.returns, frame.terminated), [], False)
        try:
            for statement in node.body:
                self.visit(statement)
        finally:
            self.bindings, self.fits = outer_bindings, outer_fits
            self.fitted_inputs, self.parameters = outer_fitted_inputs, outer_parameters
            self.defining = outer_defining
            returned = frame.returns
            frame.returns, frame.terminated = outer_flow
        self.use_states(returned)  # returned to unknown code

    def function_for(self, callee, depth=0):
        """The project function a called value refers to, following imports."""
        if callee.key in self.project.functions:
            return self.project.functions[callee.key]
        if depth > MAX_HELPER_DEPTH:
            return None
        module, name = None, None
        if callee.key in self.project.aliases:
            path, name = self.project.aliases[callee.key]
            module = self.project.load(path)
        elif callee.qualified and "." in callee.qualified and self.origin_path() is not None:
            dotted, _, name = callee.qualified.rpartition(".")
            path = self.project.resolve(self.origin_path(), dotted)
            module = self.project.load(path) if path is not None else None
        if module is None or name not in module.module_bindings:
            return None
        return module.function_for(module.module_bindings[name], depth + 1)

    def call_function(self, callee, node, args, keywords, function=None):
        """Analyze a project function's body with the caller's arguments.

        Returns None when the call cannot be followed, so the caller treats it as
        an opaque call.
        """
        function = function or self.function_for(callee)
        if function is None and callee.key in self.project.instances:
            return self.call_object(callee, node, args, keywords)
        if function is None or self.project.exhausted:
            return None
        if isinstance(function, ProjectClass):
            return self.instantiate(function, node, args, keywords)
        if (len(self.frames) >= MAX_HELPER_DEPTH
                or any(frame.function.node is function.node for frame in self.frames)):
            return None
        if any(isinstance(arg, ast.Starred) for arg in node.args) or None in keywords:
            return None
        definition = function.node.args
        positional = [*definition.posonlyargs, *definition.args]
        if len(args) > len(positional) and definition.vararg is None:
            return None
        bound = {param.arg: value for param, value in zip(positional, args)}
        extra = args[len(positional):]
        named = {param.arg for param in (*definition.args, *definition.kwonlyargs)}
        extra_keywords = []
        for name, value in keywords.items():
            if name in bound:
                return None
            if name in named:
                bound[name] = value
            elif definition.kwarg is not None:
                extra_keywords.append(value)
            else:
                return None
        defaults = dict(zip([param.arg for param in positional[len(positional) - len(definition.defaults):]],
                            definition.defaults))
        defaults.update((param.arg, default) for param, default
                        in zip(definition.kwonlyargs, definition.kw_defaults) if default is not None)
        saved = (self.bindings, self.cell)
        self.bindings = dict(function.analyzer.module_bindings)
        self.cell = function.cell
        try:
            # Defaults are evaluated in the function's module.
            for name, default in defaults.items():
                if name not in bound:
                    bound[name] = self.expression(default)
        finally:
            self.bindings, self.cell = saved
        if len(bound) != len(positional) + len(definition.kwonlyargs):
            return None
        if definition.vararg is not None:
            bound[definition.vararg.arg] = self.value(extra, items=extra)
        if definition.kwarg is not None:
            bound[definition.kwarg.arg] = self.value(extra_keywords)

        frame = Frame(function, self.location(node, "PG006", ""), self.loop_depth, bound,
                      number=next(self.next_key))
        self.called.add(function.node)
        self.scores.followed.add(node)
        self.bindings = {**function.analyzer.module_bindings, **bound}
        self.cell = function.cell
        self.frames.append(frame)
        try:
            self.visit_block(function.node.body)
            if self.project.exhausted and not frame.terminated:
                # Out of budget: keep everything the body computed so far.
                module = function.analyzer.module_bindings
                frame.returns.append(self.value(
                    value for name, value in self.bindings.items() if module.get(name) is not value
                ))
        finally:
            self.frames.pop()
            self.bindings, self.cell = saved
        # Changes made in place to an argument are visible to the caller.
        for argument in [*args, *keywords.values()]:
            latest = argument
            while latest.key in self.mutated:
                latest = self.mutated[latest.key]
            if latest is not argument:
                for name, binding in list(self.bindings.items()):
                    if binding is argument:
                        self.bindings[name] = latest
        if self.project.instances and self.mutated:
            # A method can also change data its object was given earlier.
            for name, binding in self.bindings.items():
                if binding.key in self.mutated:
                    self.bindings[name] = self.latest(binding)
        return self.combine(frame.returns)

    def call_project_function(self, node, owner, callee, method, qualified, args, keywords):
        if owner is None:
            return self.call_function(callee, node, args, keywords)
        result = self.call_method(node, owner, method, args, keywords)
        if result is not None:
            return result
        module = self.project.module_values.get(owner.key)
        if not qualified and module is None:
            return None  # a method of a local object, not a module function
        target = self.value((owner,), qualified=qualified)
        if module is not None:
            self.project.aliases[target.key] = (module, method)
        return self.call_function(target, node, args, keywords)

    def combine(self, returns):
        if not returns:
            return self.value()
        if len({result.key for result in returns}) == 1:
            return returns[0]
        sizes = {len(result.items) for result in returns}
        if len(sizes) == 1 and 0 not in sizes:
            items = tuple(self.value(parts) for parts in zip(*(r.items for r in returns)))
            return self.value(returns, items=items)
        return self.value(returns)

    visit_AsyncFunctionDef = visit_FunctionDef

    def bind(self, target, value):
        if isinstance(target, ast.Name):
            self.bindings[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            matched = len(target.elts) == len(value.items)
            if not matched:
                self.scores.unpacked.add(value.key)
            for index, element in enumerate(target.elts):
                self.bind(element, value.items[index] if matched else value)
        elif isinstance(target, (ast.Subscript, ast.Attribute)):
            if self.store_attribute(target, value):
                return
            original = self.changed_object(target)
            if original is not None:
                column = self.column_name(target)
                if column is not None and self.target_fits:
                    # Only what this value adds: the frame's own lineage already holds
                    # fits written to other columns.
                    for key in (value.lineage & self.fits.keys()) - original.lineage:
                        if self.fits[key] & self.target_fits:
                            self.column_fits[key] = column
                frame, value = self.temporal_assignment(target, original, value)
                # Column assignment keeps the rows, so concatenated pieces survive.
                updated = self.value((frame, value), pieces=original.pieces)
                self.assign_column(target, original, value, updated)
                self.mutated[original.key] = updated
                if original.key in self.project.instances:
                    self.project.instances[updated.key] = self.project.instances[original.key]
                self.scores.assigned(target, original, updated, value)
                for name, binding in self.bindings.items():
                    if binding is original:
                        self.bindings[name] = updated

    @staticmethod
    def column_name(target):
        """The column of df["col"] or df.loc[:, "col"] as a target, if literal."""
        if not isinstance(target, ast.Subscript):
            return None
        index = target.slice
        if isinstance(index, ast.Tuple) and len(index.elts) == 2:
            index = index.elts[1]
        if isinstance(index, ast.Constant) and isinstance(index.value, str):
            return index.value
        return None

    @staticmethod
    def labels(node):
        """String labels of a literal str, list or tuple, or None."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return {node.value}
        if isinstance(node, (ast.List, ast.Tuple)) and node.elts and all(
                isinstance(element, ast.Constant) and isinstance(element.value, str)
                for element in node.elts):
            return {element.value for element in node.elts}
        return None

    def without_columns(self, value, kept=None, dropped=None):
        """Remove target encoder fits whose column is dropped or not selected."""
        removed = {key for key in value.lineage if key in self.column_fits
                   and (self.column_fits[key] in dropped if dropped is not None
                        else self.column_fits[key] not in kept)}
        return replace(value, lineage=value.lineage - removed) if removed else value

    def expression(self, node):
        if isinstance(node, ast.Name):
            return self.scores.observe(node, self.name(node.id))
        if isinstance(node, ast.Constant):
            return self.value(constant=(node.value,))
        if isinstance(node, ast.Attribute):
            owner = self.expression(node.value)
            result = self.instance_attribute(node, owner)
            if result is not None:
                return self.scores.observe(node, result)
            qualified = f"{owner.qualified}.{node.attr}" if owner.qualified else ""
            result = self.value((owner,), qualified=qualified)
            self.project.flow.attributes[result.key] = node.attr
            if owner.key in self.project.module_values:
                self.project.aliases[result.key] = (self.project.module_values[owner.key], node.attr)
            return self.scores.observe(node, self.temporal_attribute(node, result))
        if isinstance(node, ast.Call):
            result = self.call(node)
            owner = self.call_details.get(node, (None,))[0]
            if owner is not None and not owner.qualified and owner.key in (
                    self.project.flow.parents.get(result.key, ())):
                self.project.flow.owners[result.key] = owner.key
            self.note_entities(node, result)
            return self.scores.observe(node, self.temporal_call(node, result))
        if isinstance(node, ast.Dict):
            return self.scores.observe(node, self.dictionary(node, self.temporal_dict(node)))
        if isinstance(node, ast.Subscript):
            owner = self.expression(node.value)
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
                index = node.slice.value
                if -len(owner.items) <= index < len(owner.items):
                    return self.scores.observe(node, owner.items[index])
            index = self.expression(node.slice)
            result = self.value((owner, index))
            self.project.flow.owners[result.key] = owner.key
            row = (index.items[0] if index.items else index).key
            if row in self.elements & self.row_numbers:
                self.elements |= {result.key}  # X[i], X.iloc[i] or X[i, :]
            self.select(result, owner, index)
            kept = self.labels(node.slice)
            if kept is not None and isinstance(node.slice, (ast.List, ast.Tuple)):
                result = self.without_columns(result, kept=kept)
            result = self.temporal_subscript(node, owner, result)
            piece = self.positional_piece(node)
            result = replace(result, partitions=piece.partitions) if piece else result
            return self.scores.observe(node, self.split_subscript(node, owner, index, result))
        if isinstance(node, (ast.List, ast.Tuple)):
            items = tuple(self.expression(element) for element in node.elts)
            return self.scores.observe(node, self.value(items, items=items))
        if isinstance(node, ast.NamedExpr):
            value = self.expression(node.value)
            self.bind(node.target, value)
            return value
        if isinstance(node, ast.Lambda):
            self.use_closure(node)
            return self.value()
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            self.loop_depth += 1
            elements = self.elements
            if node not in self.frame_lists:
                self.elements |= self.loop_elements(node.generators)
            try:
                return self.scores.observe(
                    node, self.value(self.expression(child) for child in ast.iter_child_nodes(node)))
            finally:
                self.loop_depth, self.elements = self.loop_depth - 1, elements
        return self.scores.observe(
            node, self.value(self.expression(child) for child in ast.iter_child_nodes(node)))

    def positional_piece(self, node):
        """Return the first or last concatenated piece selected by frame[:n] or frame[n:]."""
        base = node.value
        if isinstance(base, ast.Attribute) and base.attr == "iloc":
            base = base.value
        stored = self.stored(base)
        if stored is None or not isinstance(node.slice, ast.Slice):
            return None
        pieces = stored.pieces
        bounds = node.slice
        if not pieces or bounds.step is not None:
            return None
        if bounds.lower is None and bounds.upper is not None:
            return pieces[0]
        if bounds.lower is not None and bounds.upper is None:
            return pieces[-1]
        return None

    def call(self, node):
        method = node.func.attr if isinstance(node.func, ast.Attribute) else ""
        owner = self.expression(node.func.value) if method else None
        callee = self.expression(node.func) if owner is None else None
        qualified = (f"{owner.qualified}.{method}" if owner.qualified else "") if owner else (
            callee.qualified
        )
        package = qualified.rpartition(".")[0]
        if package in LEGACY_MODULES:
            qualified = f"{LEGACY_MODULES[package]}.{qualified.rpartition('.')[2]}"
        if qualified == "pandas.concat":
            self.frame_lists.update(node.args[:1])
        args = [self.expression(arg) for arg in node.args]
        keywords = {kw.arg: self.expression(kw.value) for kw in node.keywords}
        if (owner and method in FRAME_CALLBACKS and node.args and isinstance(node.args[0], ast.Lambda)
                and node.args[0].args.args and not self.keyword_in(node, "axis", (1, "columns"))):
            # df.apply(lambda x: x.fillna(x.median())): x stands for the frame's columns.
            function = node.args[0]
            saved, elements = self.bindings, self.elements
            argument = owner
            if method == "apply" and self.column_name(node.func.value) and (
                    self.opener(node.func.value) != "groupby"):
                # Series.apply passes single values, such as the list or image in each row.
                argument = self.value((owner,))
                self.elements |= {argument.key}
            self.bindings = {**saved, function.args.args[0].arg: argument}
            try:
                args[0] = self.expression(function.body)
            finally:
                self.bindings, self.elements = saved, elements
        self.call_details[node] = (owner, method, qualified, args, keywords)
        parts = [*args, *keywords.values()]
        self.check_groups(node, owner, method, qualified, args, keywords)
        if qualified == "sklearn.model_selection.train_test_split":
            result = self.split(args)
            if any(self.loop_variables & part.lineage for part in parts):
                self.groups[-1].loop_depth = self.loop_depth
                self.groups[-1].loops = tuple(self.loop_starts)
            return result
        if qualified in self.index_splits:
            source = args[0] if args else keywords.get("X")
            return self.split([source]) if source is not None else self.value()
        result = self.call_project_function(node, owner, callee, method, qualified, args, keywords)
        if result is not None:
            return result
        result = self.library_call(node, owner, callee, method, qualified, args, keywords, parts)
        if result is not None:
            return result
        if (isinstance(node.func, ast.Name) and node.func.id == "next" and not callee.qualified
                and args and args[0].key in self.pending_splits):
            return self.split([self.pending_splits[args[0].key]])
        if owner and method == "split" and owner.qualified in FOLD_SPLITTERS:
            source = args[0] if args else keywords.get("X")
            result = self.value(parts)
            if source is not None:
                self.pending_splits[result.key] = source
                self.note_folds(node, owner, result, source)
            return result
        result = self.framework_call(node, owner, callee, method, qualified, args, keywords)
        if result is not None:
            return result

        package, _, member = qualified.rpartition(".")
        if package == "pandas" and member in PANDAS_READERS:
            return self.read(node, parts)
        if package == "pandas" and member == "concat":
            return self.concat(node, parts)
        if package == "pandas" and member in ("qcut", "cut"):
            # qcut takes quantiles of the rows; cut with a bin count takes their range.
            source = args[0] if args else keywords.get("x")
            bins = node.args[1] if len(node.args) > 1 else next(
                (kw.value for kw in node.keywords if kw.arg in ("q", "bins")), None)
            learned = member == "qcut" or (isinstance(bins, ast.Constant) and type(bins.value) is int)
            if source is not None and learned:
                result = self.statistic(node, f"{member}()", source, parts)
                if result is not None:
                    return result
        if package == "numpy" and member.removeprefix("nan") in NUMPY_STATISTICS:
            result = self.numpy_statistic(node, member, args, keywords, parts)
            if result is not None:
                return result
        if package.split(".")[0] == "category_encoders" and member[:1].isupper():
            return self.value(preprocessor=True)
        if owner and method == "append" and len(args) == 1 and not keywords.get("axis"):
            # DataFrame.append (pandas < 2) stacks rows like pd.concat.
            pieces = (owner, args[0])
            with_test = (any("test_file" in piece.partitions for piece in pieces)
                         and any("test_file" not in piece.partitions for piece in pieces))
            if with_test:
                return self.value(parts + [owner], pieces=pieces, partitions=("with_test",))
        if package == "pandas" and member == "get_dummies":
            # The columns created depend on the categories present in the rows, as
            # with a OneHotEncoder fitted on them.
            source = args[0] if args else keywords.get("data")
            if source is not None and not source.partitions & {"test", "validation"}:
                transformed = self.fit(node, "get_dummies", source)
                # Like LabelBinarizer, it is also used to one-hot encode targets.
                self.target_fits.update(self.fits.get(transformed.key, ()))
                return transformed
            # No fitted object survives the call, so encoding held-out rows on their
            # own cannot affect the training rows.
            return self.value(parts)
        if qualified == "sklearn.utils.resample":
            result = self.value(parts)
            if not self.keyword_is(node, "replace", False):
                self.overlap(node, result, "resample with replacement")
            return result
        if package.split(".")[0] == "imblearn" and member[:1].isupper():
            return self.value(parts, qualified=qualified)
        if package == "sklearn.model_selection":
            if qualified in CV_SEARCHES or qualified in FOLD_SPLITTERS:
                result = self.splitter(qualified, args, keywords)
                if qualified in FOLD_SPLITTERS:
                    self.note_splitter(node, qualified, result)
                return result
            if member in CV_FUNCTIONS:
                features = args[1] if len(args) > 1 else keywords.get("X")
                self.check_cross_validation(features)
                return self.value()
        if package.startswith("sklearn.metrics"):
            self.evaluate_metric(node, parts)
        if method == "fit" and owner.qualified in CV_SEARCHES:
            source = args[0] if args else keywords.get("X")
            self.train_model(node, owner, owner, source, keywords, parts)
            self.check_cross_validation(source)
            return owner

        if package.startswith("sklearn.") and package.split(".")[1] in PREPROCESSOR_MODULES:
            if self.is_preprocessor(qualified) or member in PREPROCESSOR_FACTORIES:
                instance = self.value(preprocessor=member not in STATELESS_PREPROCESSORS)
                if member in TARGET_ENCODERS:
                    self.target_encoders.add(instance.key)
                return instance
            if package == "sklearn.preprocessing" and member in {
                "scale", "minmax_scale", "maxabs_scale", "robust_scale", "quantile_transform",
                "power_transform",
            }:
                source = args[0] if args else keywords.get("X")
                if source is not None:
                    if any(kw.arg == "axis" and isinstance(kw.value, ast.Constant)
                           and kw.value.value == 1 for kw in node.keywords):
                        return self.value((source,))
                    return self.fit(node, member, source)

        if owner and owner.preprocessor:
            source = args[0] if args else keywords.get("X")
            if method in FIT_METHODS and source is not None:
                # A named estimator also retains learned state after the call.
                retains_state = method != "fit_transform" or not isinstance(node.func.value, ast.Call)
                if owner.key in self.target_encoders and self.held_out_target(source):
                    return self.value((source,)) if method == "fit_transform" else owner
                transformed = self.fit(node, method, source, retains_state=retains_state)
                if owner.key in self.target_encoders:
                    self.target_fits.update(self.fits.get(transformed.key, ()))
                self.remember_fit(owner, method, source, transformed, retains_state)
                self.fitted_inputs[owner.key] = (source.key, transformed)
                self.fitted_expressions[owner.key] = self.expression_text(node, "X")
                return transformed if method == "fit_transform" else owner
            if method in TRANSFORM_METHODS and source is not None:
                fitted = self.fitted_inputs.get(owner.key)
                if fitted is not None:
                    fit_key, transformed = fitted
                    if (fit_key in source.lineage or source.key in transformed.lineage
                            or self.same_expression(self.fitted_expressions.get(owner.key),
                                                    self.expression_text(node, "X"))):
                        return self.value((source, transformed))
                return self.value((source,))

        if owner and method == "fit_resample":
            result = self.value(([owner] if owner else []) + parts)
            if not owner.qualified.startswith("imblearn.under_sampling."):
                self.overlap(node, result, "fit_resample creates synthetic or duplicated rows")
            self.report_test_statistics(parts)
            return result

        statistic = self.statistic_name(node, owner, method)
        # df.rolling(7).mean() learns from earlier rows only. PG008 checks what windows can leak.
        if statistic and not owner.qualified and self.opener(node.func.value) not in WINDOWS:
            result = self.statistic(node, statistic, owner, parts)
            if result is not None:
                return result

        result = self.value(([owner] if owner else []) + parts)
        if owner and method == "drop":
            self.drop_columns(node, owner, result, args, keywords)
            dropped = None
            for keyword in node.keywords:
                if keyword.arg == "columns":
                    dropped = self.labels(keyword.value)
            if dropped is None and node.args and any(
                    keyword.arg == "axis" and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value in (1, "columns") for keyword in node.keywords):
                dropped = self.labels(node.args[0])
            if dropped:
                result = self.without_columns(result, dropped=dropped)
        if owner and method in PANDAS_MUTATORS and any(
            kw.arg == "inplace" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in node.keywords
        ):
            self.mutated[owner.key] = result
            self.bind(node.func.value, result)
        if owner and method == "sample" and (
            self.keyword_is(node, "replace", True) or self.keyword_above(node, "frac", 1)
        ):
            self.overlap(node, result, "sampling with replacement duplicates rows")
        if owner and method in MODEL_FIT_METHODS:
            source = args[0] if args else keywords.get("X")
            self.train_model(node, owner, result, source, keywords, parts)
        if owner and method in EVALUATION_METHODS:
            source = args[0] if args else keywords.get("X")
            self.evaluate_model(node, owner, method, source, result)
        if owner and owner.pieces and method not in ROW_CHANGING:
            result = replace(result, pieces=owner.pieces)
        return self.split_call(node, owner, method, args, parts, result) if owner else result

    @staticmethod
    def keyword_is(node, name, expected):
        return any(kw.arg == name and isinstance(kw.value, ast.Constant)
                   and kw.value.value is expected for kw in node.keywords)

    @staticmethod
    def keyword_above(node, name, limit):
        return any(kw.arg == name and isinstance(kw.value, ast.Constant)
                   and isinstance(kw.value.value, (int, float))
                   and not isinstance(kw.value.value, bool) and kw.value.value > limit
                   for kw in node.keywords)

    def loop_elements(self, loops):
        """The variables of loops over records; frames, columns and groups hold many rows."""
        found = set()
        for loop in loops:
            if isinstance(loop.iter, (ast.List, ast.Tuple)) or (
                    isinstance(loop.iter, ast.Name) and self.name(loop.iter.id).items):
                continue
            parts = list(ast.walk(loop.iter))
            if any(isinstance(part, ast.Call) and isinstance(part.func, ast.Attribute)
                   and part.func.attr in MANY_ROWS
                   or isinstance(part, ast.Attribute) and part.attr in ("T", "columns")
                   or isinstance(part, ast.Name) and self.opener(part) == "groupby"
                   for part in parts):
                continue
            targets = {self.name(name.id).key for name in ast.walk(loop.target)
                       if isinstance(name, ast.Name)}
            self.row_numbers -= targets
            if isinstance(loop.target, ast.Name) and ast.unparse(loop.iter).startswith("range(len("):
                self.row_numbers |= targets
            found |= targets
        return found

    def one_element(self, source):
        """True for data made from one record of a loop: imread(path), but not df[column]."""
        flow = self.project.flow
        found, seen, pending = False, set(), [source.key]
        while pending:
            key = pending.pop()
            if key in seen:
                continue
            seen.add(key)
            if key in self.elements:
                found = True
            elif key in flow.reads:
                return False  # a table read from one of several files
            elif key in flow.owners:
                pending.append(flow.owners[key])
            else:
                pending.extend(flow.parents.get(key, ()))
        return found

    def statistic(self, node, statistic, source, parts):
        """A value carrying a cross-row statistic of source, or None if not reported."""
        if self.elements and self.one_element(source):
            return None
        # Training rows can still be split again, into fit and validation parts.
        if source.partitions & (SPLIT_PARTITIONS - {"train"}):
            return None
        if "with_test" in source.partitions:
            diagnostic = self.location(
                node, "PG003", f"{statistic} is computed on data combined with the test file"
            )
            return self.value((source, *parts), test_statistics=(diagnostic,))
        if not source.partitions - {"train"}:
            diagnostic = self.location(
                node, "PG003", f"{statistic} contributes a statistic computed before the split"
            )
            self.learned_from[diagnostic] = source
            result = self.value((source, *parts), statistics=(diagnostic,))
            self.record_statistic(result, source, statistic, diagnostic)
            return result
        return None

    def expression_text(self, node, keyword):
        """The source expression of a call's first argument or keyword, for matching.

        The same text in another function can name other data, so it includes the scope.
        """
        argument = node.args[0] if node.args else next(
            (kw.value for kw in node.keywords if kw.arg == keyword or kw.arg in SOURCE_NAMES), None)
        if argument is None:
            return None
        return (*self.expression_scope(argument), ast.dump(argument))

    @staticmethod
    def keyword_in(node, name, values):
        return any(kw.arg == name and isinstance(kw.value, ast.Constant) and kw.value.value in values
                   for kw in node.keywords)

    @staticmethod
    def statistic_name(node, owner, method):
        """Name a cross-row statistic: df.mean() or df.transform("mean")."""
        if not owner:
            return None
        if method in STATISTICS:
            # Reducing columns within a row does not learn across samples.
            axis = next((kw.value for kw in node.keywords if kw.arg in ("axis", "dim")), None)
            axis_position = 1 if method == "quantile" else 0
            if axis is None and method != "value_counts" and len(node.args) > axis_position:
                axis = node.args[axis_position]
            if within_rows(axis):
                return None
            return f".{method}()"
        if method in AGGREGATORS:
            function = node.args[0] if node.args else next(
                (kw.value for kw in node.keywords if kw.arg == "func"), None
            )
            if (isinstance(function, ast.Constant) and isinstance(function.value, str)
                    and function.value in AGGREGATE_STATISTICS):
                return f'.{method}("{function.value}")'
        return None

    def numpy_statistic(self, node, member, args, keywords, parts):
        """np.mean(X), like X.mean(), unless it reduces each row or a literal."""
        source = args[0] if args else keywords.get("a")
        position = 2 if member.removeprefix("nan") in ("percentile", "quantile") else 1
        axis = next((kw.value for kw in node.keywords if kw.arg == "axis"), None)
        if axis is None and len(node.args) > position:
            axis = node.args[position]
        if source is None or source.constant or source.items or within_rows(axis):
            return None
        return self.statistic(node, f"np.{member}()", source, parts)

    def read(self, node, parts):
        path = node.args[0] if node.args else next(
            (kw.value for kw in node.keywords if kw.arg in {"filepath_or_buffer", "path", "source"}), None
        )
        name = self.path_name(path)
        stem = name.replace("\\", "/").rsplit("/", 1)[-1].split(".")[0].lower()
        test_file = bool(stem) and TEST_FILE.search(stem) is not None
        result = self.value(parts, partitions=("test_file",) if test_file else ())
        self.project.flow.reads.add(result.key)
        return result

    def path_name(self, node):
        """Best-effort final path component of a literal, f-string, join or Path."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):
            return "".join(v.value for v in node.values
                           if isinstance(v, ast.Constant) and isinstance(v.value, str))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            return self.path_name(node.right)
        if isinstance(node, ast.Call) and node.args:
            return self.path_name(node.args[-1])
        return ""

    def concat(self, node, parts):
        axis = next((kw.value for kw in node.keywords if kw.arg == "axis"), None)
        frames = node.args[0] if node.args else None
        if (isinstance(axis, ast.Constant) and axis.value in (1, "columns")) or not (
                isinstance(frames, (ast.List, ast.Tuple)) and parts):
            return self.value(parts)
        pieces = parts[0].items
        if any(isinstance(element, ast.Starred) for element in frames.elts):
            return self.value(parts)
        with_test = (any("test_file" in piece.partitions for piece in pieces)
                     and any("test_file" not in piece.partitions for piece in pieces))
        return self.value(parts, pieces=pieces, partitions=("with_test",) if with_test else ())

    def overlap(self, node, result, what):
        self.overlaps[result.key] = self.location(
            node, "PG005", f"{what} before the split; resample only the training data"
        )

    @staticmethod
    def is_preprocessor(qualified):
        """True for the name of a scikit-learn class that transforms features."""
        package, _, member = qualified.rpartition(".")
        return (package.startswith("sklearn.") and package.split(".")[1] in PREPROCESSOR_MODULES
                and member[:1].isupper())

    def model_identity(self, node, owner):
        """Identify a model by the variable it is reached through, if any."""
        if owner.key in self.boosters:
            return owner.key  # returned by xgb.train(...), not reached through xgb
        base = node.func.value
        while isinstance(base, (ast.Attribute, ast.Subscript)):
            stored = self.stored(base)
            if stored is not None:
                # self.model, not self
                return self.same_models.get(stored.key, stored.key)
            base = base.value
        if isinstance(base, ast.Name) and base.id in self.bindings:
            key = self.bindings[base.id].key
            return self.same_models.get(key, key)
        return self.same_models.get(owner.key, owner.key)

    def train_model(self, node, owner, result, source, keywords, parts):
        identity = self.model_identity(node, owner)
        if getattr(node.func, "attr", "") != "fit_predict" and result.key != identity:
            self.same_models[result.key] = identity
        self.decide_held(source, parts)
        self.note_training((identity, result.key), source, keywords, parts)
        if source is not None:
            pure_test = "test" in source.partitions and not source.partitions & {"train", "validation"}
            for group in self.groups:
                if source.lineage & group.train_roots:
                    group.trained = True
                elif pure_test and source.lineage & (group.roots - group.train_roots):
                    group.test_fits.append(self.location(
                        node, "PG005", "fit trains a model on the held-out test partition"
                    ))
            self.trained_on[identity] = source.lineage
            self.trained_on[result.key] = source.lineage
        for name in EVALUATION_KEYWORDS & keywords.keys():
            if "test" in keywords[name].partitions:
                self.diagnostics.add(self.location(
                    node, "PG005", f"{name} monitors training with the held-out "
                    "test partition; use a validation split"
                ))
        self.report_test_statistics(parts)

    def report_test_statistics(self, parts):
        for part in parts:
            self.diagnostics.update(part.test_statistics)

    def held_out_target(self, value):
        """True for y_test: labels encoded on their own teach the features nothing."""
        held_out = value.lineage & self.held_out.keys()
        return bool(held_out) and held_out <= self.target_parts

    def held_out_groups(self, value):
        return {self.held_out[key] for key in value.lineage if key in self.held_out}

    def evaluate_model(self, node, owner, method, source, result):
        if source is None:
            return
        identity = self.model_identity(node, owner)
        if method in PREDICT_METHODS:
            self.predictions[result.key] = identity
        trained = self.through_splits(self.trained_on.get(identity, frozenset()))
        for group in self.groups:
            if source.lineage & group.train_roots:
                group.train_evaluated = True
        for group_id in self.held_out_groups(source):
            group = self.groups[group_id]
            if trained & group.sources and not trained & group.roots:
                self.diagnostics.add(self.location(
                    node, "PG005", f".{method}() evaluates a model trained on data that "
                    "includes these held-out rows"
                ))
            # Predictions only count once a metric compares them with labels.
            if method not in PREDICT_METHODS:
                self.record_event(group, node, identity)

    def through_splits(self, lineage):
        """Add the sources of every split whose parts the lineage descends from.

        Split parts start a new lineage, so data from a nested split would otherwise
        lose its link to the outer split it was carved from.
        """
        lineage = set(lineage)
        changed = True
        while changed:
            changed = False
            for group in reversed(self.groups):  # a nested split comes after its outer one
                if lineage & group.roots and not group.sources <= lineage:
                    lineage |= group.sources
                    changed = True
        return lineage

    def evaluate_metric(self, node, parts):
        self.note_metric(parts)
        groups = set().union(*(self.held_out_groups(part) for part in parts))
        if not groups:
            return
        models = {self.predictions[key] for part in parts for key in part.lineage
                  if key in self.predictions}
        for group_id in groups:
            self.record_event(self.groups[group_id], node, min(models) if models else None)

    def record_event(self, group, node, identity):
        # A new split in each round of a loop is not evaluated repeatedly by that loop.
        inside = tuple(self.loop_starts[:len(group.loops)]) == group.loops
        outer = group.loop_depth if inside else 0
        in_loop = self.loop_depth > outer
        site = self.location(node, "PG006", "")
        if self.frames:
            # Report where the repetition is visible: the outermost call, or the
            # first call or statement that sits inside a loop.
            positions = [(frame.call_site, frame.loop_depth) for frame in self.frames]
            positions.append((site, self.loop_depth))
            site = positions[0][0]
            if in_loop:
                site = next(position for position, depth in positions if depth > outer)
        group.events.append((site, self.evaluated_model(group, identity), in_loop))

    def fit(self, node, method, source, *, retains_state=False):
        transformed = self.value((source,))
        if source.partitions & HELD_OUT:
            target = ("data combined with the test file" if "with_test" in source.partitions
                      else "a held-out test partition" if "test" in source.partitions
                      else "a held-out validation partition")
            self.diagnostics.add(self.location(node, "PG002", f"{method} learns from {target}"))
        else:
            diagnostic = self.location(node, "PG001", f"{method} learns from data before it is split")
            self.fits[transformed.key] = {diagnostic}
            if retains_state:
                self.fits[source.key] = self.fits.get(source.key, set()) | {diagnostic}
        self.cv_findings[transformed.key] = self.location(
            node, "PG004", f"{method} learns from features before cross-validation. "
            "fit preprocessing inside each fold using a Pipeline"
        )
        return transformed

    def check_cross_validation(self, features):
        self.decide_held(features)
        if features is not None:
            self.diagnostics.update(
                self.cv_findings[key] for key in features.lineage if key in self.cv_findings
            )
            self.diagnostics.update(
                self.overlaps[key] for key in features.lineage if key in self.overlaps
            )
            self.diagnostics.update(features.test_statistics)
            self.check_statistics(features)

    def split(self, args):
        if not args:
            return self.value()  # train_test_split(**options)
        future = self.later_rows(args[0]) if len(args) == 1 else []
        if len(args) > 1:
            self.temporal_features(*args[:2])
            self.decide_held(args[0], args)
        items = []
        nested = any(source.partitions & {"train", "validation"} for source in args)
        held_out = "validation" if nested else "test"
        group = Group(
            sources=frozenset().union(*(source.lineage for source in args)),
            roots=set(),
            excluded=any(source.lineage & self.parameters for source in args),
            events=[],
            origin=self.defining,
            validation=nested,
        )
        self.groups.append(group)
        features = frozenset().union(*(source.lineage for source in args[:-1]))
        for position, source in enumerate(args):
            target_only = len(args) > 1 and position == len(args) - 1
            for key in source.lineage:
                found = self.fits.get(key, ())
                if target_only and key not in features:
                    found = [diagnostic for diagnostic in found if diagnostic not in self.target_fits]
                self.diagnostics.update(self.reported_fits(key, found))
                if key in self.overlaps:
                    self.diagnostics.add(self.overlaps[key])
            self.diagnostics.update(source.statistics)
            self.diagnostics.update(source.test_statistics)
            for partition in ("train", held_out):
                part = self.value(partitions=(partition,))
                group.roots.add(part.key)
                if partition == "train":
                    group.train_roots.add(part.key)
                if partition == held_out:
                    self.held_out[part.key] = len(self.groups) - 1
                if target_only:
                    self.target_parts.add(part.key)
                items.append(part)
        if len(args) == 1 and self.held_findings:
            items = self.divide_held(args[0], items)
        if future:
            items = self.hold_findings(items, future)
        return self.value(items, items=items)

    def finish(self):
        """Report multi-test leakage once every cell has been analyzed.

        Following Yang et al. (ASE 2022), held-out data evaluated by several models
        or repeatedly in a loop acts as validation data. Leakage is reported only
        when no held-out set is used as a single-model test set. Validation sets
        carved from training data are meant for selection and are not considered.
        """
        # Functions never called here, such as entry points passed by reference, are
        # analyzed with placeholder arguments. Later definitions usually call earlier
        # ones, so analyzing them first lets their callees use real arguments.
        for function in reversed(self.deferred):
            if function.node not in self.called:
                self.project.budget = INLINE_BUDGET
                self.cell = function.cell
                self.analyze_body(function.node)
        self.finish_temporal()
        self.diagnostics.update(self.scores.finish())
        repeated, single = [], False
        for group in self.groups:
            if group.origin is not None and group.origin in self.called:
                continue  # analyzed again with the real arguments at a call site
            if group.swapped:
                continue  # both parts trained and evaluated in turn: cross-validation
            self.diagnostics.update(group.test_fits)
            # Validation data exists to be reused for selection; only test sets count.
            if group.excluded or group.validation or not group.events:
                continue
            first = next((model for _, model, _ in group.events if model is not None), None)
            site = next((location for location, model, in_loop in group.events
                         if in_loop or (model is not None and model != first)), None)
            if site is None:
                single = True
            else:
                repeated.append(site)
        if single:
            return
        for location in repeated:
            self.diagnostics.add(replace(
                location, message="the same held-out data evaluates several models or "
                "settings; select with validation data or cross-validation and use the "
                "test set once"
            ))
