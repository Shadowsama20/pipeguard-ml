"""Track common data preparation operations without executing user code."""

import ast
from dataclasses import dataclass, field, replace
from itertools import count
import re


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
CV_FUNCTIONS = {"cross_val_score", "cross_validate", "cross_val_predict"}
CV_SEARCHES = {"sklearn.model_selection.GridSearchCV", "sklearn.model_selection.RandomizedSearchCV"}
FIT_METHODS = {"fit", "fit_transform", "partial_fit"}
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
# Restrict expansion to straightforward expressions, not arbitrary function bodies.
HELPER_EXPRESSIONS = (
    ast.Call, ast.Attribute, ast.Name, ast.Load, ast.Constant, ast.keyword,
    ast.Subscript, ast.Slice, ast.Tuple, ast.List,
)


@dataclass(frozen=True, order=True)
class Diagnostic:
    cell: int
    line: int
    column: int
    code: str
    message: str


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

    @property
    def swapped(self):
        return bool(self.test_fits) and self.trained and self.train_evaluated


class Analyzer(ast.NodeVisitor):
    def __init__(self, index_splits=()):
        self.cell = 0
        self.index_splits = frozenset(index_splits)
        self.bindings: dict[str, Value] = {}
        self.diagnostics: set[Diagnostic] = set()
        self.fits: dict[int, set[Diagnostic]] = {}
        self.fitted_inputs: dict[int, tuple[int, Value]] = {}
        self.cv_findings: dict[int, Diagnostic] = {}
        self.overlaps: dict[int, Diagnostic] = {}
        self.trained_on: dict[int, frozenset[int]] = {}
        self.predictions: dict[int, int] = {}
        self.groups: list[Group] = []
        self.held_out: dict[int, int] = {}
        self.parameters: frozenset[int] = frozenset()
        self.loop_depth = 0
        self.next_key = count()
        self.module_bindings = self.bindings
        self.module_statement = None
        self.helpers: dict[int, tuple[ast.FunctionDef, ast.expr, int]] = {}
        self.active_helpers: set[int] = set()

    def visit_Module(self, node):
        # Only directly declared module-level functions are eligible; nested
        # functions, methods, and conditional definitions may have other scopes.
        for statement in node.body:
            self.module_statement = statement
            self.visit(statement)
        self.module_statement = None

    def value(self, parts=(), *, partitions=(), qualified="", preprocessor=False,
              statistics=(), items=(), test_statistics=(), pieces=()):
        parts = tuple(parts)
        key = next(self.next_key)
        return Value(
            key,
            frozenset({key}).union(*(part.lineage for part in parts)),
            frozenset(statistics).union(*(part.statistics for part in parts)),
            frozenset(partitions).union(*(part.partitions for part in parts)),
            qualified,
            preprocessor,
            tuple(items),
            frozenset(test_statistics).union(*(part.test_statistics for part in parts)),
            tuple(pieces),
        )

    def location(self, node, code, message):
        return Diagnostic(self.cell, node.lineno, node.col_offset + 1, code, message)

    def name(self, name):
        if name not in self.bindings:
            self.bindings[name] = self.value()
        return self.bindings[name]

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

    def visit_Assign(self, node):
        result = self.expression(node.value)
        for target in node.targets:
            self.bind(target, result)

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.bind(node.target, self.expression(node.value))

    def visit_AugAssign(self, node):
        self.bind(node.target, self.value((self.expression(node.target),
                                          self.expression(node.value))))

    def visit_Expr(self, node):
        self.expression(node.value)

    def visit_Return(self, node):
        if node.value is not None:
            self.expression(node.value)

    def visit_Call(self, node):
        self.expression(node)

    def visit_For(self, node):
        self.loop_depth += 1
        try:
            self.generic_visit(node)
        finally:
            self.loop_depth -= 1

    visit_AsyncFor = visit_While = visit_For

    def visit_FunctionDef(self, node):
        outer_bindings, outer_fits = self.bindings, self.fits
        outer_fitted_inputs, outer_parameters = self.fitted_inputs, self.parameters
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
        for statement in node.body:
            self.visit(statement)
        self.bindings, self.fits = outer_bindings, outer_fits
        self.fitted_inputs, self.parameters = outer_fitted_inputs, outer_parameters
        binding = self.value()
        self.bindings[node.name] = binding
        if isinstance(node, ast.FunctionDef) and node is self.module_statement:
            expression = self.helper_expression(node)
            if expression is not None:
                self.helpers[binding.key] = (node, expression, self.cell)

    @staticmethod
    def helper_expression(node):
        args = node.args
        if (node.decorator_list or args.defaults or any(x is not None for x in args.kw_defaults)
                or args.vararg or args.kwarg):
            return None
        body = node.body
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            body = body[1:]
        if len(body) != 1 or not isinstance(body[0], ast.Return):
            return None
        expression = body[0].value
        if expression is None or not all(isinstance(n, HELPER_EXPRESSIONS)
                                         for n in ast.walk(expression)):
            return None
        # Avoid expansions containing unpacked keywords or explicit in-place mutation.
        if any(isinstance(n, ast.keyword) and (n.arg is None or n.arg == "inplace")
               for n in ast.walk(expression)):
            return None
        return expression

    def call_helper(self, callee, call, args, keywords):
        """Evaluate a simple return expression with call-site argument lineage."""
        if (callee.key not in self.helpers or callee.key in self.active_helpers
                or len(self.active_helpers) >= MAX_HELPER_DEPTH):
            return None
        if any(isinstance(arg, ast.Starred) for arg in call.args) or None in keywords:
            return None
        definition, expression, cell = self.helpers[callee.key]
        params = definition.args
        positional = [*params.posonlyargs, *params.args]
        if len(args) > len(positional):
            return None
        bound = {param.arg: value for param, value in zip(positional, args)}
        named = {param.arg for param in (*params.args, *params.kwonlyargs)}
        for name, value in keywords.items():
            if name not in named or name in bound:
                return None
            bound[name] = value
        if len(bound) != len(positional) + len(params.kwonlyargs):
            return None
        saved_bindings, saved_cell = self.bindings, self.cell
        self.bindings = {**self.module_bindings, **bound}
        self.cell = cell
        self.active_helpers.add(callee.key)
        try:
            return self.expression(expression)
        finally:
            self.active_helpers.remove(callee.key)
            self.bindings, self.cell = saved_bindings, saved_cell

    visit_AsyncFunctionDef = visit_FunctionDef

    def bind(self, target, value):
        if isinstance(target, ast.Name):
            self.bindings[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            matched = len(target.elts) == len(value.items)
            for index, element in enumerate(target.elts):
                self.bind(element, value.items[index] if matched else value)
        elif isinstance(target, (ast.Subscript, ast.Attribute)):
            base = target.value
            while isinstance(base, (ast.Subscript, ast.Attribute)):
                base = base.value
            if isinstance(base, ast.Name):
                original = self.name(base.id)
                # Column assignment keeps the rows, so concatenated pieces survive.
                updated = self.value((original, value), pieces=original.pieces)
                for name, binding in self.bindings.items():
                    if binding is original:
                        self.bindings[name] = updated

    def expression(self, node):
        if isinstance(node, ast.Name):
            return self.name(node.id)
        if isinstance(node, ast.Attribute):
            owner = self.expression(node.value)
            qualified = f"{owner.qualified}.{node.attr}" if owner.qualified else ""
            return self.value((owner,), qualified=qualified)
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.Subscript):
            owner = self.expression(node.value)
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
                index = node.slice.value
                if -len(owner.items) <= index < len(owner.items):
                    return owner.items[index]
            result = self.value((owner, self.expression(node.slice)))
            piece = self.positional_piece(node)
            return replace(result, partitions=piece.partitions) if piece else result
        if isinstance(node, (ast.List, ast.Tuple)):
            items = tuple(self.expression(element) for element in node.elts)
            return self.value(items, items=items)
        if isinstance(node, ast.NamedExpr):
            value = self.expression(node.value)
            self.bind(node.target, value)
            return value
        if isinstance(node, ast.Lambda):
            return self.value()
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            self.loop_depth += 1
            try:
                return self.value(self.expression(child) for child in ast.iter_child_nodes(node))
            finally:
                self.loop_depth -= 1
        return self.value(self.expression(child) for child in ast.iter_child_nodes(node))

    def positional_piece(self, node):
        """Return the first or last concatenated piece selected by frame[:n] or frame[n:]."""
        base = node.value
        if isinstance(base, ast.Attribute) and base.attr == "iloc":
            base = base.value
        if not isinstance(base, ast.Name) or not isinstance(node.slice, ast.Slice):
            return None
        pieces = self.name(base.id).pieces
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
        args = [self.expression(arg) for arg in node.args]
        keywords = {kw.arg: self.expression(kw.value) for kw in node.keywords}
        parts = [*args, *keywords.values()]
        if isinstance(node.func, ast.Name):
            result = self.call_helper(callee, node, args, keywords)
            if result is not None:
                return result
        if qualified == "sklearn.model_selection.train_test_split":
            return self.split(args)
        if qualified in self.index_splits:
            source = args[0] if args else keywords.get("X")
            return self.split([source]) if source is not None else self.value()

        package, _, member = qualified.rpartition(".")
        if package == "pandas" and member in PANDAS_READERS:
            return self.read(node, parts)
        if package == "pandas" and member == "concat":
            return self.concat(node, parts)
        if qualified == "sklearn.utils.resample":
            result = self.value(parts)
            if not self.keyword_is(node, "replace", False):
                self.overlap(node, result, "resample with replacement")
            return result
        if package.split(".")[0] == "imblearn" and member[:1].isupper():
            return self.value(parts, qualified=qualified)
        if package == "sklearn.model_selection":
            if qualified in CV_SEARCHES:
                return self.value(qualified=qualified)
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
            if member[:1].isupper() or member in PREPROCESSOR_FACTORIES:
                return self.value(preprocessor=member not in STATELESS_PREPROCESSORS)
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
                transformed = self.fit(node, method, source, retains_state=retains_state)
                self.fitted_inputs[owner.key] = (source.key, transformed)
                return transformed if method == "fit_transform" else owner
            if method == "transform" and source is not None:
                fitted = self.fitted_inputs.get(owner.key)
                if fitted is not None:
                    fit_key, transformed = fitted
                    if fit_key in source.lineage or source.key in transformed.lineage:
                        return self.value((source, transformed))
                return self.value((source,))

        if owner and method == "fit_resample":
            result = self.value(([owner] if owner else []) + parts)
            if not owner.qualified.startswith("imblearn.under_sampling."):
                self.overlap(node, result, "fit_resample creates synthetic or duplicated rows")
            self.report_test_statistics(parts)
            return result

        statistic = self.statistic_name(node, owner, method)
        if statistic and not (owner.qualified or owner.partitions & SPLIT_PARTITIONS):
            if "with_test" in owner.partitions:
                diagnostic = self.location(
                    node, "PG003", f"{statistic} is computed on data combined with the test file"
                )
                return self.value((owner, *parts), test_statistics=(diagnostic,))
            if not owner.partitions:
                diagnostic = self.location(
                    node, "PG003", f"{statistic} contributes a statistic computed before the split"
                )
                return self.value((owner, *parts), statistics=(diagnostic,))

        result = self.value(([owner] if owner else []) + parts)
        if owner and method in PANDAS_MUTATORS and any(
            kw.arg == "inplace" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in node.keywords
        ):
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
        return result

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

    @staticmethod
    def statistic_name(node, owner, method):
        """Name a cross-row statistic: df.mean() or df.transform("mean")."""
        if not owner:
            return None
        if method in STATISTICS:
            # Reducing columns within a row does not learn across samples.
            axis = next((kw.value for kw in node.keywords if kw.arg == "axis"), None)
            axis_position = 1 if method == "quantile" else 0
            if axis is None and method != "value_counts" and len(node.args) > axis_position:
                axis = node.args[axis_position]
            if isinstance(axis, ast.Constant) and axis.value in (1, "columns"):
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

    def read(self, node, parts):
        path = node.args[0] if node.args else next(
            (kw.value for kw in node.keywords if kw.arg in {"filepath_or_buffer", "path"}), None
        )
        name = self.path_name(path)
        stem = name.replace("\\", "/").rsplit("/", 1)[-1].split(".")[0].lower()
        test_file = bool(stem) and TEST_FILE.search(stem) is not None
        return self.value(parts, partitions=("test_file",) if test_file else ())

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

    def model_identity(self, node, owner):
        """Identify a model by the variable it is reached through, if any."""
        base = node.func.value
        while isinstance(base, (ast.Attribute, ast.Subscript)):
            base = base.value
        if isinstance(base, ast.Name) and base.id in self.bindings:
            return self.bindings[base.id].key
        return owner.key

    def train_model(self, node, owner, result, source, keywords, parts):
        if source is not None:
            pure_test = "test" in source.partitions and not source.partitions & {"train", "validation"}
            for group in self.groups:
                if source.lineage & group.train_roots:
                    group.trained = True
                elif pure_test and source.lineage & (group.roots - group.train_roots):
                    group.test_fits.append(self.location(
                        node, "PG005", "fit trains a model on the held-out test partition"
                    ))
            self.trained_on[self.model_identity(node, owner)] = source.lineage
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
            for group in self.groups:
                if lineage & group.roots and not group.sources <= lineage:
                    lineage |= group.sources
                    changed = True
        return lineage

    def evaluate_metric(self, node, parts):
        groups = set().union(*(self.held_out_groups(part) for part in parts))
        if not groups:
            return
        models = {self.predictions[key] for part in parts for key in part.lineage
                  if key in self.predictions}
        for group_id in groups:
            self.record_event(self.groups[group_id], node, min(models) if models else None)

    def record_event(self, group, node, identity):
        group.events.append((self.location(node, "PG006", ""), identity, self.loop_depth > 0))

    def fit(self, node, method, source, *, retains_state=False):
        transformed = self.value((source,))
        if source.partitions & HELD_OUT:
            target = ("data combined with the test file" if "with_test" in source.partitions
                      else "a held-out test partition")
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
        if features is not None:
            self.diagnostics.update(
                self.cv_findings[key] for key in features.lineage if key in self.cv_findings
            )
            self.diagnostics.update(
                self.overlaps[key] for key in features.lineage if key in self.overlaps
            )
            self.diagnostics.update(features.test_statistics)

    def split(self, args):
        items = []
        nested = any(source.partitions & {"train", "validation"} for source in args)
        held_out = "validation" if nested else "test"
        group = Group(
            sources=frozenset().union(*(source.lineage for source in args)),
            roots=set(),
            excluded=any(source.lineage & self.parameters for source in args),
            events=[],
        )
        self.groups.append(group)
        for source in args:
            for key in source.lineage:
                self.diagnostics.update(self.fits.get(key, ()))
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
                items.append(part)
        return self.value(items, items=items)

    def finish(self):
        """Report multi-test leakage once every cell has been analyzed.

        Following Yang et al. (ASE 2022), held-out data evaluated by several models
        or repeatedly in a loop acts as validation data. Leakage is reported only
        when no held-out set is used as a single-model test set.
        """
        repeated, single = [], False
        for group in self.groups:
            if group.swapped:
                continue  # both parts trained and evaluated in turn: cross-validation
            self.diagnostics.update(group.test_fits)
            if group.excluded or not group.events:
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
