"""Track common data preparation operations without executing user code."""

import ast
from dataclasses import dataclass, replace
from itertools import count


PREPROCESSOR_MODULES = {
    "compose", "decomposition", "feature_selection", "impute",
    "kernel_approximation", "pipeline", "preprocessing", "random_projection",
}
PREPROCESSOR_FACTORIES = {
    "make_column_transformer", "make_pipeline", "make_union",
}
STATISTICS = {
    "mean", "median", "mode", "std", "var", "min", "max", "quantile",
    "value_counts",
}
PANDAS_MUTATORS = {"fillna", "replace", "where", "mask", "clip"}
PANDAS_ARITHMETIC = {
    "add", "sub", "subtract", "mul", "multiply", "div", "divide", "truediv",
    "floordiv", "pow", "radd", "rsub", "rmul", "rdiv", "rtruediv", "rfloordiv", "rpow",
}
STATELESS_PREPROCESSORS = {"Binarizer", "FunctionTransformer", "Normalizer"}
CV_FUNCTIONS = {"cross_val_score", "cross_validate", "cross_val_predict"}
CALIBRATOR = "sklearn.calibration.CalibratedClassifierCV"
FROZEN_ESTIMATOR = "sklearn.frozen.FrozenEstimator"
CV_SEARCHES = {"sklearn.model_selection.GridSearchCV", "sklearn.model_selection.RandomizedSearchCV",
               CALIBRATOR}
FIT_METHODS = {"fit", "fit_transform", "partial_fit"}
MAX_HELPER_DEPTH = 8
MAX_HELPER_STATEMENTS = 8
MAX_HELPER_EXPANSIONS = 1024
# Restrict expansion to straight-line local assignments and a return, not arbitrary bodies.
HELPER_EXPRESSIONS = (
    ast.Call, ast.Attribute, ast.Name, ast.Load, ast.Constant, ast.keyword,
    ast.Subscript, ast.Slice, ast.Tuple, ast.List, ast.BinOp, ast.operator,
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
    # Source keys of a split from which this value descends, kept separate from
    # ordinary lineage so a raw split does not inherit discarded fit results.
    split_sources: frozenset[int] = frozenset()
    # Origins distinguish statistics computed on these rows from independent
    # reference statistics. Include the source key and its lineage, not a name.
    statistic_origins: frozenset[tuple[Diagnostic, int, frozenset[int]]] = frozenset()
    cv_statistics: frozenset[Diagnostic] = frozenset()


class Analyzer(ast.NodeVisitor):
    def __init__(self, index_splits=()):
        self.cell = 0
        self.index_splits = frozenset(index_splits)
        self.bindings: dict[str, Value] = {}
        self.diagnostics: set[Diagnostic] = set()
        self.fits: dict[int, set[Diagnostic]] = {}
        self.fitted_inputs: dict[int, tuple[tuple[int, Value], ...]] = {}
        self.cv_findings: dict[int, Diagnostic] = {}
        self.next_key = count()
        self.module_bindings = self.bindings
        self.module_statement = None
        self.helpers: dict[int, tuple[ast.FunctionDef, tuple[ast.stmt, ...], int]] = {}
        self.active_helpers: set[int] = set()
        self.helper_expansions = 0

    def visit_Module(self, node):
        # Only directly declared module-level functions are eligible; nested
        # functions, methods, and conditional definitions may have other scopes.
        for statement in node.body:
            self.module_statement = statement
            self.visit(statement)
        self.module_statement = None

    def value(self, parts=(), *, partitions=(), qualified="", preprocessor=False,
              statistics=(), items=(), split_sources=(), statistic_origins=(), cv_statistics=()):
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
            frozenset(split_sources).union(*(part.split_sources for part in parts)),
            frozenset(statistic_origins).union(*(part.statistic_origins for part in parts)),
            frozenset(cv_statistics).union(*(part.cv_statistics for part in parts)),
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

    def visit_FunctionDef(self, node):
        outer_bindings, outer_fits = self.bindings, self.fits
        outer_fitted_inputs = self.fitted_inputs
        self.bindings, self.fits = self.bindings.copy(), self.fits.copy()
        self.fitted_inputs = self.fitted_inputs.copy()
        arguments = node.args
        parameters = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
        parameters.extend(arg for arg in (arguments.vararg, arguments.kwarg) if arg)
        for argument in parameters:
            self.bindings[argument.arg] = self.value()
        for statement in node.body:
            self.visit(statement)
        self.bindings, self.fits = outer_bindings, outer_fits
        self.fitted_inputs = outer_fitted_inputs
        binding = self.value()
        self.bindings[node.name] = binding
        if isinstance(node, ast.FunctionDef) and node is self.module_statement:
            body = self.helper_body(node)
            if body is not None:
                self.helpers[binding.key] = (node, body, self.cell)

    @staticmethod
    def helper_body(node):
        args = node.args
        if (node.decorator_list or args.defaults or any(x is not None for x in args.kw_defaults)
                or args.vararg or args.kwarg):
            return None
        body = node.body
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            body = body[1:]
        if (not body or len(body) > MAX_HELPER_STATEMENTS + 1
                or not isinstance(body[-1], ast.Return)):
            return None
        constructed = set()
        for statement in body[:-1]:
            if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)):
                name = statement.targets[0].id
                # Standalone fit calls are allowed on a local call result, not
                # arbitrary globals or parameters. The analyzer still requires
                # a recognized preprocessor to give the call fitted state.
                if isinstance(statement.value, ast.Call):
                    constructed.add(name)
                else:
                    constructed.discard(name)
            elif not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                      and isinstance(statement.value.func, ast.Attribute)
                      and statement.value.func.attr in {"fit", "partial_fit"}
                      and isinstance(statement.value.func.value, ast.Name)
                      and statement.value.func.value.id in constructed):
                return None
        for statement in body:
            expression = statement.value
            if expression is None or not all(isinstance(n, HELPER_EXPRESSIONS)
                                             for n in ast.walk(expression)):
                return None
            # Avoid unpacked keywords or explicit mutation. Attribute/subscript
            # assignments, branches and global/nonlocal statements are excluded above.
            if any(isinstance(n, ast.keyword) and (n.arg is None or n.arg == "inplace")
                   for n in ast.walk(expression)):
                return None
        return tuple(body)

    def call_helper(self, callee, call, args, keywords):
        """Evaluate bounded local assignments and a return with argument lineage."""
        if (callee.key not in self.helpers or callee.key in self.active_helpers
                or len(self.active_helpers) >= MAX_HELPER_DEPTH
                or self.helper_expansions >= MAX_HELPER_EXPANSIONS):
            return None
        if any(isinstance(arg, ast.Starred) for arg in call.args) or None in keywords:
            return None
        definition, body, cell = self.helpers[callee.key]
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
        # Local assignment names shadow module globals throughout the body, even
        # before their first assignment. Parameters already carry caller values.
        local_names = {statement.targets[0].id for statement in body[:-1]
                       if isinstance(statement, ast.Assign)}
        self.bindings = {**self.module_bindings,
                         **{name: self.value() for name in local_names - bound.keys()},
                         **bound}
        self.cell = cell
        self.active_helpers.add(callee.key)
        self.helper_expansions += 1
        try:
            for statement in body[:-1]:
                self.visit(statement)
            return self.expression(body[-1].value)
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
                updated = self.value((original, value))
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
            return self.value((owner, self.expression(node.slice)))
        if isinstance(node, (ast.List, ast.Tuple)):
            items = tuple(self.expression(element) for element in node.elts)
            return self.value(items, items=items)
        if isinstance(node, ast.BinOp):
            left, right = self.expression(node.left), self.expression(node.right)
            matches = self.match_statistics(left, (right,)) | self.match_statistics(right, (left,))
            return self.value((left, right), cv_statistics=matches)
        if isinstance(node, ast.NamedExpr):
            value = self.expression(node.value)
            self.bind(node.target, value)
            return value
        if isinstance(node, ast.Lambda):
            return self.value()
        return self.value(self.expression(child) for child in ast.iter_child_nodes(node))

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
        if qualified == FROZEN_ESTIMATOR:
            return self.value(qualified=qualified)
        if qualified == CALIBRATOR:
            estimator = args[0] if args else keywords.get("estimator", keywords.get("base_estimator"))
            prefit = any(kw.arg == "cv" and isinstance(kw.value, ast.Constant)
                         and kw.value.value == "prefit" for kw in node.keywords)
            if prefit or (estimator is not None and estimator.qualified == FROZEN_ESTIMATOR):
                return self.value()
            return self.value(qualified=qualified)
        if package == "sklearn.model_selection":
            if qualified in CV_SEARCHES:
                return self.value(qualified=qualified)
            if member in CV_FUNCTIONS:
                features = args[1] if len(args) > 1 else keywords.get("X")
                self.check_cross_validation(features)
                return self.value()
        if method == "fit" and owner.qualified in CV_SEARCHES:
            self.check_cross_validation(args[0] if args else keywords.get("X"))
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
                # Keep fitted state on the estimator, not on the raw features.
                # Discarding an unused fit must not taint a later raw split.
                transformed = self.fit(node, method, source)
                # Ordinary fit replaces learned state; partial_fit accumulates it.
                previous = self.fitted_inputs.get(owner.key, ()) if method == "partial_fit" else ()
                self.fitted_inputs[owner.key] = (*previous, (source.key, transformed))
                return transformed if method == "fit_transform" else owner
            if method == "transform" and source is not None:
                relevant = []
                for fit_key, transformed in self.fitted_inputs.get(owner.key, ()):
                    if fit_key in source.split_sources:
                        # A full-data fit was reused on a descendant of a split of
                        # that data. A replacement fit on training alone is clean.
                        self.diagnostics.update(self.fits.get(transformed.key, ()))
                        relevant.append(transformed)
                    elif fit_key in source.lineage or source.key in transformed.lineage:
                        relevant.append(transformed)
                return self.value((source, *relevant))

        if owner and method in STATISTICS and not owner.qualified:
            # Reducing columns within a row does not learn across samples.
            axis = next((kw.value for kw in node.keywords if kw.arg == "axis"), None)
            axis_position = 1 if method == "quantile" else 0
            if axis is None and method != "value_counts" and len(node.args) > axis_position:
                axis = node.args[axis_position]
            if isinstance(axis, ast.Constant) and axis.value in (1, "columns"):
                return self.value((owner, *parts))
            diagnostic = self.location(
                node, "PG003", f".{method}() contributes a statistic computed before the split"
            )
            # A statistic fitted on outer training data is still unsafe for
            # inner CV, but retain the existing PG003 outer-split semantics.
            return self.value((owner, *parts),
                              statistics=() if owner.partitions else (diagnostic,),
                              statistic_origins=((diagnostic, owner.key, owner.lineage),))

        matches = (self.match_statistics(owner, parts)
                   if owner and method in PANDAS_MUTATORS | PANDAS_ARITHMETIC else ())
        result = self.value(([owner] if owner else []) + parts, cv_statistics=matches)
        if owner and method in PANDAS_MUTATORS and any(
            kw.arg == "inplace" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in node.keywords
        ):
            self.bind(node.func.value, result)
        return result

    @staticmethod
    def match_statistics(target, parts):
        """Recognize learned statistics applied to related features, not reference data."""
        return {finding for part in parts for finding, key, lineage in part.statistic_origins
                if key in target.lineage or target.key in lineage}

    def fit(self, node, method, source):
        transformed = self.value((source,))
        if "test" in source.partitions:
            self.diagnostics.add(self.location(
                node, "PG002", f"{method} learns from a held-out test partition"
            ))
        else:
            diagnostic = self.location(node, "PG001", f"{method} learns from data used across a recognized split")
            self.fits[transformed.key] = {diagnostic}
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
                replace(finding, code="PG004", message="A statistic learned from features before "
                        "cross-validation; compute preprocessing statistics inside each fold")
                for finding in features.cv_statistics
            )

    def split(self, args):
        items = []
        for source in args:
            for key in source.lineage:
                self.diagnostics.update(self.fits.get(key, ()))
            self.diagnostics.update(source.statistics)
            items.extend(self.value(partitions=(partition,),
                                    split_sources=source.lineage | source.split_sources)
                         for partition in ("train", "test"))
        return self.value(items, items=items)
