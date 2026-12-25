"""PG007: a model scored only on the rows it was trained on.

The analyzer passes every evaluated expression to TrainingScores.observe. Each value gets
a row token: two expressions with the same token select the same rows. Anything that
cannot be shown to be training rows counts as a possible held-out evaluation, which
silences the rule for that model.
"""

import ast
from dataclasses import dataclass, field
from itertools import count
import re


FITS = {"fit", "partial_fit"}
PREDICTS = {"predict", "predict_proba", "predict_log_proba", "decision_function"}
# Scoring methods; evaluate(X, y) is Keras.
SCORES = {"score", "evaluate"}
# Methods and functions whose result has one row per row of their input.
SAME_ROWS = {
    "applymap", "apply", "as_matrix", "assign", "astype", "bfill", "clip", "copy", "ffill",
    "fillna", "flatten", "interpolate", "map", "mask", "ravel", "rename", "replace",
    "reset_index", "reshape", "round", "select_dtypes", "set_index", "squeeze", "to_frame",
    "to_numpy", "toarray", "tocsr", "todense", "tolist", "where",
}
SAME_ROWS_FUNCTIONS = {
    "numpy": {
        "abs", "array", "asarray", "atleast_2d", "column_stack", "copy", "exp", "expand_dims",
        "expm1", "float32", "log", "log10", "log1p", "nan_to_num", "ravel", "reshape", "sqrt",
        "square", "squeeze",
    },
    "pandas": {"DataFrame", "Series", "get_dummies", "to_numeric"},
    "scipy.sparse": {"csr_matrix"},
    "sklearn.preprocessing": {"maxabs_scale", "minmax_scale", "normalize", "robust_scale", "scale"},
    "statsmodels.api": {"add_constant"},
}
TRANSFORMS = {"fit_transform", "texts_to_sequences", "transform"}
# Methods that keep some of the rows.
SUBSETS = {
    "drop", "drop_duplicates", "dropna", "head", "query", "sample", "sort_index", "sort_values",
    "tail",
}
SAME_ROWS_ATTRIBUTES = {"array", "iloc", "ix", "loc", "values"}
RANDOM = re.compile(r"rand|sample|permutation|shuffle|choice")
VALIDATION_KEYWORDS = {
    "eval_set", "evals", "valid_sets", "validation_data", "validation_split", "validation_x", None,
}
UNSUPERVISED_MODULES = {
    "sklearn.cluster", "sklearn.covariance", "sklearn.manifold", "sklearn.mixture",
}
TRANSFORMER_MODULES = {
    "sklearn.compose", "sklearn.decomposition", "sklearn.feature_extraction",
    "sklearn.feature_selection", "sklearn.impute", "sklearn.kernel_approximation",
    "sklearn.pipeline", "sklearn.preprocessing", "sklearn.random_projection",
}
# A dummy model is a baseline: its score says nothing about generalization.
NOT_PREDICTORS = {
    "DummyClassifier", "DummyRegressor", "IsolationForest", "KernelDensity",
    "LocalOutlierFactor", "NearestNeighbors", "OneClassSVM",
}
# sklearn.metrics functions that do not compare predictions with labels.
NOT_METRICS = re.compile(
    r"pairwise|distance|kernel|silhouette|calinski|davies|rand_score|mutual_info|homogeneity"
    r"|completeness|v_measure|fowlkes|make_scorer|get_scorer"
)
METRIC_LIKE = re.compile(r"score|metric|acc|rms|mse|mae|mape|r2|error|eval|report|loss|matrix", re.I)
CROSS_VALIDATIONS = {
    "cross_val_predict", "cross_val_score", "cross_validate", "learning_curve",
    "permutation_test_score", "validation_curve",
}
# Calls that take a model without evaluating it.
HARMLESS = {
    "check_is_fitted", "display", "dump", "dumps", "export_graphviz", "export_text", "getattr",
    "hasattr", "id", "isinstance", "len", "plot_importance", "plot_model", "plot_tree", "print",
    "repr", "save_model", "setattr", "show_weights", "str", "summary", "type",
}
PLOTS = re.compile(r"plot|draw|from_estimator|from_predictions")
PASS_THROUGH = {"copy", "dict", "enumerate", "items", "list", "reversed", "sorted", "tuple", "values", "zip"}
SPLITS = {"train", "test", "validation"}
# The row token of a constant.
NO_ROWS = 0


@dataclass(eq=False)
class Model:
    """One estimator object, followed through refits and other names for it."""
    keys: set
    names: set
    defining: object
    rows: set = field(default_factory=set)
    lineage: set = field(default_factory=set)
    classes: frozenset = frozenset()
    # Evaluated, or possibly evaluated, on rows it was not trained on.
    held_out: bool = False
    # Known to be scored that way, so refitting the same kind of model is legitimate.
    checked: bool = False
    # The first evaluation on its own training rows.
    site: object = None
    # Trained on, or received as, a parameter of a function that is never called.
    unknown_origin: bool = False
    # The containers it was taken from, and literal keys such as "a" in models["a"].
    containers: set = field(default_factory=set)
    labels: set = field(default_factory=set)


@dataclass(frozen=True)
class Prediction:
    model: "Model | None"
    kind: str  # "train", "other" or "unlabelled"
    inputs: frozenset


class TrainingScores:
    def __init__(self, analyzer, diagnostic):
        self.analyzer = analyzer
        self.diagnostic = diagnostic  # builds a finding from (node, code, message)
        self.observed = {}  # AST node -> the value it last evaluated to
        self.followed = set()  # calls whose function body was analyzed
        # Values bound to several names at once, as in a, b = load(): told apart by name.
        self.unpacked = set()
        self.roots = {}  # value after an in-place change -> the original value
        self.tokens = {}
        self.parents = {}  # row token -> the token of the rows it selects from
        self.row_tokens = {}
        # Row tokens of literals and grids: rows typed in to try a model, without labels.
        self.typed = {NO_ROWS}
        self.serial = count()
        self.models = []
        self.records = {}  # value key or (base, path) -> Model
        self.classes = {}  # constructor result -> (module, class name)
        self.extra = {}  # value -> further lineage, for calls that do not keep it
        self.self_checked = set()  # models with out-of-bag scores
        self.iterated = {}  # loop variable -> what the iterated value was made from
        self.holds = {}  # container value -> keys of the values in it
        self.escaped = set()  # values that code outside this analysis may evaluate
        self.predictions = {}
        self.matches = {}  # value of "predictions == labels" -> the predictions
        self.columns = {}  # (frame, column) -> predictions written to it
        self.in_columns = set()
        self.column_reads = {}  # value read from a column -> its predictions

    # Rows

    def token(self, *parts, parent=None):
        if parts not in self.tokens:
            self.tokens[parts] = len(self.tokens) + 1
            if parent is not None:
                self.parents[self.tokens[parts]] = parent
        return self.tokens[parts]

    def root(self, key):
        return self.roots.get(key, key)

    def rows(self, value):
        if value is None:
            return NO_ROWS
        if value.key not in self.row_tokens:
            self.row_tokens[value.key] = self.token("value", self.root(value.key))
        return self.row_tokens[value.key]

    def node_rows(self, node):
        value = self.observed.get(node)
        if isinstance(node, ast.Name) and value is not None and value.key in self.unpacked:
            return self.token("name", self.rows(value), node.id)
        return self.rows(value)

    def detail(self, *nodes):
        """Describe selectors so that equal descriptions select equal rows."""
        parts = []
        for node in nodes:
            if isinstance(node, ast.Name) and node in self.observed:
                parts.append(self.observed[node].key)  # the usual case, without a dump
                continue
            text = ast.dump(node)
            if RANDOM.search(text):
                return next(self.serial)
            parts.append(text)
            for name in ast.walk(node):
                if isinstance(name, ast.Name) and name in self.observed:
                    # Not the root: a mask changed in place selects other rows.
                    parts.append(self.observed[name].key)
        return tuple(parts)

    def subset(self, rows, *nodes):
        token = self.token("subset", rows, self.detail(*nodes), parent=rows)
        if rows in self.typed:
            self.typed.add(token)
        return token

    def is_typed(self, node):
        return self.node_rows(node) in self.typed

    def subscript_rows(self, node):
        owner = self.observed.get(node.value)
        index = node.slice
        if owner is not None and owner.qualified == "numpy.c_":
            elements = index.elts if isinstance(index, ast.Tuple) else [index]
            elements = sorted(elements, key=self.is_typed)  # np.c_[np.ones(n), X]
            return self.node_rows(elements[0])
        rows = self.node_rows(node.value)
        if isinstance(index, ast.Tuple) and index.elts:
            index = index.elts[0]
        elif self.analyzer.labels(index) is not None and not isinstance(index, ast.Constant):
            return rows
        if isinstance(index, ast.Constant):
            # data["X_train"] and data["X_test"] are not the same rows, so a name is
            # never taken for a plain column.
            return self.token("item", rows, index.value)
        if isinstance(index, ast.Slice):
            start = index.lower is None or isinstance(index.lower, ast.Constant) and not index.lower.value
            if start and index.upper is None and index.step is None:
                return rows
        return self.subset(rows, index)

    def call_rows(self, node, owner, package, name, result):
        """The row token of a call's result, or None for rows of its own."""
        first = node.args[0] if node.args else None
        if package or owner is None:
            if first is not None and name in SAME_ROWS_FUNCTIONS.get(package, ()):
                if name == "column_stack" and isinstance(first, (ast.Tuple, ast.List)) and first.elts:
                    first = first.elts[0]
                return self.node_rows(first)
            if package == "numpy" and name in {"arange", "linspace", "ones", "zeros"}:
                self.typed.add(self.rows(result))
            return None
        rows = self.node_rows(node.func.value)
        if name in TRANSFORMS and first is not None:
            learned = isinstance(first, (ast.Constant, ast.Lambda))  # df.transform("rank")
            return rows if learned else self.node_rows(first)
        if name in SAME_ROWS:
            return rows
        if name == "pop" and isinstance(first, ast.Constant):
            return self.token("item", rows, first.value)
        if name in SUBSETS:
            columns = name == "drop" and (
                any(kw.arg == "columns" or kw.arg == "axis" and isinstance(kw.value, ast.Constant)
                    and kw.value.value in (1, "columns") for kw in node.keywords)
                or len(node.args) > 1 and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in (1, "columns"))
            return rows if columns else self.subset(
                rows, ast.Name(name), *node.args, *(kw.value for kw in node.keywords))
        return None

    def operation_rows(self, node):
        left, right = self.node_rows(node.left), self.node_rows(node.right)
        if left in self.typed or right in self.typed:
            return right if left in self.typed else left
        # train + test joins two lists; X - mean keeps the rows of X.
        return left if left == right or not isinstance(node.op, ast.Add) else None

    # Models

    def reference(self, node):
        """Identify the object an expression names, such as model or self.models["a"]."""
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            path = node.attr if isinstance(node, ast.Attribute) else self.detail(node.slice)
            return (self.reference(node.value), path)
        value = self.observed.get(node)
        if value is None and isinstance(node, ast.Name):
            value = self.analyzer.bindings.get(node.id)  # an assignment target
        if value is None:
            return None
        if isinstance(node, ast.Name) and value.key in self.unpacked:
            return (self.root(value.key), "name", node.id)
        return self.root(value.key)

    def record(self, node):
        record = self.records.get(self.reference(node))
        value = self.observed.get(node)
        if record is None and value is not None and value.key not in self.unpacked:
            record = self.records.get(self.root(value.key))
        return record

    def ancestry(self, value):
        """The lineage of a value, including the parts of pipelines and searches."""
        seen, pending = set(), [value.lineage, {self.root(value.key)}]
        while pending:
            new = pending.pop() - seen
            seen |= new
            pending.extend(self.extra[key] for key in new & self.extra.keys())
        return seen

    def roots_of(self, value):
        return {self.root(key) for key in value.lineage}

    def item_label(self, node):
        """The literal key of models["a"], or None if another name may give the same item."""
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            return node.slice.value
        return None

    def note_container(self, record, node, owner):
        """Remember where a trained model was taken from: a loop over models, or models[name]."""
        record.containers |= self.iterated.get(self.root(owner.key), set())
        if isinstance(node, ast.Subscript) and node.value in self.observed:
            record.containers.add(self.root(self.observed[node.value].key))
            record.labels.add(self.item_label(node))

    def evaluate_item(self, node, owner, rows):
        """best = models[name]; best.score(X_test, y_test) may evaluate any model in models."""
        label, sources = self.item_label(node), self.roots_of(owner)
        for record in self.models:
            apart = label is not None and record.labels and not record.labels & {label, None}
            if record.containers & sources and not apart and not self.on_training_rows(record, rows):
                record.held_out = True

    def escape(self, value):
        if value is not None:
            self.escaped.add(self.root(value.key))
            self.escaped |= self.holds.get(value.key, set())

    def fit(self, node, owner, result):
        features, target = self.argument(node, 0, "X", "x"), self.argument(node, 1, "y", "Y")
        source = self.observed.get(features)
        if source is None:
            return
        reference = self.reference(node.func.value)
        # Without labels, or with the features as labels (an autoencoder), the model
        # is not a predictor.
        if (target is None or isinstance(target, ast.Constant)
                or ast.dump(target) == ast.dump(features)):
            self.records.pop(reference, None)
            return
        ancestry = self.ancestry(owner)
        classes = {self.classes[key] for key in ancestry & self.classes.keys()}
        predictors = frozenset(
            name for module, name in classes
            if module not in TRANSFORMER_MODULES | UNSUPERVISED_MODULES and name not in NOT_PREDICTORS)
        if classes and not predictors:
            return
        record = self.record(node.func.value)
        if record is None:
            record = Model(set(), set(), self.analyzer.defining)
            self.models.append(record)
        record.keys |= {self.root(owner.key), self.root(result.key)}
        self.note_container(record, node.func.value, owner)
        record.names |= {name.id for name in ast.walk(node.func.value) if isinstance(name, ast.Name)}
        record.classes |= predictors
        record.lineage |= source.lineage
        if node.func.attr == "fit":
            record.rows = set()
        record.rows.add(self.node_rows(features))
        validated = (
            any(name.endswith("CV") for name in predictors)  # validated inside fit
            or bool(ancestry & self.self_checked)
            or any(kw.arg in VALIDATION_KEYWORDS for kw in node.keywords))
        record.held_out |= validated
        record.checked |= validated
        record.unknown_origin |= bool((source.lineage | owner.lineage) & self.analyzer.parameters)
        self.records[reference] = record
        if result.key not in self.unpacked:
            self.records[self.root(result.key)] = record

    def on_training_rows(self, record, rows):
        while rows is not None:
            if rows in record.rows:
                return True
            rows = self.parents.get(rows)
        return False

    def trained_score(self, record, node, what):
        if record.site is None:
            record.site = self.diagnostic(
                node, "PG007", f"{what} evaluates the model on rows it was trained on, and it is "
                "never evaluated on held-out rows; score it on a test split or with cross-validation"
            )

    def evaluate(self, node, owner, method, result):
        features = self.argument(node, 0, "X", "x")
        source = self.observed.get(features)
        record = self.record(node.func.value)
        if record is None:
            # A model reached through a container, such as models["a"].score(X_test, y_test).
            self.escaped |= self.holds.get(owner.key, set())
            self.evaluate_item(node.func.value, owner, self.node_rows(features))
        else:
            record.names |= {name.id for name in ast.walk(node.func.value) if isinstance(name, ast.Name)}
        training = record is not None and self.on_training_rows(record, self.node_rows(features))
        if method in PREDICTS:
            unlabelled = self.is_typed(features) or (
                "test_file" in source.partitions and not source.partitions & SPLITS)
            kind = "train" if training else "unlabelled" if unlabelled else "other"
            self.predictions[result.key] = Prediction(
                record, kind, source.lineage if source is not None else frozenset())
            if record is not None and kind == "other":
                record.held_out = True  # probably scored somewhere, perhaps by hand
                record.checked |= bool(source.partitions & {"test", "validation"})
        elif record is not None:
            if not training:
                record.held_out = record.checked = True
            elif self.argument(node, 1, "y", "Y") is not None:
                self.trained_score(record, node, f".{method}()")

    @staticmethod
    def argument(node, position, *names):
        if len(node.args) > position:
            return node.args[position]
        return next((kw.value for kw in node.keywords if kw.arg in names), None)

    # Predictions

    def predicted(self, node):
        """Keys of the predictions an expression holds."""
        value = self.observed.get(node)
        if value is None or not self.predictions:
            return set()
        keys = value.lineage & self.predictions.keys()
        if not keys:
            return keys
        reads = value.lineage & self.column_reads.keys()
        if reads:
            # A frame's lineage holds the predictions of all its columns.
            keys = (keys - self.in_columns).union(*(self.column_reads[key] for key in reads))
        # Predictions that were features of a later model are not its output.
        return keys - set().union(*(self.predictions[key].inputs for key in keys))

    def read_column(self, node, value):
        name = node.attr if isinstance(node, ast.Attribute) else self.analyzer.column_name(node)
        owner = self.observed.get(node.value)
        if name is None or owner is None or not owner.lineage & self.in_columns:
            return
        frames = {self.root(key) for key in owner.lineage}
        self.column_reads[value.key] = set().union(
            *(keys for (frame, column), keys in self.columns.items()
              if column == name and frame in frames))

    def metric(self, node, name):
        parts = [self.predicted(arg) for arg in (*node.args, *(kw.value for kw in node.keywords))]
        parts = [keys for keys in parts if keys]
        for key in set().union(*parts):
            prediction = self.predictions[key]
            if prediction.model is None:
                continue
            if prediction.kind != "train":
                prediction.model.held_out = prediction.model.checked = True
            elif len(parts) == 1:  # two predictions are compared with each other, not with labels
                self.trained_score(prediction.model, node, f"{name}()")

    def hand_scored(self, nodes):
        """Predictions for unlabelled rows met other data, so labels exist after all."""
        parts = [(node, self.predicted(node)) for node in nodes]
        if any(not keys and not self.is_typed(node) for node, keys in parts):
            for key in set().union(*(keys for _, keys in parts)):
                prediction = self.predictions[key]
                if prediction.model is not None and prediction.kind == "unlabelled":
                    prediction.model.held_out = prediction.model.checked = True

    def compared(self, node, value):
        """Remember predictions == labels: averaging or counting it is an accuracy."""
        if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            sides = (node.left, node.comparators[0])
            self.hand_scored(sides)
            keys = [self.predicted(side) for side in sides]
            other = sides[bool(keys[0])]
            if bool(keys[0]) != bool(keys[1]) and not self.is_typed(other):
                self.matches[value.key] = keys[0] or keys[1]

    # Hooks called by the analyzer

    def observe(self, node, value):
        """Record what an expression evaluated to, and return it."""
        self.observed[node] = value
        if isinstance(node, ast.Name):
            return value
        if isinstance(node, ast.Call):
            self.call(node, value)
            return value
        rows = None
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            owner = self.observed.get(node.value)
            source = self.node_rows(node.value)
            if isinstance(node, ast.Subscript):
                rows = self.subscript_rows(node)
            elif node.attr in SAME_ROWS_ATTRIBUTES:
                rows = source
            else:
                rows = self.token("item", source, node.attr)
            if owner is not None and owner.key in self.holds:
                self.holds[value.key] = self.holds[owner.key]
            if self.in_columns:
                self.read_column(node, value)
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
            children = [*node.keys, *node.values] if isinstance(node, ast.Dict) else node.elts
            values = [self.observed[child] for child in children if child in self.observed]
            # An empty list is usually filled later, with rows that may have labels.
            if children and all(self.rows(child) in self.typed for child in values):
                self.typed.add(self.rows(value))
            self.holds[value.key] = {self.root(child.key) for child in values}.union(
                *(self.holds.get(child.key, ()) for child in values))
        elif isinstance(node, ast.BinOp):
            rows = self.operation_rows(node)
            if isinstance(node.op, ast.Sub):  # labels - predictions
                self.hand_scored((node.left, node.right))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            rows = self.node_rows(node.operand)
        elif isinstance(node, ast.Compare):
            self.compared(node, value)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for generator in node.generators:
                self.iterate(generator.target, generator.iter)
        if rows is not None:
            self.row_tokens.setdefault(value.key, rows)
        return value

    def call(self, node, result):
        method = node.func.attr if isinstance(node.func, ast.Attribute) else ""
        owner = self.observed.get(node.func.value) if method else None
        callee = owner if method else self.observed.get(node.func)
        qualified = callee.qualified if callee is not None else ""
        if method and qualified:
            qualified += f".{method}"
        package, _, member = qualified.rpartition(".")
        name = method or member or (node.func.id if isinstance(node.func, ast.Name) else "")
        arguments = [*node.args, *(kw.value for kw in node.keywords)]
        values = [self.observed[arg] for arg in arguments if arg in self.observed]
        if node in self.followed and not self.analyzer.project.exhausted:
            return  # the body was analyzed with these arguments

        rows = self.call_rows(node, owner, package, name, result)
        if rows is not None:
            self.row_tokens.setdefault(result.key, rows)
        if name[:1].isupper() or name.startswith("make_"):
            if name[:1].isupper():
                self.classes[result.key] = (public_module(package), name)
            self.extra[result.key] = frozenset().union(*(value.lineage for value in values))
            if any(kw.arg == "oob_score" and not (isinstance(kw.value, ast.Constant) and not kw.value.value)
                   for kw in node.keywords):
                self.self_checked.add(result.key)
        if owner is not None:
            if method in FITS:
                self.fit(node, owner, result)
            elif method in PREDICTS | SCORES:
                self.evaluate(node, owner, method, result)
            elif method in ("append", "extend", "insert", "update"):
                key = self.root(owner.key)
                self.extra[key] = self.extra.get(key, frozenset()).union(*(v.lineage for v in values))
        if package.startswith("sklearn.metrics") and not NOT_METRICS.search(qualified):
            self.metric(node, name)
        elif name in {"mean", "sum", "count_nonzero", "average"}:
            for matched in (owner, *values):
                for key in self.matches.get(matched.key, ()) if matched is not None else ():
                    prediction = self.predictions[key]
                    if prediction.model is not None and prediction.kind == "train":
                        self.trained_score(prediction.model, node, f"{name}() of correct predictions")
        elif len(arguments) > 1 and METRIC_LIKE.search(name):
            self.hand_scored(arguments)
        if name in PASS_THROUGH:
            held = [self.holds[v.key] for v in (owner, *values) if v is not None and v.key in self.holds]
            if held:
                self.holds[result.key] = set().union(*held)
            return
        if name in CROSS_VALIDATIONS:
            self.cross_validated(node)
        if name in HARMLESS:
            return
        records = [self.record(argument) for argument in arguments]
        if any(records) and PLOTS.search(name) and any(
                self.on_training_rows(record, self.node_rows(argument))
                for record in records if record is not None
                for argument in arguments):
            return  # a plot of the model over its training rows
        for value, record in zip(map(self.observed.get, arguments), records):
            self.escape(value)
            if record is not None:
                self.escaped |= record.keys

    def cross_validated(self, node):
        estimator, features = self.argument(node, 0, "estimator"), self.argument(node, 1, "X")
        estimator, source = self.observed.get(estimator), self.observed.get(features)
        if estimator is None or source is None:
            return
        names = {self.classes[key][1] for key in self.ancestry(estimator) & self.classes.keys()
                 if self.classes[key][0] not in TRANSFORMER_MODULES}
        self.models.append(Model(set(), set(), None, lineage=set(source.lineage),
                                 classes=frozenset(names), held_out=True, checked=True))

    def iterate(self, target, iterable):
        """The loop variable stands for every model in the iterated container."""
        value = self.observed.get(iterable)
        if value is None:
            return
        self.escaped |= self.holds.get(value.key, set())
        ancestry = self.ancestry(value)
        for name in ast.walk(target):
            if isinstance(name, ast.Name):
                key = self.root(self.analyzer.name(name.id).key)
                self.iterated.setdefault(key, set()).update(self.roots_of(value))
                if ancestry & self.classes.keys():
                    self.extra[key] = self.extra.get(key, frozenset()) | ancestry

    def assigned(self, target, original, updated, value):
        """An item or attribute of a value was assigned: updated replaces original."""
        rows = self.rows(original)
        # An array of zeros that is filled in no longer holds typed rows.
        self.row_tokens[updated.key] = self.token("filled", updated.key) if rows in self.typed else rows
        if original.key in self.unpacked:
            self.unpacked.add(updated.key)
        self.roots[updated.key] = self.root(original.key)
        self.holds[updated.key] = {self.root(value.key)}.union(
            self.holds.get(original.key, ()), self.holds.get(value.key, ()))
        # The name now refers to another model, or to another name of a known one.
        reference = self.reference(target)
        self.records.pop(reference, None)
        if self.root(value.key) in self.records:
            self.records[reference] = self.records[self.root(value.key)]
        column = target.attr if isinstance(target, ast.Attribute) else self.analyzer.column_name(target)
        keys = value.lineage & self.predictions.keys() if self.predictions else set()
        if column is not None and (keys or self.in_columns):
            keys -= set().union(*(self.predictions[key].inputs for key in keys))
            self.columns[self.root(original.key), column] = keys
            self.in_columns |= keys

    def finish(self):
        """Findings for models never evaluated on rows they were not trained on."""
        checked = [model for model in self.models if model.checked and model.classes]
        for model in self.models:
            if model.site is None or model.held_out or model.keys & self.escaped:
                continue
            if model.defining is not None and (
                    model.unknown_origin or model.defining in self.analyzer.called
                    or self.returned(model)):
                continue  # the caller may evaluate it
            # Refitting the chosen kind of model on all rows after a held-out score.
            lineage = self.analyzer.through_splits(model.lineage)
            if any(model.classes & other.classes
                   and lineage & self.analyzer.through_splits(other.lineage) for other in checked):
                continue
            yield model.site

    @staticmethod
    def returned(model):
        return any(isinstance(name, ast.Name) and name.id in model.names
                   for statement in ast.walk(model.defining)
                   if isinstance(statement, (ast.Return, ast.Global)) or isinstance(statement, ast.Yield)
                   for name in ast.walk(statement)) or "self" in model.names


def public_module(package):
    """sklearn.cluster for sklearn.cluster._kmeans or the old sklearn.cluster.k_means_."""
    return ".".join(package.split(".")[:2])
