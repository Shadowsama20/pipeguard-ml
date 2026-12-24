"""XGBoost, LightGBM, Keras, PyTorch and Polars calls, mapped to the existing rules."""

import ast
from dataclasses import replace


PACKAGES = {"keras", "keras_preprocessing", "lightgbm", "polars", "tensorflow", "tf_keras",
            "torch", "xgboost"}

# Containers of features and labels. Other arguments, such as LightGBM's reference=dtrain,
# only share bin boundaries and must not mix the partitions.
MATRICES = {
    f"{module}.{name}"
    for module, name in (
        ("xgboost", "DMatrix"), ("xgboost", "QuantileDMatrix"),
        ("xgboost", "ExtMemQuantileDMatrix"), ("lightgbm", "Dataset"),
    )
}
# Native training functions: name -> (training data, monitored data) keywords. The
# monitored data is the fourth positional argument in LightGBM and in older XGBoost.
TRAINERS = {
    "xgboost.train": ("dtrain", "evals"),
    "lightgbm.train": ("train_set", "valid_sets"),
}
NATIVE_CV = {"xgboost.cv": "dtrain", "lightgbm.cv": "train_set"}
EARLY_STOPPING_CALLBACKS = {
    "xgboost.callback.EarlyStopping", "lightgbm.early_stopping", "lightgbm.callback.early_stopping",
}
# LightGBM also reads early stopping from params, under these names.
EARLY_STOPPING_PARAMETERS = {
    "early_stopping_round", "early_stopping_rounds", "early_stopping", "n_iter_no_change",
}

KERAS_PACKAGES = {"keras", "keras_preprocessing", "tensorflow", "tf_keras"}
# Layers whose adapt() learns from rows: True if they learn a vocabulary, which is also
# used to encode targets.
ADAPTED_LAYERS = {
    "Normalization": False, "Discretization": False, "FeatureSpace": False,
    "TextVectorization": True, "StringLookup": True, "IntegerLookup": True,
}
KERAS_MODELS = {"Model", "Sequential"}
KERAS_FIT_METHODS = {"adapt", "fit_on_texts", "fit_on_sequences"}
KERAS_TRANSFORM_METHODS = {
    "texts_to_sequences", "texts_to_matrix", "texts_to_sequences_generator",
    "sequences_to_matrix",
}
# Keywords for the first argument, where scikit-learn uses X=.
SOURCE_KEYWORDS = {
    "fit": ("x",), "evaluate": ("x",), "predict": ("x",), "adapt": ("data", "dataset"),
    "fit_on_texts": ("texts",), "texts_to_sequences": ("texts",), "texts_to_matrix": ("texts",),
    "fit_on_sequences": ("sequences",), "sequences_to_matrix": ("sequences",),
}
SOURCE_NAMES = {name for names in SOURCE_KEYWORDS.values() for name in names}

RANDOM_SPLITS = {"torch.utils.data.random_split", "torch.utils.data.dataset.random_split"}
TENSOR_DATASETS = {"torch.utils.data.TensorDataset", "torch.utils.data.dataset.TensorDataset"}

POLARS_READERS = {
    f"{verb}_{kind}" for verb in ("read", "scan")
    for kind in ("csv", "delta", "ipc", "ndjson", "parquet")
} | {"read_avro", "read_excel", "read_json", "read_ods"}
POLARS_COLUMNS = {"all", "col", "exclude"}
# pl.mean("a") is short for pl.col("a").mean().
POLARS_STATISTICS = {"max", "mean", "median", "min", "quantile", "std", "var"}
# Methods that evaluate expressions against the rows of the frame they are called on.
POLARS_CONTEXTS = {"agg", "filter", "select", "select_seq", "with_columns", "with_columns_seq"}
LEARNED_FILLS = {"max", "mean", "min"}
# pl.col("a").list.mean() reduces the list inside each row.
ROW_NAMESPACES = {"arr", "list"}


def disabled(value):
    """Whether an early stopping setting is literally None, False, zero or negative."""
    if not value.constant:
        return False
    setting = value.constant[0]
    return setting is None or (isinstance(setting, (int, float)) and setting <= 0)


class Frameworks:
    """Mixin for Analyzer; every method returns None for calls it does not handle."""

    def start_frameworks(self):
        # Features of a DMatrix, Dataset or TensorDataset, and all its rows by argument.
        self.features = {}
        self.members = {}
        self.boosters = set()
        self.stoppers = set()
        self.keras_models = set()
        self.loaded_models = set()
        # Polars expressions name columns of a frame that is only known where they are
        # used, so their statistics are judged there.
        self.expressions = set()
        self.expression_statistics = set()
        self.grouped_statistics = {}

    def framework_call(self, node, owner, callee, method, qualified, args, keywords):
        for name in SOURCE_KEYWORDS.get(method, ()):
            if owner and name in keywords:
                keywords.setdefault("X", keywords[name])
        package, _, member = qualified.rpartition(".")
        root = package.split(".")[0]
        parts = [*args, *keywords.values()]
        if root in ("xgboost", "lightgbm"):
            result = self.booster_call(node, qualified, args, keywords)
        elif root in KERAS_PACKAGES:
            result = self.keras_factory(package, member, parts)
        elif root == "torch":
            result = self.torch_call(node, qualified, args, keywords)
        elif root == "polars":
            result = self.polars_function(node, package, member, parts)
        else:
            result = None
        if result is not None:
            return result
        if owner is None:
            return self.layer_call(node, callee)
        if method == "create_valid" and owner.key in self.features:
            return self.matrix(args, keywords)
        if method == "evaluate":
            return self.keras_evaluate(node, owner, args, keywords)
        return self.polars_method(node, owner, method, args, keywords)

    # XGBoost and LightGBM native interfaces

    def booster_call(self, node, qualified, args, keywords):
        if qualified in MATRICES:
            return self.matrix(args, keywords)
        if qualified in EARLY_STOPPING_CALLBACKS:
            result = self.value()
            rounds = args[0] if args else keywords.get("stopping_rounds", keywords.get("rounds"))
            if rounds is None or not disabled(rounds):
                self.stoppers.add(result.key)
            return result
        if qualified in NATIVE_CV:
            data = args[1] if len(args) > 1 else keywords.get(NATIVE_CV[qualified])
            if data is not None:
                self.check_cross_validation(self.features.get(data.key, data))
            return self.value()
        if qualified in TRAINERS:
            return self.train_booster(node, qualified, args, keywords)
        return None

    def matrix(self, args, keywords):
        data = args[0] if args else keywords.get("data")
        label = args[1] if len(args) > 1 else keywords.get("label")
        result = self.value(part for part in (data, label) if part is not None)
        if data is not None:
            self.features[result.key] = data
        return result

    def train_booster(self, node, qualified, args, keywords):
        training, monitored = TRAINERS[qualified]
        source = args[1] if len(args) > 1 else keywords.get(training)
        # Not derived from the training or monitored rows: predictions of the booster
        # must not look like data of every partition it has seen.
        result = self.value()
        self.boosters.add(result.key)
        if source is not None:
            self.train_model(node, result, result, source, {}, [source])
        watched = args[3] if len(args) > 3 else keywords.get(monitored)
        lightgbm = qualified.startswith("lightgbm.")
        if watched is None or not self.stops_early(args, keywords, lightgbm):
            return result
        if watched.items and not lightgbm:
            watched = watched.items[-1]  # XGBoost stops on the last entry only
        if "test" in watched.partitions:
            self.diagnostics.add(self.location(
                node, "PG005", f"{monitored} stops training early on the held-out "
                "test partition; use a validation split"
            ))
        return result

    def stops_early(self, args, keywords, lightgbm):
        rounds = keywords.get("early_stopping_rounds")
        if rounds is not None and not disabled(rounds):
            return True
        settings = [keywords.get("callbacks")]
        if lightgbm:
            settings.append(args[0] if args else keywords.get("params"))
        return any(value is not None and value.lineage & self.stoppers for value in settings)

    def dictionary(self, node):
        """A dict literal, noting LightGBM parameters that turn on early stopping."""
        result = self.value(self.expression(child) for child in ast.iter_child_nodes(node))
        for key, value in zip(node.keys, node.values):
            if (isinstance(key, ast.Constant) and key.value in EARLY_STOPPING_PARAMETERS
                    and not (isinstance(value, ast.Constant) and disabled(self.expression(value)))):
                self.stoppers.add(result.key)
        return result

    # Keras

    def keras_factory(self, package, member, parts):
        if member in ADAPTED_LAYERS or (
                member == "Tokenizer" and package.endswith("preprocessing.text")):
            instance = self.value(preprocessor=True)
            if ADAPTED_LAYERS.get(member, True):
                self.target_encoders.add(instance.key)
            return instance
        if member in KERAS_MODELS or member == "load_model":
            model = self.value(parts)
            (self.keras_models if member in KERAS_MODELS else self.loaded_models).add(model.key)
            return model
        return None

    def layer_call(self, node, callee):
        """Calling an adapted layer applies what it learned, like transform()."""
        if not callee.preprocessor or not node.args:
            return None
        function = ast.copy_location(ast.Attribute(node.func, "transform", ast.Load()), node.func)
        return self.call(ast.copy_location(ast.Call(function, node.args, node.keywords), node))

    def keras_evaluate(self, node, owner, args, keywords):
        source = args[0] if args else keywords.get("X")
        if source is None:
            return None
        # evaluate() is a common name: require a Keras model, or a fitted object in code
        # that imports Keras.
        if owner.key not in self.keras_models | self.loaded_models and not (
                self.model_identity(node, owner) in self.trained_on
                and any(value.qualified.split(".")[0] in KERAS_PACKAGES
                        for value in self.bindings.values())):
            return None
        self.evaluate_model(node, owner, "evaluate", source, self.value())
        return self.value()

    def evaluated_model(self, group, identity):
        """None for a loaded model that may be a checkpoint of one evaluated before.

        Reloading the best epoch and scoring it again compares no models.
        """
        if identity in self.loaded_models and any(
                model is not None and model not in self.loaded_models
                for _, model, _ in group.events):
            return None
        return identity

    # PyTorch

    def torch_call(self, node, qualified, args, keywords):
        if qualified in TENSOR_DATASETS and len(args) > 1:
            result = self.value(args)
            self.members[result.key] = args
            return result
        if qualified not in RANDOM_SPLITS:
            return None
        source = args[0] if args else keywords.get("dataset")
        lengths = args[1] if len(args) > 1 else keywords.get("lengths")
        if source is None:
            return None
        sources = self.members.get(source.key)
        if sources is None:
            # The analysis cannot see which part of a custom dataset is the target, so
            # encoders that are normally used on targets are not reported.
            sources = [replace(source, lineage=frozenset(
                key for key in source.lineage if not self.fits.get(key, set()) & self.target_fits
            ))]
        train, held_out = self.random_parts(sources)
        count = len(lengths.items) if lengths is not None else 0
        if count not in (2, 3):
            return self.value()
        parts = [held_out]
        if count == 3:
            train, validation = self.random_parts([train])
            parts.insert(0, validation)
        parts.insert(self.training_position(node, lengths), train)
        return self.value(parts, items=parts)

    def random_parts(self, sources):
        items = self.split(sources).items
        return self.value(items[0::2]), self.value(items[1::2])

    @staticmethod
    def training_position(node, lengths):
        """Which part is for training: the largest literal, the one named so, or the first."""
        sizes = [item.constant[0] if item.constant else None for item in lengths.items]
        if all(isinstance(size, (int, float)) for size in sizes):
            return sizes.index(max(sizes))
        written = node.args[1] if len(node.args) > 1 else next(
            kw.value for kw in node.keywords if kw.arg == "lengths")
        named = [index for index, element in enumerate(getattr(written, "elts", ()))
                 if "train" in ast.unparse(element).lower()
                 # len(data) - n_train is what remains for the other part.
                 and not (isinstance(element, ast.BinOp) and isinstance(element.op, ast.Sub))]
        return named[0] if len(named) == 1 else 0

    # Polars

    def polars_function(self, node, package, member, parts):
        if package == "polars.selectors" or (package == "polars" and member in POLARS_COLUMNS):
            return self.column_expression(parts)
        if package != "polars":
            return None
        if member in POLARS_READERS:
            return self.read(node, parts)
        if member == "concat":
            stacked = not any(kw.arg == "how" and not (
                isinstance(kw.value, ast.Constant)
                and str(kw.value.value).startswith(("vertical", "diagonal"))
            ) for kw in node.keywords)
            return self.concat(node, parts) if stacked else self.value(parts)
        if (member in POLARS_STATISTICS and node.args and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)):
            return self.expression_statistic(
                node, f"pl.{member}()", self.column_expression(parts), parts)
        return None

    def column_expression(self, parts):
        result = self.value(parts)
        self.expressions.add(result.key)
        return result

    def expression_statistic(self, node, name, owner, parts):
        result = self.statistic(node, name, owner, parts)
        if result is not None and owner.lineage & self.expressions:
            self.expression_statistics.update(
                result.statistics.difference(owner.statistics, *(part.statistics for part in parts)))
        return result

    def polars_method(self, node, owner, method, args, keywords):
        parts = [*args, *keywords.values()]
        if owner.qualified.startswith("polars.col."):  # pl.col.price
            self.expressions.add(owner.key)
            owner = replace(owner, qualified="")
        if owner.qualified:
            return None
        if owner.lineage & self.expressions:
            if isinstance(node.func.value, ast.Attribute) and node.func.value.attr in ROW_NAMESPACES:
                return replace(self.value([owner, *parts]), statistics=owner.statistics)
            name = self.statistic_name(node, owner, method)
            if name:
                return self.expression_statistic(node, name, owner, parts)
        if method == "qcut" or (method == "fill_null" and self.keyword_in(
                node, "strategy", LEARNED_FILLS)):
            return self.expression_statistic(node, f".{method}()", owner, parts)
        if method in POLARS_CONTEXTS and any(part.lineage & self.expressions for part in parts):
            return self.polars_context(owner, method, parts)
        if method == "join" and args and not owner.partitions - {"train"}:
            joined = [self.grouped_statistics[key] for key in args[0].lineage
                      if key in self.grouped_statistics]
            if joined:
                return self.value([owner, *parts], statistics=frozenset().union(*joined))
        if method == "to_dummies":
            # The columns created depend on the categories in the rows, as in get_dummies.
            if owner.partitions & {"test", "validation"}:
                return self.value([owner, *parts])
            transformed = self.fit(node, method, owner)
            self.target_fits.update(self.fits.get(transformed.key, ()))
            return transformed
        if method == "sample" and self.keyword_is(node, "with_replacement", True):
            result = self.value([owner, *parts])
            self.overlap(node, result, "sampling with replacement duplicates rows")
            return result
        return None

    def polars_context(self, owner, method, parts):
        """Rows of owner after evaluating expressions on them."""
        result = self.value([owner, *parts],
                            pieces=owner.pieces if method.startswith("with_columns") else ())
        learned = (result.statistics & self.expression_statistics) - owner.statistics
        statistics, combined = result.statistics, result.test_statistics
        if method == "agg":
            # One row per group: across rows only once it is joined back to the data.
            self.grouped_statistics[result.key] = learned
            statistics -= learned
        elif owner.partitions - {"train"}:
            statistics -= learned
            if "with_test" in owner.partitions and not owner.partitions & {"test", "validation"}:
                combined |= {replace(
                    diagnostic, message=diagnostic.message.replace(
                        "contributes a statistic computed before the split",
                        "is computed on data combined with the test file")
                ) for diagnostic in learned}
        return replace(result, lineage=result.lineage - self.expressions,
                       statistics=statistics, test_statistics=combined)
