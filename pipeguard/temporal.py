"""PG008: time-series leakage through shuffled lag features or future-looking features.

Values already carry the keys of everything they derive from. This module adds marker
keys to that lineage for operations that tie a row to its neighbours, and takes them out
again where the link is lost: a column that is not selected, a row filter, an aggregate.
"""

import ast
from dataclasses import dataclass, replace
import re


WINDOWS = {"rolling", "ewm", "expanding"}
SHIFTS = {"shift", "diff", "pct_change"}
# Aggregates of a lag, such as each customer's mean gap between orders, describe a whole
# group or column. Rows of the result are no longer neighbours in time.
REDUCERS = {
    "agg", "aggregate", "all", "any", "argmax", "argmin", "autocorr", "average", "corr", "count",
    "cov", "describe", "idxmax", "idxmin", "item", "kurt", "kurtosis", "max", "mean", "median",
    "min", "mode", "nunique", "percentile", "pivot_table", "prod", "quantile", "sem", "size",
    "skew", "std", "sum", "unique", "value_counts", "var",
}
ONE_ROW_PER_GROUP = {"apply", "first", "head", "last", "nth", "tail"}
# Arguments of these select or name rows; they do not become feature values. The
# cumulative sum of `state != state.shift()` numbers the runs of equal values.
ROW_SELECTORS = {"fillna", "groupby", "isin", "query", "reindex", "truncate"}
ROW_LABELS = {"axes", "columns", "dtypes", "empty", "index", "ndim", "shape", "size"}
FRAME_VIEWS = {"T", "at", "dt", "iat", "iloc", "ix", "loc", "str", "values"}
MASK_METHODS = {
    "between", "contains", "duplicated", "eq", "ge", "gt", "isin", "isna", "isnull", "le", "lt",
    "ne", "notna", "notnull", "startswith", "endswith",
}
SHUFFLED_SPLITTERS = {
    "RepeatedKFold", "RepeatedStratifiedKFold", "ShuffleSplit", "StratifiedShuffleSplit",
}
OPTIONAL_SHUFFLE = {"KFold", "StratifiedKFold"}
CROSS_VALIDATION = {"cross_val_score", "cross_validate", "cross_val_predict"}
SEARCHES = {"GridSearchCV", "RandomizedSearchCV"}
# Tomorrow's holidays and promotions are known today, so shifting them back is fine.
KNOWN_AHEAD = {
    "calendar", "dayofweek", "dow", "holiday", "holidays", "month", "promo", "promotion",
    "schedule", "scheduled", "season", "weekday", "weekend",
}
TARGET_NAME = re.compile(r"(^|[^a-z])(y|target|label|outcome)s?([^a-z]|$)", re.IGNORECASE)
# A difference stored under such a name is the target; "target_lag_1" is a feature.
PLAIN_TARGET = re.compile(r"(y|target|label|outcome)s?", re.IGNORECASE)
WILDCARD = "\0"  # the unknown part of a column name such as f"lag_{i}"


@dataclass(frozen=True)
class Signal:
    """One operation that relates a row to earlier or later rows."""
    kind: str  # lag, lead, centered, bfill, ffill or descending
    finding: object
    # The column holding the result, if known, and the one it was computed from.
    column: "str | None" = None
    origin: "str | None" = None
    # True once the result was written to a named column of a frame.
    assigned: bool = False
    # Set in the parts of a split frame, for a finding that depends on the model's features.
    held: "HeldFindings | None" = None


@dataclass(eq=False)
class HeldFindings:
    """Findings of a split of one whole frame, whose columns include the target.

    They count only for columns a model learns from, which a later fit shows.
    """
    parts: set  # keys of the parts of the split
    signals: list
    # The split itself, when it is the finding; otherwise the signals are.
    site: object = None
    decided: bool = False


@dataclass(frozen=True)
class Columns:
    """Column names a list holds, or every column except these."""
    names: frozenset
    inverted: bool = False

    def __contains__(self, column):
        return any(same_column(column, name) for name in self.names) != self.inverted


ROWS = object()  # an index that selects rows, not columns


def same_column(first, second):
    return (first == second or WILDCARD in first and covers(first, second)
            or WILDCARD in second and covers(second, first))


def covers(pattern, name):
    """Whether a name with unknown parts can stand for another name.

    A regular expression takes exponential time for a name such as f"{a}_{b}_{c}_{d}".
    """
    start, *middle, end = pattern.split(WILDCARD)
    position, limit = len(start), len(name) - len(end)
    if position > limit or not (name.startswith(start) and name.endswith(end)):
        return False
    for part in middle:
        found = name.find(part, position, limit)
        if found < 0:
            return False
        position = found + len(part)
    return True


def keyword(node, name):
    return next((kw.value for kw in node.keywords if kw.arg == name), None)


def argument(node, position, name):
    return node.args[position] if len(node.args) > position else keyword(node, name)


def is_constant(node, *values):
    return isinstance(node, ast.Constant) and any(
        node.value is value or type(node.value) is type(value) and node.value == value
        for value in values)


def full_slice(node):
    return (isinstance(node, ast.Slice) and node.lower is None and node.upper is None
            and (node.step is None or is_constant(node.step, 1)))


def reversed_slice(node):
    return (isinstance(node, ast.Slice) and node.lower is None and node.upper is None
            and isinstance(node.step, ast.UnaryOp) and isinstance(node.step.op, ast.USub)
            and is_constant(node.step.operand, 1))


def scalar_index(node):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node = node.operand
    return isinstance(node, ast.Constant) and type(node.value) is int


class TemporalRules:
    """The PG008 part of Analyzer; see the calls to temporal_* methods there."""

    def temporal_setup(self):
        self.signals: dict[int, Signal] = {}
        self.held_findings: list[HeldFindings] = []
        # Column lists and masks by the key of the value they were assigned from.
        self.column_lists: dict[int, object] = {}
        # What a stored rolling window or groupby object is, by value key.
        self.openers: dict[int, str] = {}
        self.shuffled: set[int] = set()
        self.call_details: dict[ast.Call, tuple] = {}

    # Markers

    def markers(self, value):
        return value.lineage & self.signals.keys() if self.signals else frozenset()

    def with_markers(self, value, markers):
        lineage = value.lineage - self.signals.keys() | frozenset(markers)
        return value if lineage == value.lineage else replace(value, lineage=lineage)

    def mark(self, signal):
        key = next(self.next_key)
        self.signals[key] = signal
        return key

    def relabel(self, markers, column, assigned=False):
        """Copies of the feature markers under another column name."""
        return {self.mark(replace(self.signals[key], column=column, assigned=assigned))
                for key in markers if self.signals[key].kind not in ("ffill", "descending")}

    def keep_columns(self, markers, columns):
        """Markers left after selecting columns; an unknown selection keeps no named one."""
        return {key for key in markers if self.signals[key].column is None
                or (self.signals[key].column in columns if columns is not None
                    else self.signals[key].held is not None)}

    def without_signals(self, value, labels):
        """The value after its columns with these literal labels are dropped."""
        return self.with_markers(value, self.keep_columns(
            self.markers(value), Columns(frozenset(labels), True)))

    def update_names(self, values, markers):
        """An in-place change: give every variable holding one of the values new markers."""
        for name, binding in list(self.bindings.items()):
            if any(binding is value for value in values):
                self.bindings[name] = self.with_markers(binding, markers)

    # Column names

    def text(self, node):
        """A column name, with WILDCARD for the parts that are not literal, or None."""
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, str) else None
        if isinstance(node, ast.JoinedStr):
            name = "".join(part.value if isinstance(part, ast.Constant) else WILDCARD
                           for part in node.values)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = self.text(node.left), self.text(node.right)
            if left is None and right is None:
                return None
            name = (WILDCARD if left is None else left) + (WILDCARD if right is None else right)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) and is_text(node.left):
            name = re.sub(r"%[-\d.]*[a-z]", WILDCARD, node.left.value)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "format" and is_text(node.func.value)):
            name = re.sub(r"\{[^}]*\}", WILDCARD, node.func.value.value)
        elif isinstance(node, ast.Name) and node.id in self.bindings:
            constant = self.bindings[node.id].constant
            return constant[0] if constant and isinstance(constant[0], str) else None
        else:
            return None
        return name if name.strip(WILDCARD) else None

    def columns(self, node):
        """The Columns an expression names, ROWS for a row mask, or None if unknown."""
        name = self.text(node)
        if name is not None:
            return Columns(frozenset({name}))
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            found = [self.columns(element.value if isinstance(element, ast.Starred) else element)
                     for element in node.elts]
            return union(found)
        if isinstance(node, ast.Name):
            value = self.bindings.get(node.id)
            if value is None:
                return None
            if value.key in self.column_lists:
                return self.column_lists[value.key]
            names = [item.constant[0] if item.constant else None for item in value.items]
            if names and all(isinstance(name, str) for name in names):
                return Columns(frozenset(names))
            return None
        if isinstance(node, (ast.Compare, ast.BoolOp)) or isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.BitAnd, ast.BitOr)):
            return ROWS
        if isinstance(node, ast.UnaryOp):
            return ROWS if isinstance(node.op, ast.Invert) else None
        if isinstance(node, ast.BinOp):
            left, right = self.columns(node.left), self.columns(node.right)
            if isinstance(node.op, ast.Add):
                return union([left, right])
            if isinstance(node.op, ast.Sub):
                return difference(left, right)
            return None
        if isinstance(node, ast.ListComp):
            return self.comprehension_columns(node)
        if isinstance(node, ast.Attribute) and node.attr == "columns":
            frame = node.value
            if isinstance(frame, ast.Call) and isinstance(frame.func, ast.Attribute):
                if frame.func.attr != "drop":
                    return None
                return difference(Columns(frozenset(), True), self.dropped(frame))
            return Columns(frozenset(), True)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in {"list", "set", "sorted", "tuple"} and len(node.args) == 1:
                    return self.columns(node.args[0])
                return None
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in {"tolist", "to_list", "copy"}:
                    return self.columns(node.func.value)
                if node.func.attr in {"difference", "drop"} and len(node.args) == 1:
                    base = self.columns(node.func.value)
                    return difference(base, self.columns(node.args[0]))
                if node.func.attr in MASK_METHODS:
                    return ROWS
        return None

    def comprehension_columns(self, node):
        if len(node.generators) != 1:
            return None
        generator = node.generators[0]
        if not (isinstance(node.elt, ast.Name) and isinstance(generator.target, ast.Name)
                and node.elt.id == generator.target.id):
            name = self.text(node.elt)
            return Columns(frozenset({name})) if name is not None else None
        target = generator.target.id
        result = self.columns(generator.iter)
        for test in generator.ifs:
            if isinstance(test, ast.Compare) and len(test.ops) == 1:
                left, operator, right = test.left, test.ops[0], test.comparators[0]
                if isinstance(left, ast.Name) and left.id == target:
                    if isinstance(operator, (ast.NotIn, ast.NotEq)):
                        result = difference(result, self.columns(right))
                        continue
                elif (is_text(left) and isinstance(operator, ast.In)
                      and isinstance(right, ast.Name) and right.id == target):
                    result = Columns(frozenset({WILDCARD + left.value + WILDCARD}))
                    continue
            return None
        return result

    def dropped(self, node):
        """Columns removed by a drop call, ROWS if it removes rows, None if unknown."""
        named = keyword(node, "columns")
        if named is not None:
            return self.columns(named)
        axis = argument(node, 1, "axis")
        if is_constant(axis, 1, "columns"):
            labels = argument(node, 0, "labels")
            return self.columns(labels) if labels is not None else None
        return ROWS

    def temporal_names(self, node, result):
        """Remember which columns an assigned list or mask selects."""
        columns = self.columns(node)
        if columns is not None:
            self.column_lists[result.key] = columns

    # Hooks

    def temporal_attribute(self, node, result):
        """df.price selects a column; df.index and similar hold no feature values."""
        markers = self.markers(result)
        if not markers or node.attr in FRAME_VIEWS:
            return result
        if node.attr in ROW_LABELS:
            return self.with_markers(result, ())
        if isinstance(node.value, ast.Name) and node.value.id in {"self", "cls"}:
            return result
        return self.with_markers(
            result, self.keep_columns(markers, Columns(frozenset({node.attr}))))

    def temporal_subscript(self, node, owner, result):
        if not self.markers(result) and not reversed_slice(node.slice):
            return result
        accessor = node.value.attr if isinstance(node.value, ast.Attribute) else ""
        index, markers = node.slice, self.markers(owner)
        if accessor not in ("iloc", "loc"):
            accessor = ""
        if isinstance(index, ast.Tuple) and (accessor or any(
                isinstance(part, ast.Slice) for part in index.elts)):
            rows, selected = index.elts[0], index.elts[1] if len(index.elts) > 1 else None
            if selected is not None and not full_slice(selected):
                columns = self.columns(selected) if accessor == "loc" else None
                markers = self.keep_columns(markers, columns if columns is not ROWS else None)
        elif accessor or isinstance(index, ast.Slice):
            rows = index
        else:
            rows, columns = None, self.columns(index)
            if scalar_index(index):
                rows = index
            elif columns is not ROWS:
                markers = self.keep_columns(markers, columns)
        if rows is not None and accessor != "loc" and scalar_index(rows):
            return self.with_markers(result, ())
        if rows is not None and reversed_slice(rows):
            markers = {*markers, self.mark(Signal("descending", None))}
        # Markers of the index itself filter rows and are not part of the result.
        return self.with_markers(result, markers)

    def temporal_dict(self, node):
        """{"lag": df["x"].shift(1)}: the key names the column of a later DataFrame."""
        parts = []
        for key, child in zip(node.keys, node.values):
            if key is not None:
                parts.append(self.expression(key))
            value = self.expression(child)
            markers = self.markers(value)
            name = self.text(key) if key is not None else None
            if markers and name is not None and not any(
                    self.signals[marker].assigned for marker in markers):
                value = self.with_markers(value, self.relabel(markers, name, True))
            parts.append(value)
        return self.value(parts)

    def temporal_assignment(self, target, original, value):
        """df["lag"] = ...: the frame and the value, with markers named by the column."""
        markers, held = self.markers(value), self.markers(original)
        if not markers and not held:
            return original, value
        if isinstance(target, ast.Attribute):
            if target.attr == "columns":
                kept = {key for key in held if self.signals[key].kind in ("ffill", "descending")}
                return self.with_markers(original, kept | self.relabel(held - kept, None)), value
            return original, value
        index, partial = target.slice, False
        if isinstance(index, ast.Tuple) and len(index.elts) == 2:
            partial = not full_slice(index.elts[0])
            index = index.elts[1]
        columns = self.columns(index)
        if not isinstance(columns, Columns) or columns.inverted:
            return original, self.with_markers(value, self.relabel(markers, None))
        if not partial and not any(WILDCARD in name for name in columns.names):
            # The old content of the column is gone.
            original = self.with_markers(original, {
                key for key in held if self.signals[key].column not in columns.names})
        renamed = [self.relabel(markers, name, True) for name in sorted(columns.names)]
        return original, self.with_markers(value, frozenset().union(*renamed))

    def visit_Delete(self, node):
        for target in node.targets:
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                frame = self.name(target.value.id)
                columns = difference(Columns(frozenset(), True), self.columns(target.slice))
                self.update_names([frame], self.keep_columns(self.markers(frame), columns))
        super().visit_Delete(node)

    def temporal_call(self, node, result):
        """Adjust the markers of a call's result, and check splits and model fits."""
        details = self.call_details.pop(node, None)
        if details is None:
            return result
        owner, method, qualified, args, keywords = details
        package, _, member = qualified.rpartition(".")
        if package == "sklearn.model_selection":
            result = self.temporal_model_selection(node, member, result, args, keywords)
        if owner is None:
            if self.is_builtin(node.func, "float", "len", "max", "min", "sum") or (
                    package == "numpy" and member.removeprefix("nan") in REDUCERS):
                return self.with_markers(result, ())
            return result
        source = args[0] if args else keywords.get("X")
        if method == "split" and owner.key in self.shuffled:
            self.check_shuffled(node, source)
        if method == "fit":
            if owner.key in self.shuffled:
                self.check_shuffled(node, source)
            target = args[1] if len(args) > 1 else keywords.get("y")
            if source is not None and target is not None:
                self.temporal_features(source, target)
            return result
        if package == "numpy" and member.removeprefix("nan") in REDUCERS:
            return self.with_markers(result, ())
        if owner.qualified or owner.key in self.project.module_values:
            return result
        return self.temporal_method(node, owner, method, args, keywords, result)

    def temporal_method(self, node, owner, method, args, keywords, result):
        """The markers after a method of a frame, a column, a group or a window."""
        base = node.func.value
        if method in {"append", "extend", "insert", "remove"} and isinstance(base, ast.Name):
            self.temporal_list(node, method, owner, args)
        if method in WINDOWS or method == "groupby":
            self.openers[result.key] = method
        opener = self.opener(base)
        markers, held = self.markers(result), self.markers(owner)
        across = (is_constant(keyword(node, "axis"), 1, "columns")
                  or isinstance(base, ast.Attribute) and base.attr == "T")
        created = None if across else self.operation(node, method, held)
        inplace = is_constant(keyword(node, "inplace"), True)
        if created is not None:
            origin = self.origin_column(base)
            markers = set(markers) | {
                self.mark(Signal(kind, self.location(node, "PG008", message), origin, origin))
                for kind, message in created}
        elif not markers and method not in ("assign", "sort_values", "sort_index"):
            return result
        elif method in REDUCERS:
            if opener not in WINDOWS and not across:
                markers = set()
        elif method in ONE_ROW_PER_GROUP and opener == "groupby":
            markers = markers - held
        elif method == "drop_duplicates" and (node.args or keyword(node, "subset") is not None):
            markers = set()
        elif method == "cumsum":
            markers = markers - {key for key in markers if self.signals[key].kind == "lag"}
        elif method in ROW_SELECTORS:
            markers = held
        elif method == "drop":
            columns = self.dropped(node)
            markers = held if columns is ROWS else self.keep_columns(
                held, difference(Columns(frozenset(), True), columns))
        elif method == "pop" and node.args:
            columns = self.columns(node.args[0])
            self.update_names([owner], self.keep_columns(
                held, difference(Columns(frozenset(), True), columns)))
            markers = self.keep_columns(held, columns)
        elif method == "assign":
            markers = set(held)
            for name, value in self.assigned_values(node, owner, keywords):
                markers |= self.relabel(self.markers(value), name, True)
        elif method in {"rename", "add_prefix", "add_suffix", "set_axis"}:
            markers = self.renamed(node, method, held)
        elif method in {"sort_values", "sort_index"}:
            ascending = keyword(node, "ascending")
            descending = is_constant(ascending, False) or isinstance(ascending, ast.List) and any(
                is_constant(element, False) for element in ascending.elts)
            markers = {key for key in held if self.signals[key].kind != "descending"}
            if descending:
                markers.add(self.mark(Signal("descending", None)))
        else:
            return result
        if inplace:
            self.update_names([owner, result], markers)
        return self.with_markers(result, markers)

    def operation(self, node, method, held):
        """The signals (kind, message) a pandas method creates, or None."""
        kinds = {self.signals[key].kind for key in held}
        allowed = {"periods", "freq", "axis", "fill_value", "fill_method", "limit", "suffix"}
        if method in SHIFTS and all(kw.arg in allowed for kw in node.keywords):
            direction = self.direction(argument(node, 0, "periods"))
            if direction == 0:
                return None
            if direction > 0:
                return [("lag", f".{method}()")]
            if "descending" in kinds:
                return [("lag", f".{method}()")]
            return [("lead", f".{method}() with a negative period copies later rows into a feature; "
                     "use it only for the target")]
        if method in WINDOWS:
            created = [("lag", f".{method}()")]
            if method == "rolling" and is_constant(argument(node, 2, "center"), True):
                created.append(("centered", "rolling(center=True) averages later rows into a "
                                "feature; use a trailing window"))
            return created
        fill = method if method in {"bfill", "backfill", "ffill", "pad"} else (
            argument(node, 1, "method") if method == "fillna" else None)
        if isinstance(fill, ast.Constant):
            fill = fill.value
        if fill in ("ffill", "pad"):
            return [("ffill", "")]
        # After a forward fill only the gaps before the first observation are left.
        if fill in ("bfill", "backfill") and not kinds & {"ffill", "descending"}:
            return [("bfill", f"{method} fills gaps in a time series with later values; "
                     "fill forward or drop the rows")]
        return None

    def direction(self, node):
        """1 for a shift from earlier rows (also if unknown), -1 from later rows, 0 for none."""
        if node is None:
            return 1
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self.direction(node.operand)
        value = None
        if isinstance(node, ast.Constant):
            value = node.value
        elif isinstance(node, ast.Name) and node.id in self.bindings:
            constant = self.bindings[node.id].constant
            value = constant[0] if constant else None
        if isinstance(value, (int, float)):
            return (value > 0) - (value < 0)
        return 1

    def origin_column(self, node):
        """The column a chain such as df.groupby("id")["sales"] ends in, if literal."""
        while isinstance(node, (ast.Subscript, ast.Attribute, ast.Call)):
            if isinstance(node, ast.Subscript):
                found = self.columns(node.slice)
                if isinstance(found, Columns) and not found.inverted and len(found.names) == 1:
                    return next(iter(found.names))
                node = node.value
            elif isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name) and node.attr not in FRAME_VIEWS | ROW_LABELS:
                    return node.attr if node.value.id not in {"self", "cls"} else None
                node = node.value
            else:
                node = node.func.value if isinstance(node.func, ast.Attribute) else None
        return None

    def opener(self, node):
        """The rolling, ewm, expanding or groupby call that a method is applied to."""
        while isinstance(node, (ast.Subscript, ast.Attribute)):
            node = node.value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            return node.func.attr
        if isinstance(node, ast.Name) and node.id in self.bindings:
            return self.openers.get(self.bindings[node.id].key)
        return None

    def temporal_list(self, node, method, owner, args):
        """Follow lists of column names and of lagged frames that grow in place."""
        added = args[-1] if args else None
        if method != "remove" and added is not None and self.markers(added):
            # Copies, so the list shares no other lineage with the frame.
            copies = {self.mark(self.signals[key]) for key in self.markers(added)}
            self.update_names([owner], self.markers(owner) | copies)
        known = self.columns(node.func.value)
        if isinstance(known, Columns):
            new = self.columns(node.args[-1]) if node.args else None
            self.column_lists[owner.key] = (
                difference(known, new) if method == "remove" else union([known, new]))

    def assigned_values(self, node, owner, keywords):
        """The columns created by df.assign(name=value), calling lambdas on the frame."""
        for item in node.keywords:
            if item.arg is None:
                continue
            function = item.value
            if isinstance(function, ast.Lambda) and function.args.args:
                saved = self.bindings
                self.bindings = {**saved, function.args.args[0].arg: owner}
                try:
                    yield item.arg, self.expression(function.body)
                finally:
                    self.bindings = saved
            else:
                yield item.arg, keywords[item.arg]

    def renamed(self, node, method, held):
        """Markers after renaming columns; names that cannot be resolved become unknown."""
        mapping = argument(node, 0, "mapper") if method == "rename" else None
        named = keyword(node, "columns") if method == "rename" else None
        name = self.text(mapping) if mapping is not None else None
        result = set()
        for key in held:
            signal = self.signals[key]
            column, assigned = name, signal.assigned
            if isinstance(named, ast.Dict):
                column = signal.column
                for old, new in zip(named.keys, named.values):
                    if old is not None and column is not None and self.text(old) == signal.column:
                        column = self.text(new)
            if signal.kind in ("ffill", "descending") or column == signal.column:
                result.add(key)
            else:
                result.add(self.mark(replace(signal, column=column,
                                             assigned=assigned and column is not None)))
        return result

    # Checks

    def temporal_model_selection(self, node, member, result, args, keywords):
        shuffle = keyword(node, "shuffle")
        if member in SHUFFLED_SPLITTERS or member in OPTIONAL_SHUFFLE and is_constant(shuffle, True):
            self.shuffled.add(result.key)
        elif member in SEARCHES:
            if "cv" in keywords and keywords["cv"].key in self.shuffled:
                self.shuffled.add(result.key)
        elif member in CROSS_VALIDATION:
            features = args[1] if len(args) > 1 else keywords.get("X")
            target = args[2] if len(args) > 2 else keywords.get("y")
            if features is not None:
                self.temporal_features(features, target)
                if "cv" in keywords and keywords["cv"].key in self.shuffled:
                    self.check_shuffled(node, features)
        elif member == "train_test_split":
            # Options passed as **kwargs or computed at run time may turn shuffling off.
            if args and None not in keywords and (shuffle is None or is_constant(shuffle, True)):
                lags = self.lags(args[0])
                if lags and len(args) == 1:
                    items = self.hold_findings(result.items, lags, self.location(node, "PG008", ""))
                    return replace(result, items=items)
                self.report_shuffled(self.location(node, "PG008", ""), lags)
        return result

    def lags(self, features):
        return [self.signals[key] for key in self.markers(features)
                if self.signals[key].kind == "lag"
                and not PLAIN_TARGET.fullmatch(self.signals[key].column or "")]

    def check_shuffled(self, node, features):
        if features is not None:
            self.report_shuffled(self.location(node, "PG008", ""), self.lags(features))

    def report_shuffled(self, site, lags):
        if not lags:
            return
        first = min(signal.finding for signal in lags)
        place = f"cell {first.cell}, line {first.line}" if first.cell else f"line {first.line}"
        finding = replace(
            site, message=f"a shuffled split puts neighbouring rows of a time series in both parts, "
            f"but features use earlier rows ({first.message} at {place}); split by time")
        # A helper called several times can reach the split with different lags.
        if not any(replace(known, message="") == replace(finding, message="")
                   for known in self.diagnostics if known.code == "PG008"):
            self.diagnostics.add(finding)

    def hold_findings(self, parts, signals, site=None):
        """Parts of a split frame that carry the signals until a model shows its features."""
        held = HeldFindings({part.key for part in parts}, signals, site)
        self.held_findings.append(held)
        markers = {self.mark(replace(signal, kind="held", held=held)) for signal in signals}
        return tuple(replace(part, lineage=part.lineage | markers) for part in parts)

    def divide_held(self, source, parts):
        """Parts of a part: a later fit on them decides about the earlier split too."""
        markers = {key for key in self.markers(source) if self.signals[key].held}
        for held in self.held_findings:
            if source.lineage & held.parts:
                held.parts.update(part.key for part in parts)
        return [replace(part, lineage=part.lineage | markers) for part in parts]

    def decide_held(self, features, others=()):
        """Report held findings for the columns in features, and drop those for other columns."""
        if not self.held_findings or features is None:
            return
        for held in self.held_findings:
            if any(value.lineage & held.parts for value in (features, *others)):
                held.decided = True
                self.report_held(held, [
                    self.signals[key] for key in self.markers(features) if self.signals[key].held is held])

    def report_held(self, held, signals):
        if held.site is not None:
            self.report_shuffled(held.site, signals)
        else:
            self.diagnostics.update(signal.finding for signal in signals)

    def finish_temporal(self):
        """Without a model in sight, any column of a split frame may be a feature."""
        for held in self.held_findings:
            if not held.decided:
                self.report_held(held, held.signals)

    def later_rows(self, features):
        """Signals of features that a centered window or a backward fill took from later rows."""
        signals = [self.signals[key] for key in self.markers(features)]
        dated = any(signal.kind in ("lag", "lead") for signal in signals)
        return [signal for signal in signals
                if (signal.kind == "centered" or signal.kind == "bfill" and dated)
                and not PLAIN_TARGET.fullmatch(signal.column or "")]

    def temporal_features(self, features, target=None):
        """Report features computed from later rows, once they reach a split or a model."""
        self.diagnostics.update(signal.finding for signal in self.later_rows(features))
        targets = {self.signals[key].column for key in self.markers(target)} if target else set()
        for signal in [self.signals[key] for key in self.markers(features)]:
            if signal.kind == "lead" and target is not None and signal.assigned:
                # Shifting back is how targets are made, so any doubt means silence.
                known_ahead = KNOWN_AHEAD & {
                    word for name in (signal.column, signal.origin or "")
                    for word in re.split(r"[^a-z]+", name.lower())}
                if not (signal.column in targets or TARGET_NAME.search(signal.column) or known_ahead):
                    self.diagnostics.add(signal.finding)


def is_text(node):
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def union(parts):
    """All columns named by any part, or None if one part is unknown."""
    if not all(isinstance(part, Columns) for part in parts):
        return None
    names = frozenset().union(*(part.names for part in parts if not part.inverted))
    excluded = [part.names for part in parts if part.inverted]
    if excluded:
        return Columns(frozenset.intersection(*excluded) - names, True)
    return Columns(names)


def difference(base, removed):
    if not isinstance(base, Columns) or not isinstance(removed, Columns) or removed.inverted:
        return None
    if base.inverted:
        return Columns(base.names | removed.names, True)
    return Columns(frozenset(name for name in base.names if name not in removed))
