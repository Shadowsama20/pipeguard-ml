"""Decide which learned values matter: fitted state that is used, and statistics that
reach the features of a cross-validation call."""

import ast
from dataclasses import dataclass, field, replace


CALIBRATION = "sklearn.calibration.CalibratedClassifierCV"
FROZEN = "sklearn.frozen.FrozenEstimator"
# Calls on or with a fitted estimator that do not read what it learned.
REPLACE_STATE = {"fit", "fit_transform"}
KEEP_STATE = {"fit", "fit_transform", "partial_fit", "get_params", "set_params"}
# A search this long takes over a gigabyte: thousands of statistics on one frame.
MAX_STEPS = 5_000_000
IGNORE_STATE = {"print", "display", "repr", "type"}


@dataclass(eq=False)
class FittedState:
    """What one fit call left in an estimator, reported once it is both used and split."""
    diagnostics: frozenset
    used: bool = False
    # Its findings held back at a split until the state is used.
    waiting: set = field(default_factory=set)


@dataclass
class Flow:
    """How values were built, shared by the analyzers of one scan."""
    parents: dict = field(default_factory=dict)
    # The data a subscript or method was applied to: df in df[column] or df.groupby(column).
    owners: dict = field(default_factory=dict)
    # Modules and literals identify no rows. A file read starts new ones, whatever
    # variables named the file.
    rowless: set = field(default_factory=set)
    reads: set = field(default_factory=set)
    # Statistic values: their finding, their source, and whether they keep one value per
    # row (groupby(...).transform) or reduce the rows (median).
    statistics: dict = field(default_factory=dict)
    # Statistics already reported, and steps of the search that lead only to those, so
    # that later cross-validation calls on the same frame stay fast.
    reported: set = field(default_factory=set)
    finished: set = field(default_factory=set)
    # Column operations: the labels a selection keeps and whether it is a single column,
    # attributes that may be columns, dropped labels, assigned columns.
    selected: dict = field(default_factory=dict)
    attributes: dict = field(default_factory=dict)
    dropped: dict = field(default_factory=dict)
    assigned: dict = field(default_factory=dict)
    # Every assigned label: frame.Age is a column if "Age" was assigned.
    columns: set = field(default_factory=set)
    # Rows appended one by one: a statistic inside one describes that row alone.
    records: set = field(default_factory=set)
    # Fitted state by estimator, by the data it was fitted on, and by fit_transform output.
    states: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)


def column_labels(value):
    """String labels held by a literal value, also through a variable, or None."""
    if value is None:
        return None
    if value.constant:
        return {value.constant[0]} if isinstance(value.constant[0], str) else None
    if value.items and all(item.constant and isinstance(item.constant[0], str)
                           for item in value.items):
        return {item.constant[0] for item in value.items}
    return None


class LearnedMixin:
    """Hooks called by Analyzer; the state lives in self.project.flow."""

    # Fitted state

    def record_value(self, key, parts, qualified, constant):
        flow = self.project.flow
        flow.parents[key] = tuple([part.key for part in parts])
        if qualified or constant:
            flow.rowless.add(key)
        if flow.states:
            self.use_states(parts)

    def use_states(self, values):
        for value in values:
            for state in self.project.flow.states.get(value.key, ()):
                self.use_state(state)

    def use_state(self, state):
        state.used = True
        self.diagnostics.update(state.waiting)

    def remember_fit(self, owner, method, source, transformed, retains_state):
        """Record the state a fit leaves in its estimator, replacing an earlier fit."""
        flow = self.project.flow
        state = FittedState(frozenset(self.fits.get(transformed.key, ())))
        kept = () if method in REPLACE_STATE else flow.states.get(owner.key, ())
        flow.states[owner.key] = (*kept, state)
        if retains_state and state.diagnostics:
            flow.sources.setdefault(source.key, []).append(state)
            flow.outputs[transformed.key] = state

    def reported_fits(self, key, found):
        """Drop findings of fits whose state has not been used; a later use reports them."""
        states = self.project.flow.sources.get(key, ())
        if not states:
            return found
        reported = set(found)
        for state in states:
            state.waiting |= state.diagnostics & set(found)
            if not state.used:
                reported -= state.diagnostics
        for state in states:
            if state.used:
                reported |= state.waiting
        return reported

    def library_call(self, node, owner, callee, method, qualified, args, keywords, parts):
        """A call whose body is not followed; returns None unless its result is known here."""
        if method == "pop" and args:
            self.remove_columns(node.func.value, owner, column_labels(args[0]))
        if method == "append" and node.args and isinstance(node.args[0], ast.Dict):
            self.project.flow.records.add(args[0].key)
        states = self.project.flow.states
        if owner is not None and method not in KEEP_STATE:
            self.use_states((owner,))
        if not any(part.key in states for part in parts):
            return self.calibration(qualified, args, keywords, parts)
        name = node.func.id if isinstance(node.func, ast.Name) and not callee.qualified else ""
        if name in IGNORE_STATE or qualified == "sklearn.base.clone":
            return self.value(part for part in parts if part.key not in states)
        self.use_states(parts)
        return self.calibration(qualified, args, keywords, parts)

    def use_closure(self, node):
        """A lambda body is not analyzed, but may use an estimator from its scope."""
        if self.project.flow.states:
            self.use_states(self.bindings[name.id] for name in ast.walk(node)
                            if isinstance(name, ast.Name) and name.id in self.bindings)

    def combine_rows(self, value, partitions):
        """fit_transform output selected by, or written into, one part of a split is used."""
        if partitions and self.project.flow.outputs:
            for key in value.lineage & self.project.flow.outputs.keys():
                self.use_state(self.project.flow.outputs[key])

    # Columns

    def select(self, result, owner, index):
        self.combine_rows(owner, index.partitions)
        if len(index.items) == 2 and not index.items[0].constant:
            index = index.items[1]  # frame.loc[rows, columns]
        labels = column_labels(index)
        if labels:
            self.project.flow.selected[result.key] = (frozenset(labels), bool(index.constant))

    def assign_column(self, target, original, value, updated):
        self.combine_rows(value, original.partitions)
        columns = None
        if isinstance(target, ast.Attribute):
            columns = {target.attr}
        elif isinstance(target, ast.Subscript):
            index = target.slice
            if isinstance(index, ast.Tuple) and len(index.elts) == 2:
                index = index.elts[1]
            columns = self.labels(index)
            if columns is None and isinstance(index, ast.Name):
                columns = column_labels(self.bindings.get(index.id))
        if columns:
            self.project.flow.assigned[updated.key] = (value.key, frozenset(columns))
            self.project.flow.columns.update(columns)

    def drop_columns(self, node, owner, result, args, keywords):
        labels = keywords.get("columns")
        if labels is None and (self.keyword_in(node, "axis", (1, "columns")) or (
                len(args) > 1 and args[1].constant in ((1,), ("columns",)))):
            labels = args[0] if args else keywords.get("labels")
        labels = column_labels(labels)
        if labels:
            self.project.flow.dropped[result.key] = frozenset(labels)
            if self.keyword_is(node, "inplace", True):
                self.remove_columns(node.func.value, owner, labels)

    def visit_Delete(self, node):
        for target in node.targets:
            if isinstance(target, ast.Subscript):
                self.remove_columns(target.value, self.expression(target.value),
                                    self.labels(target.slice))

    def remove_columns(self, frame, original, labels):
        """Drop literal columns in place: drop(inplace=True), del frame["a"], pop("a")."""
        if not labels or not isinstance(frame, ast.Name):
            return
        updated = self.without_columns(
            self.value((original,), items=original.items, pieces=original.pieces), dropped=labels)
        updated = self.without_signals(updated, labels)
        self.project.flow.dropped[updated.key] = frozenset(labels)
        self.mutated[original.key] = updated
        for name, binding in self.bindings.items():
            if binding is original:
                self.bindings[name] = updated

    # Statistics before cross-validation

    def record_statistic(self, result, source, name, diagnostic):
        by_row = name.startswith(".transform") or name in ("qcut()", "cut()")
        self.project.flow.statistics[result.key] = (diagnostic, source.key, by_row)

    def rows(self, start, wanted=frozenset()):
        """The values whose rows a value holds, not looking through reducing statistics.

        Stops at the first wanted value, returning only that one.
        """
        flow = self.project.flow
        found, pending = set(), [start]
        while pending:
            key = pending.pop()
            if key in found or key in flow.rowless:
                continue
            if key in wanted:
                return {key}
            found.add(key)
            if key not in flow.reads and flow.statistics.get(key, (None, None, True))[2]:
                pending.extend(flow.parents.get(key, ()))
        return found

    def feature_statistics(self, features):
        """The unreported statistics in the columns a feature matrix still has, and the
        steps searched for them."""
        flow = self.project.flow
        found, seen = set(), set()
        # Each step holds the columns kept (None for all) and dropped further down.
        pending = [(features.key, None, frozenset())]
        while pending:
            step = pending.pop()
            key, kept, dropped = step
            if step in seen or step in flow.finished or key in flow.records:
                continue
            seen.add(step)
            if len(seen) > MAX_STEPS:
                raise MemoryError
            if key in flow.statistics and key not in flow.reported:
                found.add(key)
            labels, single = flow.selected.get(key, (None, False))
            if flow.attributes.get(key) in flow.columns:
                labels, single = frozenset({flow.attributes[key]}), True
            if labels is not None:
                if single:
                    kept = None  # a single column is often used under a new name
                kept = (labels if kept is None else kept & labels) - dropped
                if not kept:
                    continue
                dropped = frozenset()
            dropped |= flow.dropped.get(key, frozenset())
            parents = flow.parents.get(key, ())
            if key in flow.assigned:
                assigned, columns = flow.assigned[key]
                parents = [parent for parent in parents if parent != assigned]
                if columns - dropped if kept is None else columns & kept - dropped:
                    pending.append((assigned, None, frozenset()))
            pending.extend((parent, kept, dropped) for parent in parents)
        return found, seen

    def check_statistics(self, features):
        """Findings for statistics of the cross-validated rows that reach the features."""
        if not features.statistics:
            return
        flow = self.project.flow
        rows = self.rows(features.key)
        found, seen = self.feature_statistics(features)
        for key in found:
            diagnostic, source, _ = flow.statistics[key]
            # A statistic of separate reference data says nothing about these rows.
            if rows & self.rows(source, rows):
                flow.reported.add(key)
                name = diagnostic.message.partition(" ")[0]
                self.diagnostics.add(replace(
                    diagnostic, code="PG004",
                    message=f"{name} learns from features before cross-validation. "
                    "compute it inside each fold using a Pipeline",
                ))
        if found <= flow.reported:
            flow.finished |= seen

    # Cross-validated calibration

    def calibration(self, qualified, args, keywords, parts):
        """CalibratedClassifierCV refits its estimator per fold unless it is already fitted."""
        if qualified == FROZEN:
            return self.value(parts, qualified=FROZEN)
        if qualified != CALIBRATION:
            return None
        estimator = args[0] if args else keywords.get("estimator", keywords.get("base_estimator"))
        folds = args[2] if len(args) > 2 else keywords.get("cv")
        prefit = folds is not None and folds.constant == ("prefit",)
        if prefit or (estimator is not None and estimator.qualified == FROZEN):
            return self.value(parts)
        return self.value(parts, qualified=CALIBRATION)
