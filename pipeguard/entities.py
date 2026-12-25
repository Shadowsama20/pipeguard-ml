"""PG009, group leakage: one patient, user or star on both sides of a split.

A row-level split is wrong only when rows belong together, which code rarely states. An id
column is not enough, so a finding needs one of three signs that the author knows about the
groups: ``groups=`` passed to a splitter that ignores it, a feature computed per entity, or a
group-aware split of the same data.
"""

import ast
import re


GROUP_SPLITTERS = {
    "GroupKFold", "GroupShuffleSplit", "LeaveOneGroupOut", "LeavePGroupsOut", "StratifiedGroupKFold",
}
# scikit-learn accepts groups= here and warns "The groups parameter is ignored by KFold".
# PredefinedSplit ignores it too, but its folds may already follow the groups.
IGNORING_SPLITTERS = {
    "KFold", "LeaveOneOut", "LeavePOut", "RepeatedKFold", "RepeatedStratifiedKFold",
    "ShuffleSplit", "StratifiedKFold", "StratifiedShuffleSplit", "TimeSeriesSplit",
}
SPLITTERS = GROUP_SPLITTERS | IGNORING_SPLITTERS
# KFold and StratifiedKFold keep the row order unless shuffle=True, and sorted groups then
# stay almost whole. These scatter the rows of a group whatever the order.
SCATTERING_SPLITTERS = IGNORING_SPLITTERS - {"KFold", "StratifiedKFold", "TimeSeriesSplit"}
# permutation_test_score is left out: its groups= also restricts which labels are permuted.
GROUP_CV_FUNCTIONS = {
    "cross_val_predict", "cross_val_score", "cross_validate", "learning_curve", "validation_curve",
}
# groupby(...) methods that return one value per row, not one per group.
ROW_LEVEL = {
    "bfill", "cumcount", "cummax", "cummin", "cumprod", "cumsum", "diff", "ffill",
    "pct_change", "rank", "shift", "transform",
}
WINDOWS = {"ewm", "expanding", "rolling"}
WINDOW_RESULTS = {"apply", "count", "max", "mean", "median", "min", "quantile", "std", "sum", "var"}
# Calls after which an entity may have a single row left.
COLLAPSING = {"drop_duplicates", "pivot", "pivot_table", "set", "unique", "unstack", "value_counts"}
# Calls that can repeat the rows of a table with one row per entity.
EXPANDING = {"explode", "join", "melt", "merge", "stack"}
ENTITIES = {
    "client", "customer", "employee", "member", "participant", "patient", "person", "player",
    "student", "subject", "user",
}
ENTITY_IDS = {"kepid", "uid"} | {f"{entity}id" for entity in ENTITIES}
# Ids of dates and of closed categories: a model meets the same shops and regions again.
NOT_ENTITIES = {
    "area", "brand", "category", "city", "class", "country", "county", "date", "day",
    "department", "dept", "district", "genre", "hour", "index", "item", "location", "month",
    "product", "province", "region", "row", "shop", "state", "store", "time", "type", "week",
    "year", "zone",
}
JUMPS = (ast.Return, ast.Raise, ast.Continue, ast.Break)


def is_entity(column):
    """True for a column named like the identifier of a person or object: userId, patient_id."""
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", column).lower()
    words = re.findall(r"[a-z0-9]+", snake)
    if not words:
        return False
    if words[-1] == "id":
        return not NOT_ENTITIES & set(words)
    return len(words) == 1 and words[0] in ENTITIES | ENTITY_IDS


class GroupLeakage:
    """Analyzer mixin; every method works on the analyzer's own bindings and values."""

    def init_entities(self):
        # The statements being visited, outermost first, through function calls as well.
        self.statements: list[ast.AST] = []
        self.splitters: dict[int, tuple[str, bool]] = {}
        self.search_cv: dict[int, tuple] = {}
        self.group_bys: dict[int, str] = {}
        # Row-level results computed per entity, with the entity column.
        self.entity_features: dict[int, str] = {}
        # Every name or column holding such a result, including flags such as "is_last".
        self.entity_names: dict[str, str] = {}
        # Results that may hold one row per entity, with the features computed before that.
        self.collapsed: dict[int, frozenset[int]] = {}
        self.expanded: set[int] = set()
        self.row_splits: list[tuple] = []
        self.group_splits: list[tuple] = []
        self.group_sites: set[tuple] = set()

    def visit(self, node):
        self.statements.append(node)
        try:
            if self.entity_names and isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr)):
                self.drop_filtered(node)
            return super().visit(node)
        finally:
            self.statements.pop()

    # Splitters

    def splitter(self, qualified, args, keywords):
        """The value of a splitter or parameter search instance, remembering its settings."""
        value = self.value(qualified=qualified)
        name = qualified.rpartition(".")[2]
        if None in keywords:
            return value  # cv= or shuffle= may hide in **options
        if name in SPLITTERS:
            shuffle = keywords.get("shuffle", args[1] if len(args) > 1 else None)
            shuffled = shuffle is not None and shuffle.constant == (True,)
            self.splitters[value.key] = (name, name in SCATTERING_SPLITTERS
                                         or name in ("KFold", "StratifiedKFold") and shuffled)
        else:
            self.search_cv[value.key] = (keywords.get("cv"),)
        return value

    def folds(self, cv):
        """The (name, scatters rows) of a cv= argument; None when it is not known."""
        if cv is None or cv.constant and (cv.constant[0] is None or type(cv.constant[0]) is int):
            return "an integer or default cv", False
        return self.splitters.get(cv.key)

    def check_groups(self, node, owner, method, qualified, args, keywords):
        """Look at one call for a split; runs before the call is analyzed."""
        if None in keywords:
            return  # **options may hold cv= or shuffle=
        package, _, member = qualified.rpartition(".")
        groups = keywords.get("groups")
        if qualified == "sklearn.model_selection.train_test_split":
            shuffle = keywords.get("shuffle")
            if args and (shuffle is None or shuffle.constant == (True,)):
                self.row_split(node, args, [kw.value for kw in node.keywords if kw.arg == "stratify"])
            return
        if package == "sklearn.model_selection" and member in GROUP_CV_FUNCTIONS:
            folds = self.folds(keywords.get("cv"))
            data = args[1:3] or [keywords[name] for name in ("X", "y") if name in keywords]
        elif owner and owner.key in self.splitters and method == "split":
            folds = self.splitters[owner.key]
            data = args[:2] or [keywords[name] for name in ("X", "y") if name in keywords]
            groups = args[2] if len(args) > 2 else groups
        elif owner and owner.key in self.search_cv and method == "fit":
            folds = self.folds(*self.search_cv[owner.key])
            data = args[:2] or [keywords[name] for name in ("X", "y") if name in keywords]
        else:
            return
        if folds is None or not data:
            return
        name, scatters = folds
        if name in GROUP_SPLITTERS:
            self.group_split([*data, *([groups] if groups is not None else [])])
            return
        if groups is not None and groups.constant != (None,):
            self.report_group(self.group_site(
                node, f"groups= is ignored by {name}, so rows of one group can be in both the "
                "training and the evaluation fold; use GroupKFold or StratifiedGroupKFold"
            ))
        if scatters:
            self.row_split(node, data)

    def group_site(self, node, message):
        return self.location(node, "PG009", message)

    @staticmethod
    def site_key(diagnostic):
        return diagnostic.path, diagnostic.cell, diagnostic.line, diagnostic.column

    def report_group(self, diagnostic):
        """Report each split once, whichever sign of groups was found first."""
        site = self.site_key(diagnostic)
        if site not in self.group_sites:
            self.group_sites.add(site)
            self.diagnostics.add(diagnostic)

    def row_split(self, node, data, stratified=()):
        """A split that scatters rows: check it against the entities and group splits seen."""
        lineage = data[0].lineage
        features = lineage & self.entity_features.keys()
        for key in lineage & self.collapsed.keys():
            features -= self.collapsed[key]
        for column in sorted({self.entity_features[key] for key in features}):
            if any(isinstance(part, ast.Constant) and part.value == column
                   for expression in stratified for part in ast.walk(expression)):
                continue  # rows of every entity on both sides on purpose
            self.report_group(self.group_site(
                node, f"a feature is computed per {column!r}, but this split scatters rows, "
                f"so the same {column!r} can be in both training and evaluation data; use a "
                "group-aware splitter such as GroupShuffleSplit or GroupKFold"
            ))
        # location() names the call that led here, so it is built while the call is open.
        site = self.group_site(
            node, "this split scatters rows of data that is also split by group in this code, so "
            "one group can be in both parts; use a group-aware splitter here as well"
        )
        split = ({source.key for source in data}, self.through_splits(lineage),
                 self.statement_path(), site)
        self.row_splits.append(split)
        for other in self.group_splits:
            self.compare_splits(split, other)

    def statement_path(self):
        return [*self.statements, *(frame.function.node for frame in self.frames)]

    def group_split(self, data):
        lineage = self.through_splits(frozenset().union(*(source.lineage for source in data)))
        split = ({source.key for source in data}, lineage, self.statement_path())
        self.group_splits.append(split)
        for other in self.row_splits:
            self.compare_splits(other, split)

    def compare_splits(self, row, group):
        row_keys, row_lineage, row_path, site = row
        if self.site_key(site) in self.group_sites:
            return  # reported already
        group_keys, group_lineage, group_path = group
        # One must be derived from the other; two frames built from one source are unclear.
        if not (row_keys & group_lineage or group_keys & row_lineage):
            return
        if (row_lineage - group_lineage) & self.collapsed.keys():
            return  # it splits the list of entities or an aggregate, not their rows
        if row_keys & group_lineage and (group_lineage - row_lineage) & self.expanded:
            return  # perhaps a table with one row per entity, merged into the rows
        if not exclusive(row_path, group_path):
            self.report_group(site)

    # Entity columns

    def note_entities(self, node, result):
        """Remember what a finished call says about entities and rows."""
        name = node.func.attr if isinstance(node.func, ast.Attribute) else (
            node.func.id if isinstance(node.func, ast.Name) else "")
        if name == "groupby":
            column = self.entity_column(node)
            if column is not None:
                self.group_bys[result.key] = column
        elif name in COLLAPSING:
            self.collapsed[result.key] = result.lineage & self.entity_features.keys()
        elif name in EXPANDING:
            self.expanded.add(result.key)
        elif name not in WINDOWS and isinstance(node.func, ast.Attribute):
            grouped, row_level = self.grouped_by(node)
            if grouped is None:
                return
            if not row_level:
                self.collapsed[result.key] = result.lineage & self.entity_features.keys()
                return
            names, filters = self.stored_names(), self.compared(node)
            if not filters:
                self.entity_features[result.key] = grouped
            elif not names:
                self.forget_entity({grouped})
            self.entity_names.update(dict.fromkeys(names | {grouped}, grouped))

    def entity_column(self, node):
        """The entity among the literal columns of a groupby call."""
        by = node.args[0] if node.args else next(
            (kw.value for kw in node.keywords if kw.arg == "by"), None)
        for key in by.elts if isinstance(by, (ast.List, ast.Tuple)) else [by]:
            column = None
            if isinstance(key, ast.Name) and self.name(key.id).constant:
                column = self.name(key.id).constant[0]  # ID = "patient_id"
            elif isinstance(key, ast.Constant):
                column = key.value
            elif isinstance(key, ast.Subscript) and isinstance(key.slice, ast.Constant):
                column = key.slice.value  # df.groupby(df["patient_id"])
            if isinstance(column, str) and is_entity(column):
                return column
        return None

    def grouped_by(self, node):
        """(entity column, one result per row) of a method call on a groupby, or (None, _)."""
        base, row_level = row_level_base(node)
        if isinstance(base, ast.Call) and isinstance(base.func, ast.Attribute):
            return (self.entity_column(base) if base.func.attr == "groupby" else None), row_level
        if isinstance(base, ast.Name) and base.id in self.bindings:
            return self.group_bys.get(self.bindings[base.id].key), row_level
        return None, row_level

    def compared(self, node):
        """True when the result only selects rows: df[df.groupby(ID).cumcount() == 0]."""
        return bool(self.statements) and any(
            child is node for part in row_filters(self.statements[-1]) for child in ast.walk(part))

    def stored_names(self):
        """Columns, and names of plain results, that the current statement assigns."""
        statement = self.statements[-1] if self.statements else None
        names = set()
        for target in statement.targets if isinstance(statement, ast.Assign) else []:
            if isinstance(target, ast.Attribute):
                names.add(target.attr)
            elif self.column_name(target) is not None:
                names.add(self.column_name(target))
            elif isinstance(target, ast.Name) and not isinstance(statement.value, ast.Subscript):
                names.add(target.id)  # last = df.groupby(ID)..., but not df = df[mask]
        return names

    def forget_entity(self, columns):
        self.entity_features = {key: column for key, column in self.entity_features.items()
                                if column not in columns}

    def drop_filtered(self, statement):
        """Forget an entity once its columns filter rows, often down to one row per entity.

        For example df["n"] = df.groupby(ID).cumcount() followed by df = df[df["n"] == 0].
        """
        if isinstance(statement, ast.Expr) and not (
                isinstance(statement.value, ast.Call)
                and self.keyword_is(statement.value, "inplace", True)):
            return  # only shown, for example df[df["n"] == 0].head()
        mentioned = set()
        for part in row_filters(statement):
            for child in ast.walk(part):
                if isinstance(child, ast.Constant) and isinstance(child.value, str):
                    mentioned.update((child.value, *re.findall(r"\w+", child.value)))
                elif isinstance(child, ast.Name):
                    mentioned.add(child.id)
                elif isinstance(child, ast.Attribute):
                    mentioned.add(child.attr)
        self.forget_entity(
            {column for name, column in self.entity_names.items() if {name, column} & mentioned})


def row_filters(statement):
    """Expressions that can select rows: comparisons, masks and query strings."""
    for part in ast.walk(statement):
        if isinstance(part, ast.Compare):
            yield part
        elif isinstance(part, ast.Subscript) and isinstance(part.ctx, ast.Load):
            parts = part.slice.elts if isinstance(part.slice, ast.Tuple) else [part.slice]
            # df["n"] and df[["n", "x"]] select columns.
            yield from (index for index in parts if not isinstance(index, (ast.Constant, ast.List)))
        elif (isinstance(part, ast.Call) and isinstance(part.func, ast.Attribute)
                and part.func.attr == "query"):
            yield from part.args


def row_level_base(node):
    """Peel columns, windows and one method off a call; say if it returns one value per row."""
    method, inner = node.func.attr, node.func.value
    windowed = isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute) and (
        inner.func.attr in WINDOWS)
    if windowed:
        inner = inner.func.value
    while isinstance(inner, (ast.Subscript, ast.Attribute)):
        inner = inner.value
    row_level = method in WINDOW_RESULTS if windowed else method in ROW_LEVEL
    if method == "apply" and not windowed and node.args and isinstance(node.args[0], ast.Lambda):
        # apply(lambda s: s.shift()) returns rows, apply(lambda s: s.max()) does not.
        function = node.args[0]
        body = function.body
        if isinstance(body, ast.Call) and isinstance(body.func, ast.Attribute):
            source, body_level = row_level_base(body)
            row_level = (body_level and isinstance(source, ast.Name)
                         and source.id in {argument.arg for argument in function.args.args})
    return inner, row_level


def exclusive(first, second):
    """True when two statement paths lie on alternatives of which one run takes one."""
    tests = []
    for path, other in ((first, second), (second, first)):
        names = set()
        for node in path:
            if isinstance(node, ast.If) and not any(node is shared for shared in other):
                names |= {part.id for part in ast.walk(node.test) if isinstance(part, ast.Name)}
        tests.append(names)
    if tests[0] & tests[1]:
        return True  # if method == "group": ... if method == "random": ...
    sides = [{id(node) for node in path} for path in (first, second)]
    for node in (*first, *second):
        if isinstance(node, (ast.If, ast.Try)):
            other = node.orelse if isinstance(node, ast.If) else [
                statement for handler in node.handlers for statement in handler.body]
            if apart(node.body, other, sides):
                return True
        for name in ("body", "orelse"):
            block = getattr(node, name, None)
            if isinstance(block, list) and leaves_early(block, sides):
                return True
    return False


def apart(one, other, sides):
    """True when the two sides are in different blocks."""
    inside = [[any(id(child) in side for child in block) for block in (one, other)] for side in sides]
    return inside in ([[True, False], [False, True]], [[False, True], [True, False]])


def leaves_early(block, sides):
    """True when one side is inside an if that returns and the other comes after it."""
    return any(
        isinstance(statement, ast.If) and isinstance(statement.body[-1], JUMPS)
        and apart(statement.body, block[index + 1:], sides)
        for index, statement in enumerate(block)
    )
