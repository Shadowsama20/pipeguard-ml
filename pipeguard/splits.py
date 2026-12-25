"""Splits written by hand: slices, masks, sample and drop, index arrays and fold loops.

`X[:n]` and `X[n:]` are only a train and test split if one part trains a model and the
other evaluates it, which is known after both were created. The file is therefore
analyzed once to collect that evidence (`note_*`), `plan_splits` decides which slices
are parts of a split, and `resolve_splits` analyzes the file again with those slices
returning train and test partitions. Files without such a split are analyzed once.
"""

import ast
from collections import defaultdict
from dataclasses import dataclass, replace


# Splitters that yield several (train, test) index pairs from .split().
FOLD_SPLITTERS = {
    f"sklearn.model_selection.{name}"
    for name in (
        "KFold", "StratifiedKFold", "GroupKFold", "StratifiedGroupKFold", "RepeatedKFold",
        "RepeatedStratifiedKFold", "TimeSeriesSplit", "LeaveOneOut", "LeavePOut",
        "LeaveOneGroupOut", "LeavePGroupsOut", "PredefinedSplit", "ShuffleSplit",
        "StratifiedShuffleSplit", "GroupShuffleSplit",
    )
}
# Wrappers around an iterable that yield its elements unchanged.
TRANSPARENT = {"iter", "list", "tuple", "tqdm", "tqdm_notebook", "track"}
PREDICTIONS = {"predict", "predict_proba", "predict_log_proba", "decision_function"}
EVALUATIONS = {"score", "evaluate"}
MONITORS = {"eval_set", "validation_data"}
# Comparisons that select the rows another comparison rejects.
OPPOSITES = {ast.GtE: ast.Lt, ast.LtE: ast.Gt, ast.NotEq: ast.Eq}


@dataclass(frozen=True)
class Candidate:
    """An expression that may be one part of a manual split."""
    site: tuple
    # Parts of the same data with the same way of cutting it.
    base: tuple
    # ("slice", lower, upper), ("mask", mask, kept) or ("sample", key, kept).
    segment: tuple
    # The data or the cut changes between iterations of a surrounding loop.
    varying: bool = False
    # For sample and drop, what the code says about the sampled part's role.
    sampled_role: str = ""

    @property
    def id(self):
        return self.base, self.segment


@dataclass(frozen=True)
class Part:
    """The decided role of a candidate: "train", "validation" or "test"."""
    member: int
    group: int
    role: str
    held_roles: tuple
    varying: bool
    # A validation and test part without a training part: valid only when the data
    # they divide is itself held out.
    held_only: bool = False
    # Models only ever receive this data as the target, as y[:n] in fit(X[:n], y[:n]).
    target: bool = False


class ManualSplits:
    """Analyzer methods for hand-written splits."""

    def init_splits(self):
        self.split_plan: dict[tuple, Part] = {}
        self.split_candidates: dict[int, Candidate] = {}
        # Candidates that trained each model, and that each prediction was made on.
        self.trained_parts: dict[int, frozenset] = {}
        self.predicted_parts: dict[int, tuple] = {}
        # (training candidates or None if unknown, evaluated candidates, kind)
        self.split_events: list[tuple] = []
        # Candidates per argument of one call: X[:n] and y[:n] belong together.
        self.split_calls: list[tuple] = []
        # Candidates given to models as features, and as anything else.
        self.used_as_features: set[int] = set()
        self.used_as_target: set[int] = set()
        # Keys of split parts that hold only the target.
        self.target_parts: set[int] = set()
        # Values created for the parts and groups of the plan.
        self.split_parts: dict[tuple, object] = {}
        self.split_groups: dict[tuple, int] = {}
        # Values equal to a split's root, usable as an index array.
        self.index_roots: dict[int, int] = {}
        # Keys of target encoder fits kept in a part's lineage until it is known
        # whether the encoded column is a feature.
        self.split_targets: set[int] = set()
        # The value each reported statistic was computed on.
        self.learned_from: dict[object, object] = {}
        self.single_splitters: set[int] = set()
        self.fold_sources: dict[int, object] = {}
        # The splitter and the data of each .split() result, also by its call node.
        self.fold_splits: dict[int, tuple] = {}
        self.fold_calls: dict[int, int] = {}
        self.fold_pairs: dict[tuple, object] = {}
        self.fold_groups: set[int] = set()
        # The data a fold's training part was selected from.
        self.fold_learned: dict[int, object] = {}
        self.loop_starts: list[int] = []
        self.loop_names: list[set] = []

    # Identifying expressions

    def split_site(self, node):
        """A position, with the calls leading to it, that is stable between analyses."""
        return (self.context_file(), self.cell, node.lineno, node.col_offset,
                node.end_lineno, node.end_col_offset,
                tuple((f.call_site.path, f.call_site.cell, f.call_site.line, f.call_site.column)
                      for f in self.frames))

    def signature(self, node):
        """Equal for two expressions that read the same variables the same way."""
        names = {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}
        return ast.dump(node), tuple((name, self.name(name).key) for name in sorted(names))

    def varies(self, *signatures):
        if not self.loop_starts:
            return False
        targets = set().union(*self.loop_names)
        return any(key > self.loop_starts[0] or name in targets
                   for _, names in signatures for name, key in names)

    @staticmethod
    def row_selector(node):
        """The data and the row index of df[i], df.iloc[i] or df.loc[i, columns]."""
        base, index = node.value, node.slice
        if isinstance(base, ast.Attribute) and base.attr in ("iloc", "loc"):
            base = base.value
        if isinstance(index, ast.Tuple) and index.elts:
            index = index.elts[0]
        return base, index

    def slice_segment(self, base, index):
        if index.step is not None:
            return None
        bounds = []
        ends = {ast.dump(end) for end in (
            ast.Call(ast.Name("len", ast.Load()), [base], []),
            ast.Subscript(ast.Attribute(base, "shape", ast.Load()), ast.Constant(0), ast.Load()),
        )}
        for bound, whole in ((index.lower, {ast.dump(ast.Constant(0))}), (index.upper, ends)):
            open_ended = bound is None or ast.dump(bound) in whole
            bounds.append(None if open_ended else self.signature(bound))
        return None if bounds == [None, None] else ("slice", *bounds)

    def mask_segment(self, index):
        kept = True
        while True:
            if isinstance(index, ast.UnaryOp) and isinstance(index.op, (ast.Invert, ast.Not)):
                index, kept = index.operand, not kept
            elif (isinstance(index, ast.Call) and isinstance(index.func, ast.Attribute)
                    and index.func.attr in ("logical_not", "invert") and len(index.args) == 1):
                index, kept = index.args[0], not kept
            else:
                break
        if isinstance(index, ast.Compare) and len(index.ops) == 1 and type(index.ops[0]) in OPPOSITES:
            index = ast.Compare(index.left, [OPPOSITES[type(index.ops[0])]()], index.comparators)
            kept = not kept
        if not isinstance(index, (ast.Name, ast.Attribute, ast.Compare, ast.Call, ast.BinOp,
                                  ast.Subscript)):
            return None
        return "mask", self.signature(index), kept

    # Subscripts and calls that create parts

    def split_subscript(self, node, owner, index, result):
        """The value of a subscript, as a part of a split if it is one."""
        base, selector = self.row_selector(node)
        first = index.items[0] if isinstance(node.slice, ast.Tuple) and index.items else index
        selected = self.select_rows(owner, first)
        if selected is not None:
            return selected
        if self.split_plan:
            part = self.planned_part(node, owner)
            return part if part is not None else result
        if "with_test" in owner.partitions or any(piece.partitions for piece in owner.pieces):
            return result  # concatenated files are handled by position
        source = base.id if isinstance(base, ast.Name) else None
        if isinstance(selector, ast.Slice):
            segment = self.slice_segment(base, selector)
        else:
            sample = self.sampled_from(base, first, selector)
            if sample is not None:
                self.note_rest(node, sample, result)
                return result
            segment = self.mask_segment(selector)
        if segment is not None and source != "self":
            signature = self.signature(base)
            cuts = [part for part in segment[1:] if isinstance(part, tuple)]
            self.split_candidates[result.key] = Candidate(
                self.split_site(node), signature, segment, self.varies(signature, *cuts))
        return result

    def split_call(self, node, owner, method, args, parts, result):
        """Hook for method calls: df.sample, df.drop(part.index), and evaluations."""
        if method in EVALUATIONS or method in PREDICTIONS:
            self.note_evaluation(node, owner, method, parts, result)
        if method == "sample" and not (self.keyword_is(node, "replace", True)
                                       or self.keyword_above(node, "frac", 0.999)):
            if self.split_plan:
                return self.planned_part(node, owner) or result
            fraction = next((kw.value.value for kw in node.keywords if kw.arg == "frac"
                             and isinstance(kw.value, ast.Constant)), None)
            base = self.signature(node.func.value)
            self.split_candidates[result.key] = Candidate(
                self.split_site(node), base, ("sample", result.key, True), self.varies(base),
                "test" if isinstance(fraction, float) and fraction < 0.5 else "train")
        elif method == "drop" and args and not self.keyword_in(node, "axis", (1, "columns")):
            if self.split_plan:
                part = self.planned_part(node, owner)
            else:
                sample = self.sampled_from(node.func.value, args[0], node.args[0])
                part = result if sample is not None else None
                if sample is not None:
                    self.note_rest(node, sample, result)
            if part is not None:
                if self.keyword_is(node, "inplace", True):
                    self.bind(node.func.value, part)
                return part
        return result

    def sampled_from(self, base, value, selector):
        """The earlier sample of base whose rows an expression with sample.index names."""
        if not any(isinstance(child, ast.Attribute) and child.attr == "index"
                   and isinstance(child.value, ast.Name) for child in ast.walk(selector)):
            return None
        if not isinstance(selector, ast.Attribute) and not (
                isinstance(selector, ast.UnaryOp) and isinstance(selector.op, ast.Invert)
                and isinstance(selector.operand, ast.Call)
                and isinstance(selector.operand.func, ast.Attribute)
                and selector.operand.func.attr == "isin"):
            return None
        base = self.signature(base)
        return next((candidate for key in sorted(value.lineage, reverse=True)
                     if (candidate := self.split_candidates.get(key)) is not None
                     and candidate.segment[0] == "sample" and candidate.segment[2]
                     and candidate.base == base), None)

    def note_rest(self, node, sample, result):
        self.split_candidates[result.key] = replace(
            sample, site=self.split_site(node), segment=(*sample.segment[:2], False))

    # Evidence from the first analysis

    def candidates_in(self, value):
        # A recognized split starts a new lineage; its parts still come from the source.
        return frozenset(self.split_candidates.keys() & self.through_splits(value.lineage))

    def note_training(self, identities, source, keywords, parts):
        """Record which parts train a model; report what its features had learned."""
        self.report_features(source)
        if not self.split_candidates:
            return
        monitored = [keywords[name] for name in MONITORS & keywords.keys()]
        inputs = [self.candidates_in(part) for part in parts
                  if not any(part is value for value in monitored)]
        trained = frozenset().union(*inputs)
        self.note_roles([source], [part for part in parts if part is not source
                                   and not any(part is value for value in monitored)])
        for identity in identities:
            self.trained_parts[identity] = trained
        self.split_calls.append(tuple(inputs))
        for value in monitored:
            pairs = value.items or (value,)
            for pair in pairs:
                self.note_roles((pair.items or (pair,))[:1], pair.items[1:])
                items = [self.candidates_in(item) for item in (pair.items or (pair,))]
                self.split_calls.append(tuple(items))
                self.split_events.append((trained, frozenset().union(*items), "monitor"))
            if len(pairs) > 1:
                self.split_calls.append(tuple(self.candidates_in(item) for item in pairs))

    def note_roles(self, features, others):
        self.used_as_features.update(*(self.candidates_in(value) for value in features if value))
        self.used_as_target.update(*map(self.candidates_in, others))

    def note_evaluation(self, node, owner, method, parts, result):
        if not self.split_candidates:
            return
        inputs = tuple(self.candidates_in(part) for part in parts)
        evaluated = frozenset().union(*inputs)
        self.note_roles(parts[:1], parts[1:])
        trained = self.trained_parts.get(self.model_identity(node, owner))
        if method in PREDICTIONS:
            self.predicted_parts[result.key] = (trained, evaluated)
            self.split_events.append((trained, evaluated, "predict"))
        else:
            self.split_calls.append(inputs)
            self.split_events.append((trained, evaluated, "score"))

    def note_metric(self, parts):
        if not self.split_candidates:
            return
        inputs, models = [], []
        for part in parts:
            predictions = self.predicted_parts.keys() & part.lineage
            if predictions:
                # The value also descends from the model, and so from its training rows.
                models.extend(self.predicted_parts[key] for key in predictions)
                inputs.append(frozenset().union(*(self.predicted_parts[key][1] for key in predictions)))
            else:
                inputs.append(self.candidates_in(part))
        self.split_calls.append(tuple(inputs))
        for trained, _ in models:
            self.split_events.append((trained, frozenset().union(*inputs), "score"))

    # Parts in the second analysis

    def without_targets(self, source):
        """Split a value into one without target encoder fits, and the keys of those fits."""
        keys = frozenset(key for key in source.lineage
                         if self.fits.get(key) and self.fits[key] <= self.target_fits)
        self.split_targets |= keys
        return replace(source, lineage=source.lineage - keys), keys

    def without_training_statistics(self, source):
        """Undo what statistics of a training part did to the whole data.

        After mean = X[:n].mean(), X - mean still holds every row, and the statistic
        saw only training rows, so neither makes a later X[:n] nested or leaky.
        """
        for group in self.groups:
            # Parts start a new lineage: both together mean the data before the split.
            roots = source.lineage & group.train_roots
            if roots and source.lineage & group.sources:
                source = replace(
                    source, partitions=source.partitions - {"train"},
                    lineage=source.lineage - roots,
                    statistics=frozenset(found for found in source.statistics
                                         if found not in self.learned_from
                                         or not self.learned_from[found].lineage & roots))
        return source

    def report_split(self, source, target=False, trains=True):
        """Report what source learned before this split; return its new parts and group."""
        if target or not trains:
            # Neighbouring rows matter in the features a model learns from.
            source = self.with_markers(source, ())
        train, held_out = self.split([source]).items
        if target:
            self.target_parts |= {train.key, held_out.key}
        del self.held_out[held_out.key]
        return train, held_out, self.groups.pop()

    def planned_part(self, node, owner):
        plan = self.split_plan.get(self.split_site(node))
        if plan is None or (plan.held_only and "test" not in owner.partitions):
            return None
        owner = self.without_training_statistics(owner)
        key = (plan.member, plan.role)
        if key not in self.split_parts:
            source, targets = self.without_targets(owner)
            train, held_out, group = self.report_split(
                source, plan.target, plan.role == "train")
            part = train if plan.role == "train" else held_out
            for role in plan.held_roles:
                if (plan.group, role) not in self.split_groups:
                    self.split_groups[plan.group, role] = len(self.groups)
                    self.groups.append(replace(
                        group, roots=set(), train_roots=set(), events=[], test_fits=[],
                        validation=group.validation or plan.varying or role == "validation"))
                position = self.split_groups[plan.group, role]
                shared = self.groups[position]
                shared.sources |= group.sources
                shared.excluded |= group.excluded
                if plan.role == "train":
                    shared.roots.add(part.key)
                    shared.train_roots.add(part.key)
                elif plan.role == role:
                    shared.roots.add(part.key)
                    self.held_out[part.key] = position
                elif plan.role == "validation":
                    shared.roots.add(part.key)  # disjoint from the test rows
            if plan.role == "validation":
                part = replace(part, partitions=frozenset({"validation"}))
            self.split_parts[key] = replace(part, lineage=part.lineage | targets)
        part = self.split_parts[key]
        result = self.value((part,))
        self.index_roots[result.key] = part.key
        return result

    def select_rows(self, owner, index):
        """X[train_index], where the index array is itself one part of a split."""
        root = self.index_roots.get(index.key, index.key)
        positions = [position for position, group in enumerate(self.groups) if root in group.roots]
        if not positions:
            return None
        owner = self.without_training_statistics(owner)
        if any(owner.lineage & self.groups[position].roots for position in positions):
            return None
        source, targets = self.without_targets(owner)
        nested = bool(owner.partitions & {"train", "validation"})
        for position in positions:
            group = self.groups[position]
            group.sources |= source.lineage
            group.excluded |= bool(source.lineage & self.parameters)
            group.validation |= nested
        partitions = index.partitions
        if nested and "test" in partitions:
            partitions = partitions - {"test"} | {"validation"}
        result = self.value((index,))
        result = replace(result, partitions=partitions, lineage=result.lineage | targets)
        if self.fold_groups.isdisjoint(positions):
            self.report_split(source)
        elif "train" in partitions:
            self.fold_learned[result.key] = owner
        return result

    def report_features(self, source):
        """Report findings that depend on a part being used as training features."""
        if source is None:
            return
        for key in self.split_targets & source.lineage:
            self.diagnostics.update(self.fits.get(key, ()))
        for key in self.fold_learned.keys() & source.lineage:
            self.check_cross_validation(self.fold_learned[key])

    # Fold loops

    def note_splitter(self, node, qualified, result):
        """Remember a cross-validation splitter object."""
        count = next((kw.value for kw in node.keywords if kw.arg == "n_splits"),
                     node.args[0] if node.args else None)
        if (qualified.endswith("ShuffleSplit") and isinstance(count, ast.Constant)
                and count.value == 1):
            self.single_splitters.add(result.key)
        # Before scikit-learn 0.18 the splitter was iterated directly.
        self.fold_splits[result.key] = (result.key, None)

    def fold_pair(self, node):
        """The (train, test) indices an iterable yields, and whether it yields one pair."""
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
            if name == "enumerate" and node.args:
                pair, single = self.fold_pair(node.args[0])
                return pair and self.value(items=(self.value(), pair)), single
            if name in TRANSPARENT and node.args:
                return self.fold_pair(node.args[0])
            key = self.fold_calls.get(id(node))
        elif isinstance(node, ast.Name):
            key = max(self.fold_splits.keys() & self.name(node.id).lineage, default=None)
        else:
            key = None
        if key is None:
            return None, False
        splitter, source = self.fold_splits[key]
        single = splitter in self.single_splitters
        return self.fold_parts(splitter, source, single), single

    def note_folds(self, node, owner, result, source):
        self.fold_splits[result.key] = (owner.key, source)
        self.fold_calls[id(node)] = result.key

    def fold_parts(self, splitter, source, single):
        key = (splitter, source.key if source is not None else None)
        if key not in self.fold_pairs:
            source = source if source is not None else self.value()
            if single:
                # An encoded target in the frame is reported only if a model learns from it.
                self.fold_pairs[key] = self.split([self.without_targets(source)[0]])
            else:
                # What source learned is reported once a fold's rows train a model.
                train, held_out = self.split([self.value()]).items
                group = self.groups[-1]
                group.sources |= source.lineage
                group.validation = True
                self.fold_groups.add(len(self.groups) - 1)
                held_out = replace(held_out, partitions=frozenset({"validation"}))
                self.fold_pairs[key] = self.value(items=(train, held_out))
        return self.fold_pairs[key]

    def enter_loop(self, node):
        targets = getattr(node, "target", None)
        self.loop_names.append({child.id for child in ast.walk(targets)
                                if isinstance(child, ast.Name)} if targets else set())
        self.loop_starts.append(self.value().key)

    def leave_loop(self):
        self.loop_names.pop()
        self.loop_starts.pop()

    def bind_folds(self, node):
        """Bind the targets of a fold loop; True if the loop runs only once."""
        if isinstance(node, ast.While):
            return False
        pair, single = self.fold_pair(node.iter)
        if pair is None:
            return False
        if isinstance(node.target, (ast.Tuple, ast.List)) and len(node.target.elts) != 2:
            return False
        self.bind(node.target, pair)
        return single


# Deciding which candidates are parts of a split


class Links:
    """Union-find over hashable items."""

    def __init__(self):
        self.parent = {}

    def find(self, item):
        while self.parent.setdefault(item, item) != item:
            item = self.parent[item]
        return item

    def join(self, first, second):
        self.parent[self.find(first)] = self.find(second)


def touching(first, second):
    """Whether two segments of the same data are adjacent, so they share no rows."""
    if first[0] != "slice":
        return first[:2] == second[:2] and first != second
    return ((first[2] is not None and first[2] == second[1])
            or (second[2] is not None and second[2] == first[1]))


def overlapping(first, second):
    return first[0] == "slice" and (first[1] == second[1] or first[2] == second[2])


def shape(segment):
    """What a cut looks like without its position: X[:len(X)//2] and y[:len(y)//2]."""
    return (segment[0], *(part is None or part is True for part in segment[1:]))


def plan_splits(analyzer):
    """Map the site of every slice that is part of a split to its role."""
    candidates = analyzer.split_candidates
    if len(candidates) < 2:
        return {}
    segments = defaultdict(set)
    for candidate in candidates.values():
        segments[candidate.base, candidate.segment[0]].add(candidate.segment)
    members = Links()
    for (base, _), found in segments.items():
        ordered = list(found)
        for position, first in enumerate(ordered):
            for second in ordered[position + 1:]:
                if touching(first, second):
                    members.join((base, first), (base, second))
    parts, pieces = defaultdict(set), defaultdict(list)
    for candidate in candidates.values():
        member = members.find(candidate.id)
        parts[member].add(candidate.id)
        pieces[member].append(candidate)
    parts = {member: ids for member, ids in parts.items() if len(ids) > 1}
    if not parts:
        return {}

    def ids(keys):
        found = {candidates[key].id for key in keys}
        return {item for item in found if members.find(item) in parts}

    # Data divided in the same way and used in one call shares its held-out rows.
    groups, partners = Links(), defaultdict(set)
    for inputs in analyzer.split_calls:
        inputs = [found for found in map(ids, inputs) if found]
        for position, first in enumerate(inputs):
            for second in inputs[position + 1:]:
                for one in first:
                    for two in second:
                        if one[1] == two[1] or (len(first) == len(second) == 1
                                                and shape(one[1]) == shape(two[1])):
                            groups.join(members.find(one), members.find(two))
                            if one[0] != two[0]:
                                partners[members.find(one)].add(members.find(two))
                                partners[members.find(two)].add(members.find(one))

    trained, held, seen = defaultdict(set), defaultdict(set), defaultdict(set)
    everything = set().union(*(ids(event[0]) for event in analyzer.split_events
                               if event[0] is not None), *map(ids, analyzer.trained_parts.values()))
    for training, evaluated, kind in analyzer.split_events:
        evaluated = ids(evaluated)
        training = ids(training) if training is not None else everything - evaluated
        for item in evaluated:
            seen[item].add(kind)
        for item in evaluated - training:
            member = members.find(item)
            sources = {other for other in training if members.find(other) == member}
            if not sources or any(overlapping(other[1], item[1]) for other in sources):
                continue
            # A prediction alone may be a submission for unlabelled rows. It evaluates
            # when the program also holds the target of the rows predicted.
            if kind == "predict" and not partners[member]:
                continue
            trained[member] |= sources
            held[member].add(item)

    features, targets = ({members.find(item) for item in ids(keys)} for keys in (
        analyzer.used_as_features, analyzer.used_as_target))
    confirmed = {groups.find(member) for member in trained}
    plan, numbers = {}, {}
    for member, items in parts.items():
        group = groups.find(member)
        first = next(iter(items))[1]
        sampled = next((c for c in pieces[member] if c.segment[0] == "sample"), None)
        sources = trained.get(member) or (
            {item for item in items & everything} if group in confirmed else set())
        roles, held_only = {}, False
        if sources:
            # A validation part may later train a second model or be added to the training
            # rows. In two-fold validation by hand, either part can be the training part.
            sources = sources - held[member] or {
                min(sources, key=lambda item: (item[1][1] is not None, item[1][2] is not True))}
            for item in items - sources:
                if item in held[member] or not any(overlapping(item[1], other[1]) for other in sources):
                    roles[item] = "test"
        elif sampled is not None:
            sources = {item for item in items
                       if item[1][2] is (sampled.sampled_role == "train")}
            roles = {item: "test" for item in items - sources}
        elif first[0] == "slice" and sum(bool(seen[item] - {"predict"}) for item in items) > 1:
            held_only = True  # possibly a held-out part divided into validation and test
            roles = {item: "test" for item in items}
        if not roles:
            continue
        ends = {item for item in roles if item[1][0] != "slice" or None in item[1][1:]}
        for item in roles:
            # Rows that monitor training are validation rows, even if scored later:
            # a slice, unlike train_test_split, is often cut from a training set.
            monitored = "monitor" in seen[item]
            middle = bool(ends) and item not in ends
            opening = held_only and item[1][1] is None
            if monitored or middle or opening:
                roles[item] = "validation"
        roles.update({item: "train" for item in sources})
        varying = any(c.varying for c in pieces[member])
        for candidate in pieces[member]:
            if candidate.id in roles:
                plan[candidate.site] = Part(
                    numbers.setdefault(member, len(numbers)),
                    numbers.setdefault(("group", group), len(numbers)),
                    roles[candidate.id], (), varying, held_only, member in targets - features)
    # mean = X[:n].mean(); X = X - mean; X[:n]: the same rows, before X was changed.
    training = {(candidate.base[0], candidate.segment): plan[candidate.site]
                for candidate in candidates.values()
                if candidate.site in plan and plan[candidate.site].role == "train"}
    for candidate in candidates.values():
        part = training.get((candidate.base[0], candidate.segment))
        if part is not None and candidate.site not in plan:
            plan[candidate.site] = replace(
                part, member=numbers.setdefault(("earlier", candidate.base), len(numbers)))
    # Other slices of the same data, such as X[:100] for a quick fit, start a new lineage
    # too. As the whole data they would seem to contain the held-out rows.
    divided = {candidate.base: plan[candidate.site] for candidate in candidates.values()
               if candidate.site in plan and candidate.segment[0] == "slice"
               and plan[candidate.site].role == "train"}
    for candidate in candidates.values():
        if (candidate.segment[0] == "slice" and candidate.base in divided
                and candidate.site not in plan):
            plan[candidate.site] = divided[candidate.base]
    held_roles = defaultdict(set)
    for part in plan.values():
        if part.role != "train":
            held_roles[part.group].add(part.role)
    return {site: replace(part, held_roles=tuple(sorted(held_roles[part.group])))
            for site, part in plan.items()}


def resolve_splits(analyzer, cells):
    """Analyze the cells again if the first analysis shows splits written by hand."""
    plan = plan_splits(analyzer)
    if not plan:
        return analyzer
    second = type(analyzer)(analyzer.index_splits, path=analyzer.path)
    second.split_plan = plan
    try:
        for cell, tree in cells:
            second.cell = cell
            second.visit(tree)
        second.finish()
    except RecursionError:
        return analyzer
    return second
