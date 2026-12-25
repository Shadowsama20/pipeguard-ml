"""Suggestions and automatic rewrites for findings.

A rewrite is made only when the code around the finding is simple enough to prove what
it does: a straight run of statements in one block, names bound in known ways, and no
other use of the values that change. Everything else is refused and gets a hint instead.
Scanned code is never executed.
"""

import ast
from collections import Counter
import contextlib
import difflib
import functools
import io
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import tokenize

from .analyzer import LEGACY_MODULES, parse


SPLIT = "sklearn.model_selection.train_test_split"
CV_CALLS = {f"sklearn.model_selection.{name}"
            for name in ("cross_val_score", "cross_validate", "cross_val_predict")}
# Scalers keep the number of columns and accept any later rows, so fitting them on fewer
# rows cannot break the code that follows. An encoder can meet categories that are only in
# the test rows, and a text vectorizer, an imputer or PCA can return fewer columns.
MOVABLE = {f"sklearn.preprocessing.{name}"
           for name in ("StandardScaler", "MinMaxScaler", "MaxAbsScaler", "RobustScaler")}
# Already fitted on the training rows, so only the second fit has to go.
REUSABLE = MOVABLE | {f"sklearn.feature_extraction.text.{name}"
                      for name in ("CountVectorizer", "TfidfVectorizer")}
CV_OPTIONS = {"cv", "error_score", "groups", "method", "n_jobs", "pre_dispatch",
              "return_train_score", "scoring", "verbose", "y"}
SPLIT_OPTIONS = {"random_state", "shuffle", "stratify", "test_size", "train_size"}
# Calls that neither change their arguments nor depend on when they run.
PURE_BUILTINS = {"len", "print", "type"}
PURE_NUMPY = {f"numpy.{name}" for name in ("array", "asarray", "ravel", "reshape", "unique")}
PURE_METHODS = {
    "astype", "copy", "count", "describe", "drop", "dropna", "fillna", "flatten", "format", "head",
    "info", "isna", "isnull", "nunique", "ravel", "reshape", "squeeze", "sum", "tail", "to_numpy",
    "tolist", "unique", "value_counts",
}
PURE_NODES = (
    ast.Attribute, ast.BinOp, ast.BoolOp, ast.Call, ast.Compare, ast.Constant, ast.Dict,
    ast.FormattedValue, ast.IfExp, ast.JoinedStr, ast.List, ast.Name, ast.Slice, ast.Subscript,
    ast.Tuple, ast.UnaryOp, ast.keyword, ast.operator, ast.unaryop, ast.cmpop, ast.boolop,
    ast.expr_context,
)
# Calls through which code can reach any variable without naming it.
DYNAMIC = {"eval", "exec", "globals", "locals", "vars"}
DYNAMIC_OBJECTS = {"sys.modules", "sys._getframe", "inspect.currentframe", "inspect.stack",
                   "dill.dump_session", "dill.dump_module"}
# Containers that a scaler can read but train_test_split cannot index by shuffled rows.
LAZY_PACKAGES = {"dask", "datasets", "h5py", "netCDF4", "pyspark", "tables", "vaex", "xarray",
                 "zarr"}
# A MinMaxScaler fitted on every row keeps all of them in its range. Fitted on the training
# rows it can put test rows outside, where these fail or return NaN.
BOUNDED_NAMES = {"AdditiveChi2Sampler", "LatentDirichletAllocation", "MiniBatchNMF", "NMF",
                 "SkewedChi2Sampler", "boxcox", "non_negative_factorization"}
BOUNDED_MATH = {"arccos", "arcsin", "arctanh", "acos", "asin", "atanh", "cut", "digitize",
                "float_power", "log", "log10", "log1p", "log2", "logit", "pow", "power", "sqrt",
                "xlogy"}
MATH_PACKAGES = {"jax", "math", "numpy", "pandas", "scipy", "tensorflow", "torch"}
SCALAR = re.compile(r"mse|error|loss|mean|var|len|shape|size", re.IGNORECASE)
# Methods and functions that return the same columns whatever the rows hold.
SAME_COLUMNS = (PURE_METHODS | {"abs", "clip", "replace", "reset_index", "round", "transform"}) - {
    "count", "describe", "isna", "isnull", "nunique", "sum", "unique", "value_counts"}
SAME_COLUMNS_NUMPY = {f"numpy.{name}" for name in (
    "abs", "array", "asarray", "clip", "exp", "log", "log10", "log1p", "log2", "nan_to_num",
    "ravel", "sqrt")}
FITS = {"fit", "fit_predict", "fit_resample", "fit_transform", "partial_fit"}
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.GeneratorExp)
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")
BYTES_LINE = re.compile(LINE.pattern.encode())


class Refused(Exception):
    """The rewrite cannot be shown to be safe."""


def require(condition):
    if not condition:
        raise Refused


def names(node):
    """Every identifier a node reads, binds or declares, with the node naming it."""
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            yield child.id, child
        elif isinstance(child, ast.arg):
            yield child.arg, child
        elif isinstance(child, ast.alias):
            yield (child.asname or child.name.split(".")[0]), child
        elif isinstance(child, (ast.Global, ast.Nonlocal)):
            for name in child.names:
                yield name, child
        elif isinstance(child, (*FUNCTIONS, ast.ClassDef, ast.ExceptHandler,
                                ast.MatchAs, ast.MatchStar)):
            if child.name:
                yield child.name, child
        elif isinstance(child, ast.MatchMapping) and child.rest:
            yield child.rest, child


def mentions(node, wanted):
    return any(name in wanted for name, _ in names(node))


def loaded(*nodes):
    return {name for node in nodes for name, _ in names(node)}


def method_call(node, *methods):
    """True for owner.method(argument) with one plain positional argument."""
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in methods and len(node.args) == 1 and not node.keywords
            and not isinstance(node.args[0], ast.Starred))


class Module:
    """Parsed source with the lookups the rewrites need."""

    def __init__(self, source):
        if re.search(r"\r(?!\n)", source):
            raise ValueError("ast and tokenize count lines differently around a lone CR")
        self.source = source
        self.tree = parse(source, "<source>")
        self.lines = LINE.findall(source)
        self.starts = [0]
        for line in self.lines:
            self.starts.append(self.starts[-1] + len(line))
        self.newline = self.line_ending(1) or "\n"
        self.parents = {child: parent for parent in ast.walk(self.tree)
                        for child in ast.iter_child_nodes(parent)}
        self.comments = {}
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                self.comments[token.start[0]] = token.string
        self.bindings = {}
        self.reserved = set()
        for name, node in names(self.tree):
            self.reserved.add(name)
            if not isinstance(node, ast.Name) or not isinstance(node.ctx, ast.Load):
                self.bindings.setdefault(name, []).append(node)
        self.strings = [node.value for node in ast.walk(self.tree)
                        if isinstance(node, ast.Constant) and isinstance(node.value, str)]
        self.dynamic = bool({"*", "__all__", *DYNAMIC} & self.reserved) or any(
            isinstance(node, (ast.Name, ast.Attribute))
            and self.qualified(node) in DYNAMIC_OBJECTS for node in ast.walk(self.tree))
        packages = {alias.name.split(".")[0] for node in ast.walk(self.tree)
                    if isinstance(node, ast.Import) for alias in node.names} | {
                    (node.module or "").split(".")[0] for node in ast.walk(self.tree)
                    if isinstance(node, ast.ImportFrom) and not node.level}
        self.lazy = bool(packages & LAZY_PACKAGES)

    # Source positions

    def line_ending(self, number):
        line = self.lines[number - 1] if number <= len(self.lines) else ""
        return line[len(line.rstrip("\r\n")):]

    def offset(self, line, column):
        """Character offset of an AST position, whose columns count UTF-8 bytes."""
        text = self.lines[line - 1].encode("utf-8")
        return self.starts[line - 1] + len(text[:column].decode("utf-8"))

    def start(self, node):
        return self.offset(node.lineno, node.col_offset)

    def end(self, node):
        return self.offset(node.end_lineno, node.end_col_offset)

    def text(self, node):
        text = self.source[self.start(node):self.end(node)]
        require("\n" not in text and "\r" not in text)
        return text

    def indent(self, statement):
        return self.source[self.starts[statement.lineno - 1]:self.start(statement)]

    def own_lines(self, statement):
        """Refuse a statement sharing its lines with other code."""
        require(not self.indent(statement).strip())
        rest = self.source[self.end(statement):self.starts[statement.end_lineno]].strip()
        require(not rest or rest.startswith("#"))

    def comment(self, statement):
        """The trailing comment of a statement that is about to be removed."""
        require(not any(line in self.comments
                        for line in range(statement.lineno, statement.end_lineno)))
        comment = self.comments.get(statement.end_lineno)
        return f"  {comment}" if comment else ""

    def delete(self, statement):
        self.own_lines(statement)
        return (self.starts[statement.lineno - 1], self.starts[statement.end_lineno], "")

    def replace(self, node, text):
        return self.start(node), self.end(node), text

    def insert_after(self, statement, lines):
        """New lines below a statement, in its indentation and with the file's newline."""
        self.own_lines(statement)
        position = self.starts[statement.end_lineno]
        ending = self.line_ending(statement.end_lineno)
        newline = ending or self.newline
        text = "".join(self.indent(statement) + line + newline for line in lines)
        if not ending:
            text = newline + text[:-len(newline)]
        return position, position, text

    def apply(self, edits):
        result = self.source
        for start, end, text in sorted(edits, reverse=True):
            result = result[:start] + text + result[end:]
        return result

    # Names

    def qualified(self, node):
        """The imported object a name refers to, if nothing else binds that name."""
        if isinstance(node, ast.Attribute):
            owner = self.qualified(node.value)
            found = f"{owner}.{node.attr}" if owner else ""
        elif isinstance(node, ast.Name):
            targets = {self.imported(binding) for binding in self.bindings.get(node.id, [None])}
            found = targets.pop() if len(targets) == 1 else ""
        else:
            return ""
        package, _, member = found.rpartition(".")
        return f"{LEGACY_MODULES[package]}.{member}" if package in LEGACY_MODULES else found

    def imported(self, alias):
        if not isinstance(alias, ast.alias):
            return ""
        statement = self.parents[alias]
        if isinstance(statement, ast.ImportFrom):
            return f"{statement.module}.{alias.name}" if not statement.level else ""
        return alias.name if alias.asname else alias.name.split(".")[0]

    def unused_name(self, name):
        candidate, number = name, 2
        while candidate in self.reserved:
            candidate, number = f"{name}_{number}", number + 1
        return candidate

    def block(self, node):
        """The statement holding a node, its block, and the function or module around it.

        Refuses code that can run more than once, or be left half way, in one scope.
        """
        while not isinstance(node, ast.stmt):
            require(not isinstance(node, (*SCOPES, ast.comprehension)))
            node = self.parents[node]
        statement, owner = node, self.parents[node]
        body = next(value for _, value in ast.iter_fields(owner)
                    if isinstance(value, list) and any(item is statement for item in value))
        while not isinstance(owner, (ast.Module, *FUNCTIONS)):
            require(isinstance(owner, (ast.If, ast.With)))
            owner = self.parents[owner]
        return statement, body, owner

    def confined(self, wanted, scope):
        """Refuse names that code outside the straight run of this scope could reach."""
        require(not self.dynamic)
        word = re.compile(rf"(?<!\w)(?:{'|'.join(map(re.escape, wanted))})(?!\w)")
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                require(not wanted & set(node.names))
            # Code in strings: df.eval("a + @X"), get_ipython().run_cell_magic(...).
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and (
                    node.func.attr in {"eval", "query"} or node.func.attr.startswith("run_")):
                require(not any(isinstance(child, ast.Constant) and isinstance(child.value, str)
                                and word.search(child.value) for child in ast.walk(node)))
        stack = list(ast.iter_child_nodes(scope))
        while stack:
            node = stack.pop()
            if isinstance(node, SCOPES):
                local = set()
                if isinstance(node, (*FUNCTIONS, ast.Lambda)):
                    outside = [*node.args.defaults, *filter(None, node.args.kw_defaults),
                               *getattr(node, "decorator_list", ())]
                    require(not any(mentions(part, wanted) for part in outside))
                    # Assigned anywhere in a function, a name is local to all of it.
                    local = {argument.arg for argument in ast.walk(node.args)
                             if isinstance(argument, ast.arg)} | self.assigned(node)
                require(not any(mentions(child, wanted - local)
                                for child in ast.iter_child_nodes(node)))
            else:
                stack.extend(ast.iter_child_nodes(node))

    @staticmethod
    def assigned(function):
        found, stack = set(), list(ast.iter_child_nodes(function))
        while stack:
            node = stack.pop()
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                found.add(node.id)
            if not isinstance(node, (*SCOPES, ast.ListComp, ast.SetComp, ast.DictComp)):
                stack.extend(ast.iter_child_nodes(node))
        return found

    def dead_after(self, name, statement, body, scope):
        """Refuse a name that is read after a statement before being assigned again."""
        end = (statement.end_lineno, statement.end_col_offset)
        later = sorted((node.lineno, node.col_offset) for found, node in names(scope)
                       if found == name and (node.lineno, node.col_offset) >= end)
        if not later:
            return
        for item in body:
            if (item.lineno, item.col_offset) <= later[0] < (item.end_lineno, item.end_col_offset):
                # The same block, so every later use goes through this assignment.
                require(isinstance(item, ast.Assign) and not mentions(item.value, {name})
                        and any(isinstance(target, ast.Name) and target.id == name
                                for target in item.targets))
                return
        raise Refused

    def same_columns(self, node, part):
        """True if the columns of a value cannot depend on the rows it is computed from."""
        for child in ast.walk(node):
            if isinstance(child, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                                  ast.GeneratorExp, ast.NamedExpr)):
                return False
            if isinstance(child, ast.Attribute) and child.attr == "T":
                return False
            if isinstance(child, ast.Subscript) and mentions(child.slice, {part}):
                return False
            if not isinstance(child, ast.Call):
                continue
            options = {kw.arg: kw.value for kw in child.keywords}
            if self.qualified(child.func) in SAME_COLUMNS_NUMPY:
                continue
            if not isinstance(child.func, ast.Attribute) or child.func.attr not in SAME_COLUMNS:
                return False
            if child.func.attr == "dropna" and (child.args or not options.keys() <= {
                    "how", "ignore_index", "inplace", "subset"}):
                return False
            if child.func.attr == "drop" and any(
                    mentions(value, {part}) for value in (*child.args, *options.values())):
                return False
            if child.func.attr == "reshape" and child.args and isinstance(
                    child.args[0], (ast.Constant, ast.Tuple)):
                return False
        return True

    # Expressions and statements without side effects

    def pure(self, node):
        for child in ast.walk(node):
            if not isinstance(child, PURE_NODES):
                return False
            if not isinstance(child, ast.Call):
                continue
            if len(child.args) > 2 and isinstance(child.func, ast.Attribute):
                return False  # inplace can be positional
            if any(kw.arg in (None, "inplace", "out", "copy", "file") for kw in child.keywords):
                return False
            qualified = self.qualified(child.func)
            constructor = (qualified.split(".")[0] in {"sklearn", "xgboost", "lightgbm"}
                           and qualified.rpartition(".")[2][:1].isupper())
            builtin = (isinstance(child.func, ast.Name) and child.func.id in PURE_BUILTINS
                       and child.func.id not in self.bindings)
            method = (isinstance(child.func, ast.Attribute) and not qualified
                      and child.func.attr in PURE_METHODS)
            if not (constructor or builtin or method or qualified in PURE_NUMPY):
                return False
        return True

    def inert(self, statement, keep):
        """True if a statement changes nothing except new values for names not in keep."""
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            return not mentions(statement, keep)
        if isinstance(statement, ast.Expr):
            return self.pure(statement.value)
        return (isinstance(statement, ast.Assign) and self.pure(statement.value)
                and all(isinstance(target, ast.Name) and target.id not in keep
                        for target in statement.targets))

    def constructor(self, node, allowed):
        """Refuse anything but a plain constructor call of an allowed class.

        pure() rejects copy=False, which would change the input; copy can be positional.
        """
        require(isinstance(node, ast.Call) and not node.args)
        require(self.qualified(node.func) in allowed and self.pure(node))
        if self.qualified(node.func).endswith(".MinMaxScaler"):
            clip = next((kw.value for kw in node.keywords if kw.arg == "clip"), None)
            require(isinstance(clip, ast.Constant) and clip.value is True
                    or not self.needs_range())

    def needs_range(self):
        """True if code in this file may rely on scaled values staying in a fixed range."""
        if BOUNDED_NAMES & self.reserved or "box-cox" in self.strings:
            return True
        for node in ast.walk(self.tree):
            operands = []
            if isinstance(node, ast.Attribute) and node.attr in BOUNDED_NAMES:
                return True
            # Bins such as (X * 10).astype(int) become negative or too large, not an error.
            if (isinstance(node, ast.Attribute) and node.attr == "astype"
                    and isinstance(node.value, ast.BinOp)
                    and not isinstance(node.value.op, (ast.BitAnd, ast.BitOr))):
                return True
            if isinstance(node, ast.Assert) and any(
                    isinstance(child, ast.Attribute) and child.attr in {"all", "any", "max", "min"}
                    for child in ast.walk(node.test)):
                return True
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                if not (isinstance(node.right, ast.Constant) and isinstance(node.right.value, int)):
                    operands = [node.left]
            elif isinstance(node, ast.Call):
                package, _, name = self.qualified(node.func).rpartition(".")
                if name in BOUNDED_MATH and package.split(".")[0] in MATH_PACKAGES:
                    operands = node.args
            elif (isinstance(node, (ast.Name, ast.Attribute)) and not self.called(node)
                  and self.qualified(node).rpartition(".")[2] in BOUNDED_MATH
                  and self.qualified(node).split(".")[0] in MATH_PACKAGES):
                return True  # passed on, as in X.apply(np.sqrt)
            # The root of an error or a count does not involve scaled values.
            if any(not isinstance(operand, ast.Constant)
                   and not SCALAR.search(ast.get_source_segment(self.source, operand) or "")
                   for operand in operands):
                return True
        return False

    def called(self, node):
        parent = self.parents.get(node)
        return isinstance(parent, ast.Call) and parent.func is node

    def sides(self, train, test, scope, scaler):
        """Refuse a split whose first part is not clearly the part models are fitted on."""
        require(not (says_test(train) and not says_train(train)))
        require(not (says_train(test) and not says_test(test)))
        fitted = {train: False, test: False}
        related = {train: {train}, test: {test}}
        for node in ast.walk(scope):
            if isinstance(node, ast.Assign):
                stored = {name for target in node.targets for name in loaded(target)}
                for part, other in ((train, test), (test, train)):
                    if mentions(node.value, related[part]) and not mentions(
                            node.value, related[other]):
                        related[part] |= stored
        for node in ast.walk(scope):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in FITS and not mentions(node.func, {scaler} - {None})):
                for part in (train, test):
                    fitted[part] |= any(mentions(child, related[part]) for child in [
                        *node.args, *(kw.value for kw in node.keywords
                                      if kw.arg in {None, "X", "y", "x"})])
        require(fitted[train] or not fitted[test])

    def instance(self, owner, before, body, scope, allowed):
        """Refuse a preprocessor not constructed inline or assigned to a name in this block."""
        if not isinstance(owner, ast.Name):
            self.constructor(owner, allowed)
            return
        position = (before.lineno, before.col_offset)
        stores = [node for name, node in names(scope) if name == owner.id
                  and not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load))
                  and (node.lineno, node.col_offset) < position]
        require(stores)
        last = max(stores, key=lambda node: (node.lineno, node.col_offset))
        statement = self.parents[last]
        require(isinstance(statement, ast.Assign) and statement.targets == [last]
                and any(item is statement for item in body))
        between = body[body.index(statement) + 1:body.index(before)]
        require(not any(mentions(item, {owner.id}) for item in between))
        self.constructor(statement.value, allowed)

    def split_targets(self, statement):
        """The call and target names of a, b, ... = train_test_split(...), or None."""
        if not (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and isinstance(statement.targets[0], (ast.Tuple, ast.List))
                and isinstance(statement.value, ast.Call)
                and self.qualified(statement.value.func) == SPLIT):
            return None
        call, targets = statement.value, statement.targets[0].elts
        if not (all(isinstance(target, ast.Name) for target in targets)
                and len({target.id for target in targets}) == len(targets) == 2 * len(call.args)
                and not any(isinstance(arg, ast.Starred) for arg in call.args)
                and all(kw.arg in SPLIT_OPTIONS for kw in call.keywords)):
            return None
        return call, [target.id for target in targets]


def words(name):
    found = set(re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower().split("_"))
    return found | {word[1:] for word in found if word[:1] in {"x", "y"}}  # Xtr, yte


def says_train(name):
    return "train" in name.lower() or bool(words(name) & {"tr", "trn"})


def says_test(name):
    return (any(word in name.lower() for word in ("test", "valid", "holdout", "eval"))
            or bool(words(name) & {"dev", "te", "ts", "tst", "val"}))


class Learned:
    """X_out = preprocessor.fit_transform(X_in), written in one or two statements."""

    def __init__(self, module, fit):
        self.module = module
        require(not module.lazy)
        statement, self.body, self.scope = module.block(fit)
        require(method_call(fit, "fit", "fit_transform"))
        self.source, self.owner = fit.args[0], fit.func.value
        self.first = self.last = statement
        self.edits, self.comments = [], ["", ""]
        inline = not isinstance(self.owner, ast.Name)
        self.fresh = self.owner if inline else None  # a constructor that needs a name
        module.instance(self.owner, statement, self.body, self.scope, MOVABLE)
        result = fit
        if fit.func.attr == "fit":
            parent = module.parents[fit]
            if isinstance(parent, ast.Attribute) and method_call(module.parents[parent], "transform"):
                result = module.parents[parent]
                self.same_input(result)
            else:
                result = self.separate_transform(fit, statement, inline)
        require(isinstance(self.last, ast.Assign) and self.last.value is result
                and len(self.last.targets) == 1 and isinstance(self.last.targets[0], ast.Name))
        self.output = self.last.targets[0].id
        self.name = self.owner.id if isinstance(self.owner, ast.Name) else None
        require(module.pure(self.source) and not isinstance(self.source, ast.Tuple))
        self.comments[self.last is not self.first] = module.comment(self.last)
        self.edits.append(module.delete(self.last))
        self.keep = loaded(self.source, self.owner) | {self.output, self.name}
        self.private = {self.output} | ({self.name} if self.name else set())
        require(self.name != self.output)

    def same_input(self, transform):
        require(ast.dump(transform.args[0]) == ast.dump(self.source))

    def separate_transform(self, fit, statement, inline):
        """scaler.fit(X) or scaler = Scaler().fit(X), then X_out = scaler.transform(X)."""
        module, body = self.module, self.body
        if inline:
            require(isinstance(statement, ast.Assign) and statement.value is fit
                    and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name))
            module.own_lines(statement)
            constructor = module.text(self.owner)
            self.edits.append(module.replace(fit, constructor))
            self.fresh, self.owner = None, statement.targets[0]
        else:
            require(isinstance(statement, ast.Expr) and statement.value is fit)
            self.comments[0] = module.comment(statement)
            self.edits.append(module.delete(statement))
        keep = loaded(self.source, self.owner)
        for item in body[body.index(statement) + 1:]:
            if mentions(item, {self.owner.id}):
                require(isinstance(item, ast.Assign))
                calls = [node for node in ast.walk(item) if method_call(node, "transform")
                         and isinstance(node.func.value, ast.Name)
                         and node.func.value.id == self.owner.id]
                require(len(calls) == 1)
                self.same_input(calls[0])
                self.last = item
                return calls[0]
            require(module.inert(item, keep))
        raise Refused

    def consumer(self):
        """The first later statement using the output, reached without side effects."""
        for item in self.body[self.body.index(self.last) + 1:]:
            if mentions(item, {self.output}):
                self.module.confined(self.private, self.scope)
                self.module.dead_after(self.output, item, self.body, self.scope)
                return item
            require(self.module.inert(item, self.keep) and not mentions(item, self.private))
        raise Refused


def move_after_split(module, fit):
    """Fit on the training part after the split instead of on every row before it."""
    learned = Learned(module, fit)
    statement = learned.consumer()
    found = module.split_targets(statement)
    require(found)
    call, targets = found
    inputs = [*call.args, *(kw.value for kw in call.keywords)]
    uses = [node for argument in inputs for name, node in names(argument) if name == learned.output]
    require(len(uses) == 1 and uses[0] in call.args and all(module.pure(node) for node in inputs))
    require(not set(targets) & {learned.output, learned.name}
            and not any(mentions(node, {learned.name}) for node in inputs))
    index = call.args.index(uses[0])
    train, test = targets[2 * index:2 * index + 2]
    module.sides(train, test, learned.scope, learned.name)
    lines, name = [], learned.name
    if learned.fresh is not None:
        require(not loaded(learned.fresh) & set(targets))
        name = module.unused_name("scaler")
        lines.append(f"{name} = {module.text(learned.fresh)}")
    lines.append(f"{train} = {name}.fit_transform({train}){learned.comments[0]}")
    lines.append(f"{test} = {name}.transform({test}){learned.comments[1]}")
    edits = [*learned.edits, module.insert_after(statement, lines)]
    source = module.text(learned.source)
    if source != learned.output:
        edits.append(module.replace(uses[0], source))
    return module.apply(edits), learned.scope is module.tree


def move_into_pipeline(module, fit):
    """Let cross-validation fit the preprocessor in each fold through a pipeline."""
    learned = Learned(module, fit)
    require(not any(learned.comments))
    statement = learned.consumer()
    require(isinstance(statement, (ast.Assign, ast.Expr)))
    calls = [node for node in ast.walk(statement) if isinstance(node, ast.Call)
             and module.qualified(node.func) in CV_CALLS]
    require(len(calls) == 1)
    call = calls[0]
    options = {kw.arg: kw.value for kw in call.keywords}
    require(2 <= len(call.args) <= 3 or len(call.args) == 1 and "X" in options)
    features = call.args[1] if len(call.args) > 1 else options.pop("X")
    require(isinstance(features, ast.Name) and features.id == learned.output)
    require(options.keys() <= CV_OPTIONS and all(module.pure(value) for value in options.values()))
    # A scorer function receives the estimator and could look inside it.
    require("scoring" not in options or not loaded(options["scoring"]))
    require(all(module.pure(argument) for argument in call.args))
    require(sum(name in learned.private for name, _ in names(statement)) == 1)
    inside = set(ast.walk(call))
    for node in ast.walk(statement):
        if isinstance(node, ast.Call) and node not in inside:
            require(call in ast.walk(node) or module.pure(node))
    if learned.name:
        # The pipeline fits clones, so this object is no longer fitted itself.
        module.dead_after(learned.name, statement, learned.body, learned.scope)
    edits = list(learned.edits)
    maker = pipeline_name(module, call, learned.first, edits)
    owner = learned.name or module.text(learned.fresh)
    edits.append(module.replace(call.args[0], f"{maker}({owner}, {module.text(call.args[0])})"))
    if module.text(learned.source) != learned.output:
        edits.append(module.replace(features, module.text(learned.source)))
    return module.apply(edits), learned.scope is module.tree


def pipeline_name(module, call, before, edits):
    """The name of make_pipeline, imported next to the cross-validation call if needed."""
    def top_level(name):
        statement = module.parents[module.bindings[name][0]]
        require(statement in module.tree.body and statement.lineno < before.lineno)
        return statement

    for name, bound in module.bindings.items():
        if all(module.imported(node) == "sklearn.pipeline.make_pipeline" for node in bound):
            top_level(name)
            return name
    require("make_pipeline" not in module.reserved)
    root = call.func
    while isinstance(root, ast.Attribute):
        root = root.value
    edits.append(module.insert_after(
        top_level(root.id), ["from sklearn.pipeline import make_pipeline"]))
    return "make_pipeline"


def transform_test(module, fit):
    """Reuse the preprocessor fitted on the training part instead of refitting it."""
    require(method_call(fit, "fit_transform") and isinstance(fit.func.value, ast.Name))
    statement, body, scope = module.block(fit)
    require(isinstance(statement, (ast.Assign, ast.Expr)))
    name, position = fit.func.value.id, body.index(statement)
    first = next((item for item in reversed(body[:position]) if mentions(item, {name})), None)
    require(isinstance(first, (ast.Assign, ast.Expr)))
    fits = [node for node in ast.walk(first) if method_call(node, "fit", "fit_transform")]
    require(len(fits) == 1)
    owner = fits[0].func.value
    if isinstance(owner, ast.Name):
        require(owner.id == name)
    else:
        require(isinstance(first, ast.Assign) and first.value is fits[0]
                and [target.id for target in first.targets if isinstance(target, ast.Name)] == [name])
    require(sum(found == name for found, _ in names(first)) == 1
            and sum(found == name for found, _ in names(statement)) == 1)
    module.instance(owner, first, body, scope, REUSABLE)

    # The two inputs must be the same columns of the two parts of one split.
    for start in range(body.index(first) - 1, -1, -1):
        found = module.split_targets(body[start])
        if found and set(found[1]) & loaded(fit.args[0]):
            break
    else:
        raise Refused
    targets = found[1]
    used = set(targets) & loaded(fit.args[0])
    require(len(used) == 1)
    test = used.pop()
    require(targets.index(test) % 2 == 1)
    train = targets[targets.index(test) - 1]
    module.sides(train, test, scope, name)
    require(module.pure(fit.args[0]) and module.pure(fits[0].args[0]))
    require(module.same_columns(fit.args[0], test))
    require(part(fit.args[0], test) == part(fits[0].args[0], train))
    module.confined({name, train, test}, scope)
    steps = {train: [], test: []}
    read = set()  # names that decided the columns so far, and so must not change
    for index in range(start + 1, position):
        item = body[index]
        stored = {node.id for node in ast.walk(item) if isinstance(node, ast.Name)
                  and not isinstance(node.ctx, ast.Load)}
        require(not (stored | {found for found, node in names(item)
                               if not isinstance(node, ast.Name)}) & read)
        if item is first:
            read |= loaded(fits[0].args[0]) - {train}
            continue
        if module.inert(item, {train, test}) and not isinstance(item, ast.Assign):
            continue
        used = {train, test} & loaded(item)
        require(len(used) < 2)
        require(used or not mentions(item, read))
        for which in used:
            require(isinstance(item, (ast.Assign, ast.Expr)))
            if which == train and index > body.index(first):
                continue  # the scaler has already seen the training part
            require(module.same_columns(item.value, which))
            steps[which].append(part(item, which))
            read |= loaded(item) - {which}
    require(steps[train] == steps[test])
    start = module.end(fit.func) - len("fit_transform")
    require(module.source[start:module.end(fit.func)] == "fit_transform")
    return module.apply([(start, module.end(fit.func), "transform")]), False


def part(node, name):
    """A node's structure with one part's name, and fitting versus reusing, left out."""
    text = ast.dump(node).replace(f"Name(id={name!r}", "Name(id=''")
    return text.replace("attr='fit_transform'", "attr='transform'")


REWRITES = {"PG001": move_after_split, "PG002": transform_test, "PG004": move_into_pipeline}


def call_at(module, finding):
    return next((node for node in ast.walk(module.tree) if isinstance(node, ast.Call)
                 and (node.lineno, node.col_offset + 1) == (finding.line, finding.column)
                 and method_call(node, "fit", "fit_transform")), None)


def imported_elsewhere(path):
    """True if another file of the project may import names from this one."""
    from .cli import directory_files  # cli imports this module

    root = Path(os.path.realpath(path)).parent
    for _ in range(5):
        if any(os.path.exists(root / marker) for marker in (".git", "pyproject.toml", "setup.py", "setup.cfg")):
            break
        root = root.parent
    else:
        root = Path(os.path.realpath(path)).parent
    path = Path(os.path.realpath(path))
    # A package is imported by the name of its directory.
    name = re.escape(path.parent.name if path.stem == "__init__" else path.stem)
    statement = re.compile(
        rf"(?:(?:^|[;:,\[]|\\n)[\s\"]*(?:from\s[^\n]*import\s*\([^)]*|(?:from|import|%run)\s[^\n]*)"
        rf"|(?:__import__|import_module|open|run_module|run_path|spec_from_file_location)"
        rf"\s*\([^)]*)(?<!\w){name}(?!\w)",
        re.MULTILINE)
    for other in directory_files(root, None):
        if os.path.realpath(other) != str(path):
            try:
                text = other.read_text(encoding="utf-8", errors="replace")
                if statement.search(re.sub(r"\\\n", " ", text)):
                    return True
            except OSError:
                return True
    return False


def fix_source(path, source, scan):
    """Apply every safe rewrite. scan(source) returns (findings, errors).

    Returns the new source and the codes of the findings it fixes. A rewrite is kept only
    if the result parses and scans with that finding gone and no new one.
    """
    fixed, shared = [], None
    findings, errors = scan(source)
    progress = not errors
    while progress:
        progress = False
        try:
            module = Module(source)
        except (SyntaxError, ValueError, RecursionError, tokenize.TokenError):
            break
        # The step closest to the split has to move first.
        for finding in sorted(findings, key=lambda d: -d.line):
            if finding.path or finding.code not in REWRITES:
                continue
            call = call_at(module, finding)
            if call is None:
                continue
            try:
                result, top_level = REWRITES[finding.code](module, call)
            except (Refused, RecursionError):
                continue
            if top_level:
                if shared is None:
                    shared = imported_elsewhere(path)
                if shared:
                    continue
            remaining, errors = scan(result)
            before, after = (Counter((d.code, d.message) for d in found)
                             for found in (findings, remaining))
            if errors or not after < before:
                continue
            source, findings, progress = result, remaining, True
            fixed.append(finding.code)
            break
    return source, fixed


def read(path):
    """The bytes of a file, their text and an encoding that turns it into the same bytes."""
    raw = path.read_bytes()
    encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    text = raw.decode(encoding)
    if text.encode(encoding) != raw:
        raise ValueError(f"{path}: cannot be rewritten without changing other bytes")
    return raw, text, encoding


def write_atomically(path, old, new):
    """Replace a file in one step, so an interruption leaves the old or the new version."""
    path = Path(os.path.realpath(path))  # keep a symbolic link and change the file it points to
    if not os.access(path, os.W_OK):
        raise PermissionError(f"{path}: not writable")
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(new)
            stream.flush()
            os.fsync(stream.fileno())
        status = path.stat()
        if hasattr(os, "chown"):
            with contextlib.suppress(OSError):  # only a privileged user can keep another owner
                os.chown(temporary, status.st_uid, status.st_gid)
        os.chmod(temporary, stat.S_IMODE(status.st_mode))
        if path.read_bytes() != old:
            raise ValueError(f"{path}: changed while it was being fixed; nothing was written")
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def write_diff(path, old, new):
    """Print a patch in the bytes of the file, whatever the encoding of standard output is."""
    before, after = (path, path) if path.is_absolute() else (f"a/{path}", f"b/{path}")
    lines = [line if line.endswith((b"\r", b"\n")) else line + b"\n\\ No newline at end of file\n"
             for line in difflib.diff_bytes(
                 difflib.unified_diff, BYTES_LINE.findall(old), BYTES_LINE.findall(new),
                 os.fsencode(str(before)), os.fsencode(str(after)))]
    stream = getattr(sys.stdout, "buffer", None)
    if stream is None:
        sys.stdout.write(b"".join(lines).decode("utf-8", errors="replace"))
        return
    sys.stdout.flush()
    stream.write(b"".join(lines))
    stream.flush()


def fix_file(path, scan, *, write):
    """Rewrite a .py file, or print the change as a diff. Returns the fixed codes."""
    if path.suffix != ".py":
        return []
    try:
        raw, source, encoding = read(path)
    except (SyntaxError, ValueError):
        return []  # the scan reports unreadable files
    result, fixed = fix_source(path, source, scan)
    if fixed:
        (write_atomically if write else write_diff)(path, raw, result.encode(encoding))
    return fixed


# Hints

GENERIC = {
    "PG001": "split first, then fit on the training rows only and call transform on both parts",
    "PG002": "fit on the training rows only and call transform on the held-out rows",
    "PG003": "split first, compute the statistic on the training rows and apply it to both parts",
    "PG004": "put the preprocessing and the model in make_pipeline(...) and pass the raw features "
             "to cross-validation",
    "PG005": "split first, then resample and train using only the training rows",
    "PG006": "compare models with cross-validation or a validation split of the training rows, "
             "then score the chosen one on the test set once",
    "PG007": "score the model on held-out rows (train_test_split) or with cross_val_score; "
             "a score on its own training rows says little about new data",
    "PG008": "split in time order (TimeSeriesSplit, or train_test_split with shuffle=False) and "
             "build features from past rows only",
    "PG009": "keep each group on one side: GroupShuffleSplit or GroupKFold with groups set to "
             "the entity id",
}
IMPUTER_STRATEGIES = {"mean": "mean", "median": "median", "mode": "most_frequent"}


@functools.lru_cache(maxsize=1)
def outline(source):
    """Calls and subscripts by position, and the first call assigned to each name.

    Kept between calls because the findings of a file are explained one after another.
    """
    positions, assigned = {}, {}
    for node in ast.walk(parse(source, "<source>")):
        if isinstance(node, (ast.Call, ast.Subscript)):
            positions.setdefault((node.lineno, node.col_offset + 1), []).append(node)
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned.setdefault(target.id, node.value)
    return positions, assigned


@functools.lru_cache(maxsize=1)
def encoded_lines(source):
    return [line.encode("utf-8") for line in LINE.findall(source)]


def short(source, node):
    # Like ast.get_source_segment, which splits the whole source for each node.
    parts = encoded_lines(source)[node.lineno - 1:node.end_lineno]
    parts[-1] = parts[-1][:node.end_col_offset]
    parts[0] = parts[0][node.col_offset:]
    text = " ".join(b"".join(parts).decode("utf-8").split())
    return text if 0 < len(text) <= 60 else ""


def hint(source, finding):
    """Specific advice for one finding, or "" for an unknown rule."""
    code = finding.code
    try:
        nodes = outline(source)[0].get((finding.line, finding.column))
        advice = SPECIFIC[code](source, finding, nodes) if code in SPECIFIC and nodes else ""
    except (SyntaxError, ValueError, RecursionError):
        advice = ""
    return advice or GENERIC.get(code, "")


# Functions that fit and transform in one call, and the class that can do both separately.
FUNCTION_CLASSES = {
    "maxabs_scale": "MaxAbsScaler()", "minmax_scale": "MinMaxScaler()", "normalize": "Normalizer()",
    "power_transform": "PowerTransformer()", "quantile_transform": "QuantileTransformer()",
    "robust_scale": "RobustScaler()", "scale": "StandardScaler()",
}


def described(source, nodes):
    """The preprocessor call, its class or function name, its owner and its data as text."""
    calls = [node for node in nodes if isinstance(node, ast.Call)]
    # The outermost call at a position comes first: Scaler().fit(X) before Scaler().
    fit = next((node for node in calls if isinstance(node.func, ast.Attribute)
                and node.func.attr in {"fit", "fit_transform", "partial_fit"}), None)
    if fit is None:
        function = calls[0].func if calls else None
        name = getattr(function, "attr", getattr(function, "id", ""))
        data = short(source, calls[0].args[0]) if calls and calls[0].args else ""
        return name, FUNCTION_CLASSES.get(name, ""), data
    data = short(source, fit.args[0]) if fit.args else ""
    owner = fit.func.value
    if isinstance(owner, ast.Name):
        created = outline(source)[1].get(owner.id)
        function = created.func if created is not None else None
        return getattr(function, "attr", getattr(function, "id", "")), owner.id, data
    function = owner.func if isinstance(owner, ast.Call) else None
    return getattr(function, "attr", getattr(function, "id", "")), short(source, owner), data


def encoder_hint(name):
    if name == "get_dummies":
        return ('split first, then use OneHotEncoder(handle_unknown="ignore") on the categorical '
                "columns, fitted on the training rows")
    if name in {"LabelEncoder", "OrdinalEncoder"}:
        return ('split first, then use OrdinalEncoder(handle_unknown="use_encoded_value", '
                "unknown_value=-1) fitted on the training rows")
    return ""


def before_split_hint(source, _, nodes):
    name, owner, data = described(source, nodes)
    if encoder_hint(name):
        return encoder_hint(name)
    if "[" in data:
        return (f"split first, then call fit_transform of one {owner or name} on the training rows "
                f"of {data} and transform on the test rows")
    if not owner.isidentifier():
        return (f"split {data or 'the data'} first, then keep one fitted {owner or name}: "
                "fit_transform on the training part, transform on the test part")
    return (f"split {data or 'the data'} first, then call {owner}.fit_transform on the training "
            f"part and {owner}.transform on the test part")


def held_out_hint(source, finding, nodes):
    name, owner, data = described(source, nodes)
    if "combined" in finding.message:
        return (encoder_hint(name).replace("split first, then use", "use")
                or f"fit {owner or 'it'} on the training rows only, before combining them with "
                   "the test file, then transform both")
    if not owner.isidentifier() or not data:
        return ""
    return f"fit {owner} on the training rows and use {owner}.transform({data}) here"


def statistic_hint(source, _, nodes):
    # In X.mode()[0] the statistic is the call, not the subscript around it.
    node = next((node for node in nodes if isinstance(node, ast.Call)), nodes[0])
    text = short(source, node)
    if not isinstance(node, ast.Call) or not text:
        return ""
    method = getattr(node.func, "attr", "")
    if method in {"qcut", "cut"}:
        return "split first, then use KBinsDiscretizer fitted on the training rows"
    advice = f"split first and compute {text} on the training rows only"
    position = (node.lineno, node.col_offset, node.end_col_offset)
    fills = any(
        isinstance(call, ast.Call) and getattr(call.func, "attr", "") == "fillna"
        and position in {(child.lineno, child.col_offset, child.end_col_offset)
                         for value in (*call.args, *(kw.value for kw in call.keywords))
                         for child in ast.walk(value) if isinstance(child, ast.Call)}
        for call in ast.walk(parse(source, "<source>")))
    if fills and method in IMPUTER_STRATEGIES:
        advice += (f'; to fill missing values, SimpleImputer(strategy="{IMPUTER_STRATEGIES[method]}") '
                   "in a Pipeline does this")
    elif method in {"min", "max", "mean", "std"}:
        advice += "; to rescale, a scaler in a Pipeline does this"
    elif method in {"transform", "agg", "aggregate"}:
        advice += ", then map the group values onto both parts"
    return advice


def cross_validation_hint(source, _, nodes):
    name, owner, data = described(source, nodes)
    # Neither works as a pipeline step: one is a function, the others only encode targets.
    if name in {"get_dummies", "LabelBinarizer", "MultiLabelBinarizer"}:
        owner = 'OneHotEncoder(handle_unknown="ignore")'
    elif name == "LabelEncoder":
        owner = 'OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)'
    if not owner:
        return ""
    if "[" in data or name == "get_dummies":
        columns = "categorical columns" if name == "get_dummies" else "columns"
        step, data = f"make_column_transformer(({owner}, {columns}), remainder=\"passthrough\")", ""
    else:
        step = owner
    advice = (f"cross-validate make_pipeline({step}, model) and pass it "
              f"{data or 'the features'} without this step")
    if re.search(r"SearchCV\s*\(", source):
        advice += ('; a parameter search then needs the step name in its keys, as in '
                   '"logisticregression__C"')
    return advice


def overlap_hint(source, finding, nodes):
    message = finding.message
    if "fit_resample" in message:
        sampler = next((short(source, node.func.value) for node in nodes
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)), "")
        return (f"split first and call {sampler or 'the sampler'}.fit_resample on the training part, "
                "or put the sampler in imblearn.pipeline.make_pipeline(...) for cross-validation")
    if "monitors" in message:
        return ("split a validation part off the training rows and pass that to "
                f"{message.split()[0]}")
    if "held-out test partition" in message:
        return "fit on the training part; use the test part only for the final score"
    if "evaluates a model" in message:
        return "refit the model on the training part of this split before evaluating it here"
    return ""


def time_hint(_, finding, nodes):
    message = finding.message.lower()
    methods = {node.func.attr for node in nodes
               if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    if "rolling" in methods or "center" in message:
        return "use a trailing window: rolling(...) without center=True"
    if methods & {"bfill", "fillna"} or "bfill" in message:
        return "fill gaps from the past with ffill() instead of from later rows"
    if methods & {"shift", "diff"}:
        return "use a positive offset, or keep this column only as the target"
    return ""


SPECIFIC = {
    "PG001": before_split_hint, "PG002": held_out_hint, "PG003": statistic_hint,
    "PG004": cross_validation_hint, "PG005": overlap_hint, "PG008": time_hint,
}
