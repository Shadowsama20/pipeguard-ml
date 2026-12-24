"""Follow methods of project classes, with the state they keep on self.

An instance is an ordinary Value whose key names an Instance here. Its attributes
live in the Instance, so every reference to the object sees the same state.
"""

import ast
from collections import Counter
from dataclasses import dataclass, field


# Decorators that leave the class or its methods callable as written.
CLASS_DECORATORS = {"dataclass", "final", "runtime_checkable", "total_ordering"}
METHOD_KINDS = {
    "abstractmethod": "method", "cached_property": "property", "classmethod": "class",
    "final": "method", "override": "method", "property": "property", "staticmethod": "static",
}
MAX_BASES = 20
MODEL_METHODS = {"fit", "partial_fit", "fit_predict", "predict", "predict_proba",
                 "predict_log_proba", "decision_function", "score"}


@dataclass(eq=False)
class ProjectClass:
    """A module-level class whose methods can be analyzed at their call sites."""
    node: ast.ClassDef
    analyzer: object
    cell: int
    value: object
    bases: list
    dataclass: bool
    attributes: dict = field(default_factory=dict)
    methods: dict = field(default_factory=dict)
    lineage: "list | None" = None
    stores: "Counter | None" = None


@dataclass(eq=False)
class Method:
    """Usable as a Function; the class that defines it is where super() starts."""
    node: ast.FunctionDef
    analyzer: object
    cell: int
    owner: ProjectClass
    kind: str


@dataclass(eq=False)
class Instance:
    cls: ProjectClass
    attributes: dict = field(default_factory=dict)
    stores: Counter = field(default_factory=Counter)
    # What fit was last called with, for transformers applied after a split.
    fitted_on: object = None


def last_name(node):
    """dataclass for @dataclass, @dataclass(...) and @dataclasses.dataclass."""
    if isinstance(node, ast.Call):
        node = node.func
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")


def same_position(node, func=None):
    """A call without arguments at the position of node, for property access."""
    return ast.copy_location(ast.Call(func=func or node, args=[], keywords=[]), node)


class ClassAnalysis:
    """The part of Analyzer that handles classes and their instances."""

    def visit_ClassDef(self, node):
        decorators = {last_name(decorator) for decorator in node.decorator_list}
        if node is not self.module_statement or self.frames or decorators - CLASS_DECORATORS:
            # Nested, conditional and replaced classes: check each method alone.
            self.generic_visit(node)
            return
        bases = [self.expression(base.value if isinstance(base, ast.Subscript) else base)
                 for base in node.bases]
        value = self.value()
        cls = ProjectClass(node, self, self.cell, value, bases, "dataclass" in decorators)
        # Class attributes are not module names.
        saved, self.bindings = self.bindings, dict(self.bindings)
        before = dict(self.bindings)
        try:
            for statement in node.body:
                if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.visit(statement)
                    continue
                kinds = [METHOD_KINDS.get(last_name(d)) for d in statement.decorator_list]
                kind = next((k for k in kinds if k != "method"), "method")
                method = Method(statement, self, self.cell, cls, kind)
                if isinstance(statement, ast.FunctionDef) and None not in kinds:
                    cls.methods[statement.name] = method
                elif not any(last_name(d) in ("setter", "deleter") for d in statement.decorator_list):
                    cls.methods[statement.name] = None  # defined, but cannot be followed
                if not self.file:
                    self.deferred.append(method)
            cls.attributes = {name: bound for name, bound in self.bindings.items()
                              if before.get(name) is not bound}
        finally:
            self.bindings = saved
        self.bindings[node.name] = value
        self.project.functions[value.key] = cls

    # Lookup

    def class_lineage(self, cls):
        """The class and its project bases, in the order methods are looked up."""
        if cls.lineage is None:
            cls.lineage = [cls]  # a class that inherits from itself ends here
            analyzer, found = cls.analyzer, []
            # Names of bases are resolved in the module of the class, not of the caller.
            frames, analyzer.frames = analyzer.frames, []
            try:
                for value in cls.bases:
                    base = analyzer.function_for(value)
                    if isinstance(base, ProjectClass):
                        found.extend(self.class_lineage(base))
            finally:
                analyzer.frames = frames
            # A base shared by two parents comes after both.
            order = [base for index, base in enumerate(found)
                     if base is not cls and base not in found[index + 1:]]
            cls.lineage = [cls, *order[:MAX_BASES]]
        return cls.lineage

    def instance(self, value):
        return self.project.instances.get(value.key)

    def find_method(self, cls, name, after=None):
        lineage = self.class_lineage(cls)
        if after is not None:
            lineage = lineage[lineage.index(after) + 1:] if after in lineage else []
        return next((base.methods[name] for base in lineage if name in base.methods), None)

    def attribute_value(self, instance, name):
        """The current value of an attribute, or None if nothing assigned it."""
        value = instance.attributes.get(name)
        if value is None:
            return None
        if value.key in self.mutated:
            value = instance.attributes[name] = self.latest(value)
        return value

    def latest(self, value):
        """The value after the changes made to it in place."""
        while value.key in self.mutated:
            value = self.mutated[value.key]
        return value

    def holder(self, node):
        """The Instance or local ProjectClass an expression names, without evaluating it."""
        value = self.stored(node)
        if value is None:
            return None
        found = self.instance(value) or self.project.functions.get(value.key)
        return found if isinstance(found, (Instance, ProjectClass)) else None

    def stored(self, node):
        """The value held by a variable or by an attribute of a followed instance."""
        if isinstance(node, ast.Name):
            return self.bindings.get(node.id)
        if isinstance(node, ast.Attribute):
            holder = self.holder(node.value)
            if isinstance(holder, Instance):
                return self.attribute_value(holder, node.attr)
            if holder is not None:
                return holder.attributes.get(node.attr)
        return None

    # Attributes

    def instance_attribute(self, node, owner):
        """The value of obj.name for a followed object, or None for any other owner."""
        instance = self.instance(owner)
        if instance is None:
            cls = self.project.functions.get(owner.key)
            return cls.attributes.get(node.attr) if isinstance(cls, ProjectClass) else None
        value = self.attribute_value(instance, node.attr)
        if value is not None:
            return value
        method = self.find_method(instance.cls, node.attr)
        if method is not None:
            if method.kind == "property":
                value = self.call_function(None, same_position(node), [owner], {}, method)
            return value or self.value((owner,))
        value = next((base.attributes[node.attr] for base in self.class_lineage(instance.cls)
                      if node.attr in base.attributes), None)
        if value is None:
            # Set somewhere this analysis did not follow. It is one unknown value, not
            # a mix of everything the object holds.
            value = instance.attributes[node.attr] = self.value()
        return value

    def store_attribute(self, target, value):
        """Handle self.name = value; False if the target is not a followed object."""
        if not isinstance(target, ast.Attribute):
            return False
        holder = self.holder(target.value)
        if holder is None:
            return False
        holder.attributes[target.attr] = value
        if isinstance(holder, Instance):
            holder.stores[target.attr] += 1
        else:
            self.class_stores(holder)[target.attr] += 1
        return True

    def changed_object(self, target):
        """The stored value that an item or attribute assignment changes in place."""
        base = target.value
        while isinstance(base, (ast.Subscript, ast.Attribute)):
            value = self.stored(base)
            if value is not None:
                return value
            base = base.value
        return self.name(base.id) if isinstance(base, ast.Name) else None

    @staticmethod
    def class_stores(cls):
        """How often the class assigns each attribute name, on any object."""
        if cls.stores is None:
            cls.stores = Counter(node.attr for node in ast.walk(cls.node)
                                 if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store))
        return cls.stores

    def constant_attribute(self, node):
        """The value of self.flag if it is a literal assigned in exactly one place."""
        holder = self.holder(node.value)
        if not isinstance(holder, Instance):
            return None
        lineage = self.class_lineage(holder.cls)
        stores = sum(self.class_stores(cls)[node.attr] for cls in lineage)
        defaults = [cls.attributes[node.attr] for cls in lineage if node.attr in cls.attributes]
        if node.attr in holder.attributes:
            single = stores == 1 and holder.stores[node.attr] == 1 and not defaults
            return holder.attributes[node.attr] if single else None
        return defaults[0] if len(defaults) == 1 and not stores else None

    # Calls

    def instantiate(self, cls, node, args, keywords):
        """Create an instance and run its constructor."""
        # Code that cannot be followed still sees the arguments in the object.
        value = self.value([*args, *keywords.values()], preprocessor=self.inherits_fit(cls))
        instance = self.project.instances[value.key] = Instance(cls)
        constructor = self.find_method(cls, "__init__")
        if constructor is not None:
            self.call_function(None, node, [value, *args], keywords, constructor)
        elif not any(isinstance(arg, ast.Starred) for arg in node.args):
            value = self.bind_fields(instance, value, args, keywords)
            finish = self.find_method(cls, "__post_init__")
            if finish is not None:
                self.call_function(None, same_position(node), [value], {}, finish)
        return value

    def inherits_fit(self, cls):
        """class Scaler(StandardScaler) that keeps fit and transform is still a StandardScaler."""
        return (any(self.is_preprocessor(base.qualified)
                    for parent in self.class_lineage(cls) for base in parent.bases)
                and not any(self.find_method(cls, name)
                            for name in ("fit", "transform", "fit_transform")))

    def bind_fields(self, instance, value, args, keywords):
        """Fields of a dataclass or typing.NamedTuple, in definition order."""
        lineage = self.class_lineage(instance.cls)
        named_tuple = any(base.qualified == "typing.NamedTuple" for cls in lineage for base in cls.bases)
        if not named_tuple and not any(cls.dataclass for cls in lineage):
            return value
        names = dict.fromkeys(statement.target.id for cls in reversed(lineage)
                              for statement in cls.node.body
                              if isinstance(statement, ast.AnnAssign)
                              and isinstance(statement.target, ast.Name)
                              and last_name(statement.annotation) != "ClassVar")
        given = {**dict(zip(names, args)), **{k: v for k, v in keywords.items() if k in names}}
        instance.attributes.update(given)
        instance.stores.update(given.keys())
        if named_tuple and len(given) == len(names):
            value = self.value((value,), items=[given[name] for name in names])
            self.project.instances[value.key] = instance
        return value

    def super_object(self, node):
        """The instance behind super() in the method being analyzed, or None."""
        if not (self.frames and isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "super" and "super" not in self.bindings):
            return None
        method = self.frames[-1].function
        parameters = [*method.node.args.posonlyargs, *method.node.args.args]
        if not isinstance(method, Method) or not parameters:
            return None
        return self.frames[-1].parameters.get(parameters[0].arg)

    def call_method(self, node, owner, name, args, keywords):
        """Analyze a method call on a followed object; None if it is not one."""
        after, base = None, self.super_object(node.func.value)
        if base is not None:
            owner, after = base, self.frames[-1].function.owner
        instance = self.instance(owner)
        if instance is None:
            cls = self.function_for(owner)
            if not isinstance(cls, ProjectClass):
                return None
        else:
            cls = instance.cls
            value = self.attribute_value(instance, name)
            if value is not None and after is None:
                return self.call_function(value, node, args, keywords)
        method = self.find_method(cls, name, after)
        if method is None:
            if name == "fit_transform" and instance is not None:
                return self.fit_then_transform(node, owner, cls, args, keywords)
            return None
        if method.kind == "property":
            return None
        if method.kind == "class":
            args = [cls.value, *args]
        elif method.kind == "method" and instance is not None:
            args = [owner, *args]
        if instance is None or method.kind != "method":
            return self.call_function(None, node, args, keywords, method)
        if name == "transform":
            self.check_fitted_state(instance, args[1] if len(args) > 1 else keywords.get("X"))
        known = self.model_activity()
        result = self.call_function(None, node, args, keywords, method)
        if result is None:
            return None
        if name == "fit":
            instance.fitted_on = args[1] if len(args) > 1 else keywords.get("X")
        if (name in MODEL_METHODS and known == self.model_activity()
                and self.find_method(cls, "transform") is None):
            # A model written by hand: its own class is the estimator.
            result = self.hand_written_model(node, owner, name, args[1:], keywords, result)
        return result

    def call_object(self, owner, node, args, keywords):
        """obj(X), for a class that defines __call__."""
        method = self.find_method(self.instance(owner).cls, "__call__")
        if method is None or method.kind != "method":
            return None
        return self.call_function(None, node, [owner, *args], keywords, method)

    def fit_then_transform(self, node, owner, cls, args, keywords):
        """TransformerMixin.fit_transform: fit(X, y), then transform(X)."""
        source = args[0] if args else keywords.get("X")
        if source is None or not (self.find_method(cls, "fit") and self.find_method(cls, "transform")):
            return None
        for method, given, named in (("fit", args, keywords), ("transform", [source], {})):
            step = same_position(node, ast.copy_location(
                ast.Attribute(node.func.value, method, ast.Load()), node.func))
            result = self.call_method(step, owner, method, given, named)
        return result

    def model_activity(self):
        return len(self.trained_on), len(self.predictions), sum(len(g.events) for g in self.groups)

    def hand_written_model(self, node, owner, name, args, keywords, result):
        source = args[0] if args else keywords.get("X")
        parts = [*args, *keywords.values()]
        if name in {"fit", "partial_fit", "fit_predict"}:
            self.train_model(node, owner, result, source, keywords, parts)
            return result
        if self.instance(result) is None:
            # Loops in the body can hide that the predictions come from the rows.
            result = self.value((result, *parts))
        self.evaluate_model(node, owner, name, source, result)
        return result

    def check_fitted_state(self, instance, source):
        """Report statistics learned before a split when transform uses them after it."""
        fitted = instance.fitted_on
        if fitted is None or source is None:
            return
        if not any(source.lineage & group.roots and fitted.key in group.sources
                   for group in self.groups):
            return
        for name in instance.attributes:
            value = self.attribute_value(instance, name)
            if fitted.key in value.lineage:
                self.diagnostics.update(value.statistics - fitted.statistics)
                self.diagnostics.update(value.test_statistics - fitted.test_statistics)

    def expression_scope(self, node):
        """The call or object an expression's names belong to, and the value it starts from."""
        while isinstance(node, (ast.Attribute, ast.Subscript)):
            holder = self.holder(node.value)
            if isinstance(holder, Instance):
                break
            node = node.value
        else:
            holder = None
        value = self.stored(node)
        scope = id(holder) if holder else self.frames[-1].number if self.frames else 0
        return scope, value.key if value else None

    @staticmethod
    def same_expression(first, second):
        """Equal text, in one scope or starting from the same value in two scopes."""
        if first is None or second is None:
            return first is second
        return first[2] == second[2] and (first[0] == second[0] or (
            first[1] is not None and first[1] == second[1]))
