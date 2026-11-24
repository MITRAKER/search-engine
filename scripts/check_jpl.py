"""Check Python code against our adaptation of NASA/JPL's "Power of Ten" rules.

Gerard Holzmann, "The Power of Ten: Rules for Developing Safety-Critical
Code", IEEE Computer, 2006. Most rules are enforced by ruff and mypy (see
docs/CODING_STANDARD.md). This script covers the ones they don't, one file
at a time:

    JPL1  no recursion: no function or method that can reach itself through
          calls made in the same file. Calls are followed by name, the way
          Python looks names up (so nested functions count, and inside a
          lambda or a comprehension its parameters and variables hide a
          function of the same name), through self, cls and type(self),
          through ClassName.method and Outer.Inner.method, and from
          ClassName(...), Outer.Inner(...), cls(...) or type(self)(...) to
          __init__. A call inside a lambda counts as a call made by the
          function that holds the lambda.
    JPL2  no loop that is unbounded by construction: no ``while True`` (or
          any other true constant, or ``not`` a false one), and no loop or
          comprehension over itertools.count, itertools.cycle,
          itertools.repeat without a count, or iter(function, sentinel),
          also through enumerate, filter or itertools.islice with None as
          its stop, or through map or zip when all their iterables are such
          iterators.
    JPL4  no function longer than 60 lines.
    JPL6  no shared state that can change: no ``global`` or ``nonlocal``, no
          globals(), no changes to sys.modules or sys.path, and no function
          that sets or deletes an attribute of a class of the file (by the
          class's name, or through cls or type(self)). Every name that
          module-level code assigns is marked Final (or TypeAlias). A for
          or with target, :=, except ... as and a match pattern cannot
          carry the mark, so they may not set a name there. No mark is
          needed for imports, functions, classes, dunder names (two
          underscores at both ends, like __all__), and type variables and
          NewTypes made by TypeVar, ParamSpec, TypeVarTuple or NewType from
          typing or typing_extensions, which mypy does not let us mark.
          No list, dict, set or other mutable container is stored at module
          or class level (in any class body, also of a class defined inside
          a function) unless it is frozen on the spot by tuple, frozenset or
          MappingProxyType. Test files are exempt from this module and class
          level part, so that they can keep their tables of cases.
    JPL8  no code made or loaded at runtime: no eval, exec, compile or
          __import__ (also under another name or through builtins), no
          importlib.import_module, runpy, exec_module or load_module,
          whether called or used as a value; and no monkey-patching, that
          is, setting or deleting an attribute of something imported.
    JPL9  no attribute found by a name computed at runtime: getattr,
          setattr, delattr, hasattr, inspect.getattr_static,
          operator.attrgetter and methodcaller and the __getattribute__
          family, called with a computed name (also by keyword, as in
          attr=) or used as a value, since whoever calls one later can pass
          any name; and keys of vars(), globals(), locals() or a __dict__,
          whether looked up, tested with ``in``, set or deleted (``[key]``,
          get, pop, setdefault and their dunder forms), or brought in by
          update or ``|=``. A string literal, or a module-level Final
          string, is a fixed name; update and ``|=`` need keyword arguments
          or a dict display with fixed keys.
    JPL0  a file that cannot be read, parsed or checked. It is reported, and
          the run goes on to the other files.

Imported names are looked up the way Python does: an import inside a
function counts only in that function and the functions inside it, and a
parameter or variable of the same name hides an import.

A test file is one named test_*.py, or one in a directory named tests. Only
the path inside a target given on the command line counts, together with
the target directory's own name: ``check_jpl.py tests`` checks test files,
but code that happens to sit below some directory named tests is not taken
for tests.

What one file cannot show, or this checker does not follow, is left to
review: calls through objects passed in as arguments, through properties,
dunder methods and inheritance; calls through a decorator that wraps a
function (its name then means the wrapper, which may call back) and through
a method's other name in a class body (step = walk); calls between files;
whether a value built by a function call can change; and code written on
purpose to slip past these checks.

Usage:  python scripts/check_jpl.py searchengine scripts tests
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePath
from types import MappingProxyType
from typing import Final, TypeAlias

MAX_FUNCTION_LINES: Final = 60
BINDING_NODES: Final = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.ExceptHandler,
    ast.MatchAs,
    ast.MatchStar,
)
BLOCK_NODES: Final = (ast.stmt, ast.excepthandler, ast.match_case)
COMPREHENSIONS: Final = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

# JPL2: iterators that never stop.
ENDLESS_ITERATORS: Final = frozenset({"itertools.count", "itertools.cycle"})

# JPL6: what makes state shared and changeable.
MUTABLE_DISPLAYS: Final = (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)
MUTABLE_FACTORIES: Final = frozenset(
    {
        "list",
        "dict",
        "set",
        "bytearray",
        "collections.defaultdict",
        "collections.OrderedDict",
        "collections.Counter",
        "collections.deque",
    }
)
FREEZERS: Final = frozenset({"tuple", "frozenset", "types.MappingProxyType"})
CONSTANT_MARKS: Final = frozenset({"Final", "TypeAlias"})
# What makes type variables and NewTypes, which mypy does not let us mark Final.
TYPE_MAKERS: Final = frozenset(
    {
        "typing.TypeVar",
        "typing.ParamSpec",
        "typing.TypeVarTuple",
        "typing.NewType",
        "typing_extensions.TypeVar",
        "typing_extensions.ParamSpec",
        "typing_extensions.TypeVarTuple",
        "typing_extensions.NewType",
    }
)
SHARED_MODULE_STATE: Final = frozenset({"sys.modules", "sys.path"})
MUTATING_METHODS: Final = frozenset(
    {
        "append",
        "extend",
        "insert",
        "remove",
        "pop",
        "popitem",
        "clear",
        "update",
        "setdefault",
        "sort",
        "reverse",
        "__setitem__",
        "__delitem__",
    }
)
MUTABLE_MESSAGE: Final = (
    "a mutable container at {level} level is shared state"
    " (use a tuple, frozenset or MappingProxyType)"
)

# JPL8: ways to run code that is not written in the file.
DYNAMIC_CODE: Final = frozenset({"eval", "exec", "compile", "__import__"})
CODE_LOADERS: Final = frozenset(
    {"importlib.import_module", "importlib.__import__", "runpy.run_path", "runpy.run_module"}
)
LOADER_METHODS: Final = frozenset({"exec_module", "load_module"})

# JPL9: functions that look an attribute up by name, and which argument
# holds the name.
NAME_ARGUMENT: Final = MappingProxyType(
    {
        "getattr": 1,
        "setattr": 1,
        "delattr": 1,
        "hasattr": 1,
        "inspect.getattr_static": 1,
        "operator.methodcaller": 0,
    }
)
# The same for the __getattribute__ family, counted from the end, because a
# call can be bound, obj.__getattribute__(name), or not,
# object.__getattribute__(obj, name).
NAME_ARGUMENT_FROM_END: Final = MappingProxyType(
    {"__getattribute__": 1, "__getattr__": 1, "__delattr__": 1, "__setattr__": 2}
)
# The functions that can also take the name by keyword, and the keyword.
NAME_KEYWORD: Final = MappingProxyType({"inspect.getattr_static": "attr"})
# Every function that looks attributes up by name: used as a value, it can
# later be called with any name.
NAME_FINDERS: Final = frozenset({*NAME_ARGUMENT, "operator.attrgetter"})
NAMESPACES: Final = frozenset({"vars", "globals", "locals"})
# The methods of a namespace dict whose first argument is a name.
NAMESPACE_METHODS: Final = frozenset(
    {"get", "pop", "setdefault", "__getitem__", "__contains__", "__setitem__", "__delitem__"}
)

FunctionNode: TypeAlias = ast.FunctionDef | ast.AsyncFunctionDef
Comprehension: TypeAlias = ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
# JPL9: how a node uses a namespace dict: message template, what to show, keys.
NamespaceUse: TypeAlias = tuple[str, ast.expr, list[ast.expr]]


@dataclass(frozen=True, slots=True)
class Violation:
    path: str
    line: int
    rule: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.rule} {self.message}"


@dataclass(frozen=True, slots=True)
class Function:
    """A function or method, and where the names it uses are looked up."""

    name: str  # qualified, like "Tree.walk" or "outer.<locals>.inner"
    node: FunctionNode
    scopes: tuple[str, ...]  # enclosing function scopes, innermost first; "" is the module
    owner: str  # "Tree." when self and cls mean an instance of Tree, else ""


@dataclass(frozen=True, slots=True)
class Module:
    """What the checks need to know about a whole file."""

    path: str
    functions: tuple[Function, ...]
    classes: frozenset[str]  # qualified class names
    names: frozenset[str]  # qualified names of every function and class
    local: Mapping[str, frozenset[str]]  # scope ("" or "f.<locals>.") -> names it binds
    # scope -> each imported name code there sees -> what it was imported as
    imports: Mapping[str, Mapping[str, str]]
    constants: frozenset[str]  # module-level Final strings
    is_test: bool


@dataclass(frozen=True, slots=True)
class Place:
    """Where code runs: in a function, or at module level (None), and inside
    which lambdas and comprehensions there, by the names they bind."""

    function: Function | None
    shadowed: frozenset[str] = frozenset()

    @property
    def owner(self) -> str:
        """ "Tree." when self and cls mean an instance of Tree here, else ""."""
        return self.function.owner if self.function else ""


AT_MODULE_LEVEL: Final = Place(None)


@dataclass(frozen=True, slots=True)
class Context:
    """What the checks of one node need: its file, where it runs, the
    imported names it sees there, its level ("module" or "class" for a
    statement that runs at module level or in a class body, else ""), and
    whether it is the function that a call calls."""

    module: Module
    place: Place
    imports: Mapping[str, str]
    level: str
    called: bool


# ---------- reading a file ----------


def _definitions(tree: ast.AST) -> tuple[list[Function], set[str]]:
    """Every function and class, wherever it is defined (also inside if,
    try or with blocks), with qualified names like Python's __qualname__."""
    functions: list[Function] = []
    classes: set[str] = set()
    stack: list[tuple[ast.AST, str, tuple[str, ...], str]] = [(tree, "", ("",), "")]
    while stack:  # bounded: each node is pushed exactly once
        node, prefix, scopes, owner = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                name = f"{prefix}{child.name}"
                classes.add(name)
                stack.append((child, f"{name}.", scopes, f"{name}."))
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}{child.name}"
                functions.append(Function(name, child, scopes, owner))
                inner = f"{name}.<locals>."
                stack.append((child, inner, (inner, *scopes), owner))
            else:
                stack.append((child, prefix, scopes, owner))
    return functions, classes


def _imports(body: Sequence[ast.AST]) -> dict[str, str]:
    """Each name that ``body`` imports itself (not in the functions defined
    in it), and the module or module attribute it stands for. Relative
    imports keep their dots, like ".scoring.bm25"."""
    names: dict[str, str] = {}
    for node, _ in _own_nodes(body):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                names[alias.asname or top] = alias.name if alias.asname else top
        elif isinstance(node, ast.ImportFrom):
            base = "." * node.level + (node.module or "")
            separator = "." if node.module else ""
            for alias in node.names:
                names[alias.asname or alias.name] = f"{base}{separator}{alias.name}"
    return names


def _annotation_name(annotation: ast.expr) -> str:
    """The name of a type annotation, without its arguments or module:
    "Final" for ``Final``, ``Final[int]`` and ``typing.Final``."""
    if isinstance(annotation, ast.Subscript):
        annotation = annotation.value
    if isinstance(annotation, ast.Attribute):
        return annotation.attr
    return annotation.id if isinstance(annotation, ast.Name) else ""


def _final_strings(tree: ast.Module) -> frozenset[str]:
    """Module-level names declared ``NAME: Final = "text"``."""
    return frozenset(
        node.target.id
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and _annotation_name(node.annotation) == "Final"
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def _parameters(args: ast.arguments) -> frozenset[str]:
    every = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
    return frozenset(arg.arg for arg in every if arg is not None)


def _walruses_in(nodes: Iterable[ast.AST]) -> list[ast.NamedExpr]:
    """The := expressions in ``nodes`` and in the expressions inside them,
    also inside a comprehension, but not in a lambda's body: a := there sets
    a name of the lambda."""
    found: list[ast.NamedExpr] = []
    stack = list(nodes)
    while stack:  # bounded: each node is visited once
        node = stack.pop()
        if isinstance(node, ast.NamedExpr):
            found.append(node)
        stack.extend([node.args] if isinstance(node, ast.Lambda) else ast.iter_child_nodes(node))
    return found


def _comprehension_parts(
    node: Comprehension, shadowed: frozenset[str]
) -> list[tuple[ast.AST, frozenset[str]]]:
    """The parts of a comprehension. Its first iterable runs in the code
    around it; everything else sees the comprehension's variables."""
    targets = (name for generator in node.generators for name in ast.walk(generator.target))
    inner = shadowed | {name.id for name in targets if isinstance(name, ast.Name)}
    first, *rest = node.generators
    parts: list[ast.AST] = [first.target, *first.ifs]
    for generator in rest:
        parts += [generator.target, generator.iter, *generator.ifs]
    parts += [
        child for child in ast.iter_child_nodes(node) if not isinstance(child, ast.comprehension)
    ]
    return [(first.iter, shadowed), *((part, inner) for part in parts)]


def _runs_here(
    node: ast.AST, shadowed: frozenset[str], class_bodies: bool = True
) -> list[tuple[ast.AST, frozenset[str]]]:
    """The parts of ``node`` that run when the code around it runs, each
    with the names that the lambdas and comprehensions around it bind. A
    nested function's body runs later, when it is called, but its decorators
    and default values run where it is defined. A class body runs at once,
    but the names it sets are the class's: with ``class_bodies`` False, only
    a class's decorators, bases and keywords are listed."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        defaults = [*node.args.defaults, *node.args.kw_defaults]
        parts = [*node.decorator_list, *(value for value in defaults if value is not None)]
        return [(part, shadowed) for part in parts]
    if isinstance(node, ast.ClassDef) and not class_bodies:
        header: list[ast.AST] = [*node.decorator_list, *node.bases, *node.keywords]
        return [(part, shadowed) for part in header]
    if isinstance(node, ast.Lambda):  # default values run outside the lambda
        walruses = _walruses_in([node.body])
        inner = _parameters(node.args) | {walrus.target.id for walrus in walruses}
        return [(node.args, shadowed), (node.body, shadowed | inner)]
    if isinstance(node, COMPREHENSIONS):
        return _comprehension_parts(node, shadowed)
    return [(child, shadowed) for child in ast.iter_child_nodes(node)]


def _own_nodes(
    body: Sequence[ast.AST], class_bodies: bool = True
) -> Iterator[tuple[ast.AST, frozenset[str]]]:
    """The nodes that run when ``body`` runs, without the bodies of the
    functions defined in it (nor class bodies, if ``class_bodies`` is False).
    Each comes with the names that the lambdas and comprehensions around it
    bind (a lambda's parameters and what a := in it sets, a comprehension's
    variables), since there those names mean nothing else."""
    stack: list[tuple[ast.AST, frozenset[str]]] = [(node, frozenset()) for node in body]
    while stack:  # bounded: each node is visited once
        node, shadowed = stack.pop()
        yield node, shadowed
        stack.extend(_runs_here(node, shadowed, class_bodies))


def _local_names(body: Sequence[ast.AST], parameters: frozenset[str]) -> frozenset[str]:
    """The names a function (or the module) binds itself: its parameters,
    and the names it assigns, imports, catches or defines. A comprehension's
    variables belong to the comprehension, but := inside one binds here. A
    lambda's parameters and what a := in it sets belong to the lambda, and
    what a class body sets belongs to the class."""
    names = set(parameters)
    for node, shadowed in _own_nodes(body, class_bodies=False):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store)
            and node.id not in shadowed
        ):
            names.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, BINDING_NODES) and node.name:
            names.add(node.name)
    return frozenset(names)


def _local_scopes(tree: ast.Module, functions: Sequence[Function]) -> dict[str, frozenset[str]]:
    """The names each scope binds: "" for the module, "f.<locals>." for each
    function f. A function defined twice binds the names of both."""
    bodies: dict[str, list[ast.stmt]] = {"": tree.body}
    parameters: dict[str, frozenset[str]] = {"": frozenset()}
    for f in functions:
        scope = f"{f.name}.<locals>."
        bodies[scope] = [*bodies.get(scope, []), *f.node.body]
        parameters[scope] = parameters.get(scope, frozenset()) | _parameters(f.node.args)
    return {scope: _local_names(body, parameters[scope]) for scope, body in bodies.items()}


def _scope_imports(
    tree: ast.Module, functions: Sequence[Function], local: Mapping[str, frozenset[str]]
) -> dict[str, Mapping[str, str]]:
    """The imported names each scope sees, the way Python looks names up:
    its own imports, and those of the scopes around it, unless it binds the
    same name itself (a parameter or a local variable hides an import)."""
    own: dict[str, dict[str, str]] = {"": _imports(tree.body)}
    for f in functions:
        scope = f"{f.name}.<locals>."
        own[scope] = {**own.get(scope, {}), **_imports(f.node.body)}
    seen: dict[str, Mapping[str, str]] = {"": MappingProxyType(own[""])}
    for f in functions:  # a function always comes after the functions around it
        scope = f"{f.name}.<locals>."
        around = seen[f.scopes[0]]
        visible = {name: full for name, full in around.items() if name not in local[scope]}
        seen[scope] = MappingProxyType({**visible, **own[scope]})
    return seen


def _is_test_file(relative: PurePath) -> bool:
    """True for a test file: one named test_*.py, or one in a directory
    named tests. ``relative`` is the file's path within the target it was
    found under, starting with the target directory's own name, so that no
    directory above the target counts."""
    return relative.name.startswith("test_") or "tests" in relative.parts[:-1]


def read_module(tree: ast.Module, path: str, is_test: bool) -> Module:
    functions, classes = _definitions(tree)
    names = frozenset(f.name for f in functions) | classes
    local = _local_scopes(tree, functions)
    return Module(
        path,
        tuple(functions),
        frozenset(classes),
        names,
        MappingProxyType(local),
        MappingProxyType(_scope_imports(tree, functions, local)),
        _final_strings(tree),
        is_test,
    )


def dotted_name(node: ast.AST, imports: Mapping[str, str]) -> str:
    """The full name an expression refers to, like "itertools.count" for
    ``it.count`` after ``import itertools as it``, or "" if it is not a
    name. Builtins lose their prefix, so ``builtins.eval`` is just "eval"."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):  # bounded by the depth of the expression
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ""
    return _without_builtins(".".join([imports.get(node.id, node.id), *reversed(parts)]))


def _without_builtins(name: str) -> str:
    return name.removeprefix("builtins.").removeprefix("__builtins__.")


def _line(node: ast.AST) -> int:
    """Where ``node`` starts. A comprehension's ``for`` clause and a match's
    ``case`` clause have no position of their own, so they take the position
    of what the loop runs over, or of the case's pattern."""
    if isinstance(node, ast.comprehension):
        node = node.iter
    elif isinstance(node, ast.match_case):
        node = node.pattern
    return getattr(node, "lineno", 1)


# ---------- looking names up ----------


def _scope_chain(place: Place) -> tuple[str, ...]:
    """The scopes a bare name is looked up in at ``place``, innermost first:
    "f.<locals>." for a function f, then "" for the module."""
    function = place.function
    return ("",) if function is None else (f"{function.name}.<locals>.", *function.scopes)


def _resolve(name: str, place: Place, module: Module) -> str:
    """The function or class a bare name means at ``place``, looked up the
    way Python does: in the lambdas and comprehensions around it, in the
    function itself, then in the functions around it, then in the module.
    "" if a variable of that name is found first, or nothing is."""
    if name in place.shadowed:
        return ""
    for scope in _scope_chain(place):
        if f"{scope}{name}" in module.names:
            return f"{scope}{name}"
        if name in module.local[scope]:
            return ""
    return ""


def _imports_at(place: Place, module: Module) -> Mapping[str, str]:
    """The imported names that code at ``place`` sees (see _scope_imports).
    A lambda's parameter or a comprehension's variable hides one there."""
    imports = module.imports[_scope_chain(place)[0]]
    if place.shadowed.isdisjoint(imports):
        return imports
    return {name: full for name, full in imports.items() if name not in place.shadowed}


def _is_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def _is_type_of_self(node: ast.AST) -> bool:
    """True for the call ``type(self)``. It is told by its shape, not by
    ast.unparse, which fails on some valid code."""
    return (
        isinstance(node, ast.Call)
        and _is_name(node.func, "type")
        and len(node.args) == 1
        and not node.keywords
        and _is_name(node.args[0], "self")
    )


def _class_named(node: ast.expr, place: Place, module: Module) -> str:
    """The qualified name of the class of this file that ``node`` names at
    ``place``: a class by its name, a nested class by its dotted path (like
    Outer.Inner), or, in a method, cls or type(self). "" for anything else."""
    attributes: list[str] = []
    while isinstance(node, ast.Attribute):  # bounded by the depth of the expression
        attributes.append(node.attr)
        node = node.value
    if place.owner and (_is_name(node, "cls") or _is_type_of_self(node)):
        path = place.owner.removesuffix(".")
    elif isinstance(node, ast.Name):
        path = _resolve(node.id, place, module)
    else:
        return ""
    for attribute in reversed(attributes):  # bounded by the depth of the expression
        path = f"{path}.{attribute}" if path in module.classes else ""
    return path if path in module.classes else ""


# ---------- JPL1: recursion ----------


def _callee(func: ast.expr, place: Place, module: Module) -> str:
    """The qualified name of the function or method a call at ``place``
    runs, or "" if this file cannot tell. Calling a class runs __init__."""
    called_class = _class_named(func, place, module)
    if called_class:
        return f"{called_class}.__init__"
    if isinstance(func, ast.Name):
        return _resolve(func.id, place, module)
    if not isinstance(func, ast.Attribute):
        return ""
    if place.owner and _is_name(func.value, "self"):
        return f"{place.owner}{func.attr}"
    owner = _class_named(func.value, place, module)
    return f"{owner}.{func.attr}" if owner else ""


def call_graph(module: Module) -> dict[str, set[str]]:
    """The functions of the file that each function calls."""
    graph: dict[str, set[str]] = {f.name: set() for f in module.functions}
    for f in module.functions:
        calls = (
            _callee(node.func, Place(f, shadowed), module)
            for node, shadowed in _own_nodes(f.node.body)
            if isinstance(node, ast.Call)
        )
        graph[f.name].update(calls)
    return {name: callees & graph.keys() for name, callees in graph.items()}


def _on_cycle(graph: Mapping[str, set[str]], start: str) -> bool:
    """True if ``start`` can reach itself through the call graph."""
    seen: set[str] = set()
    frontier = list(graph[start])
    while frontier:  # bounded: each function is visited at most once
        name = frontier.pop()
        if name == start:
            return True
        if name not in seen:
            seen.add(name)
            frontier.extend(graph[name])
    return False


def check_recursion(module: Module) -> list[Violation]:
    graph = call_graph(module)
    return [
        Violation(module.path, f.node.lineno, "JPL1", f"{f.name} is recursive")
        for f in module.functions
        if _on_cycle(graph, f.name)
    ]


# ---------- JPL4: function length ----------


def check_function_length(module: Module) -> list[Violation]:
    found = []
    for f in module.functions:
        length = (f.node.end_lineno or f.node.lineno) - f.node.lineno + 1
        if length > MAX_FUNCTION_LINES:
            message = f"{f.name} is {length} lines long (max {MAX_FUNCTION_LINES})"
            found.append(Violation(module.path, f.node.lineno, "JPL4", message))
    return found


# ---------- JPL2: loops ----------


def _always_true(test: ast.expr) -> bool:
    """True for a constant that is true, or ``not`` a constant that is false."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return isinstance(test.operand, ast.Constant) and not test.operand.value
    return isinstance(test, ast.Constant) and bool(test.value)


def _endless_iterator(iterable: ast.expr, imports: Mapping[str, str]) -> str:
    """The name of an iterator that never stops, if ``iterable`` is one."""
    if not isinstance(iterable, ast.Call):
        return ""
    name = dotted_name(iterable.func, imports)
    counted = len(iterable.args) > 1 or any(kw.arg == "times" for kw in iterable.keywords)
    if name in ENDLESS_ITERATORS or (name == "itertools.repeat" and not counted):
        return name
    return "iter(function, sentinel)" if name == "iter" and len(iterable.args) == 2 else ""


def _wrapped(iterable: ast.expr, imports: Mapping[str, str]) -> list[ast.expr] | None:
    """The iterables that ``iterable`` runs over, if it is a call that goes
    on as long as all of them do: enumerate, filter, map, zip, or
    itertools.islice with None as its stop. None for anything else, and
    for a call with an argument unpacked with *, which could be anything."""
    if not isinstance(iterable, ast.Call):
        return None
    args = iterable.args
    if any(isinstance(arg, ast.Starred) for arg in args):
        return None
    name = dotted_name(iterable.func, imports)
    if name == "enumerate":
        return args[:1]
    if name in ("filter", "map"):  # the first argument is a function
        return args[1:]
    if name == "zip":
        return args
    stop = args[1] if len(args) == 2 else args[2] if len(args) > 2 else None
    no_stop = isinstance(stop, ast.Constant) and stop.value is None
    return args[:1] if name == "itertools.islice" and no_stop else None


def _endless(iterable: ast.expr, imports: Mapping[str, str]) -> str:
    """The name of an iterator that never stops, if ``iterable`` is one or
    runs over them alone (see _wrapped), like enumerate(itertools.cycle(xs))
    or zip(itertools.count(), itertools.count(1))."""
    names: list[str] = []
    stack = [iterable]
    while stack:  # bounded by the size of the expression
        part = stack.pop()
        inner = _wrapped(part, imports)
        if inner:
            stack.extend(reversed(inner))
            continue
        name = "" if inner is not None else _endless_iterator(part, imports)
        if not name:
            return ""
        names.append(name)
    return names[0]


def check_loop(node: ast.AST, context: Context) -> str | None:
    """JPL2: loops that never end by construction."""
    if isinstance(node, ast.While) and _always_true(node.test):
        return f"loop has no upper bound (while {ast.unparse(node.test)})"
    if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
        endless = _endless(node.iter, context.imports)
        if endless:
            return f"loop has no upper bound (for over {endless})"
    return None


# ---------- JPL6: shared state ----------


def _changed_module_state(node: ast.AST, imports: Mapping[str, str]) -> str:
    """ "sys.modules" or "sys.path" if ``node`` changes one of them."""
    if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(
        node.ctx, (ast.Store, ast.Del)
    ):
        target = node.value
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr not in MUTATING_METHODS:
            return ""
        target = node.func.value
    else:
        return ""
    name = dotted_name(target, imports)
    while name not in SHARED_MODULE_STATE and isinstance(target, (ast.Attribute, ast.Subscript)):
        target = target.value  # bounded by the depth of the expression
        name = dotted_name(target, imports)
    return name if name in SHARED_MODULE_STATE else ""


def _makes_a_type(node: ast.AST, imports: Mapping[str, str]) -> bool:
    """True for an assignment like ``T = TypeVar("T")``: its value is a call
    to TypeVar, ParamSpec, TypeVarTuple or NewType, imported from typing or
    typing_extensions. mypy rejects such a name marked Final or TypeAlias."""
    if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
        return False
    return dotted_name(node.value.func, imports) in TYPE_MAKERS


def _is_dunder(name: str) -> bool:
    """True for a name like __all__, which starts and ends with two
    underscores. A name like __cache only starts with them."""
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def _stored_names(targets: Iterable[ast.AST]) -> list[str]:
    """The names that assigning to ``targets`` sets: x, y and z for
    ``x, (y, z)``, but none for obj.x or table[key]."""
    return [
        child.id
        for target in targets
        for child in ast.walk(target)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
    ]


def _assigned_names(node: ast.AST, imports: Mapping[str, str]) -> list[str]:
    """The names an assignment (=, with an annotation, or augmented) sets
    without marking them Final or TypeAlias. A type variable or NewType
    needs no mark (see _makes_a_type)."""
    if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) or node.value is None:
        return []
    if isinstance(node, ast.AnnAssign) and _annotation_name(node.annotation) in CONSTANT_MARKS:
        return []
    if _makes_a_type(node, imports):
        return []
    return _stored_names(node.targets if isinstance(node, ast.Assign) else [node.target])


def _captured_names(pattern: ast.pattern) -> list[str]:
    """The names a match pattern sets: x in ``case x``, ``case [*x]``,
    ``case {**x}`` and ``case Point() as x``."""
    names = []
    for node in ast.walk(pattern):
        if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            names.append(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names.append(node.rest)
    return names


def _bound_names(node: ast.AST) -> tuple[str, list[str]]:
    """How ``node`` sets names that no Final mark can cover, and which: a
    for or with target, :=, except ... as, or a match pattern."""
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return "a for loop", _stored_names([node.target])
    if isinstance(node, (ast.With, ast.AsyncWith)):
        targets = (item.optional_vars for item in node.items if item.optional_vars)
        return "a with statement", _stored_names(targets)
    if isinstance(node, ast.NamedExpr):
        return ":=", [node.target.id]
    if isinstance(node, ast.ExceptHandler):
        return "an except clause", [node.name] if node.name else []
    if isinstance(node, ast.match_case):
        return "a match pattern", _captured_names(node.pattern)
    return "", []


def _unmarked_names(node: ast.AST, imports: Mapping[str, str]) -> str:
    """JPL6 for module-level code that sets names without a Final mark.
    Dunder names such as __all__ need no mark."""
    how, bound = _bound_names(node)
    names = ", ".join(name for name in bound if not _is_dunder(name))
    if names:
        return f"module-level name {names} is set by {how} and cannot be marked Final"
    names = ", ".join(name for name in _assigned_names(node, imports) if not _is_dunder(name))
    return f"module-level name {names} is not marked Final" if names else ""


def _elements(container: ast.expr) -> list[ast.expr]:
    """What a container display or comprehension stores."""
    if isinstance(container, (ast.List, ast.Set, ast.Tuple)):
        return container.elts
    if isinstance(container, ast.Dict):
        return container.values
    if isinstance(container, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        return [container.elt]
    return [container.value] if isinstance(container, ast.DictComp) else []


def _mutable_value(value: ast.expr, imports: Mapping[str, str]) -> bool:
    """True if ``value`` stores a list, dict, set or other mutable container
    that is not frozen on the spot by tuple, frozenset or MappingProxyType.
    A freezer copies the container it is given, so only what that container
    holds is kept, also when a call makes it: in MappingProxyType(dict(a=[]))
    the list is kept."""
    stack: list[tuple[ast.expr, bool]] = [(value, False)]  # (part, copied by a freezer)
    while stack:  # bounded: each part of the expression is looked at once
        part, copied = stack.pop()
        name = dotted_name(part.func, imports) if isinstance(part, ast.Call) else ""
        if isinstance(part, ast.IfExp):
            stack += [(part.body, copied), (part.orelse, copied)]
        elif isinstance(part, ast.NamedExpr):  # (name := value) keeps the value
            stack.append((part.value, copied))
        elif isinstance(part, ast.Call) and (
            name in FREEZERS or (copied and name in MUTABLE_FACTORIES)
        ):
            stack += [(arg, True) for arg in part.args]
            stack += [(keyword.value, keyword.arg is None) for keyword in part.keywords]
        elif copied:
            stack += [(element, False) for element in _elements(part)]
        elif isinstance(part, MUTABLE_DISPLAYS) or name in MUTABLE_FACTORIES:
            return True
        elif isinstance(part, ast.Tuple):
            stack += [(element, False) for element in part.elts]
    return False


def _stored_state(node: ast.AST, context: Context) -> str | None:
    """JPL6 for a statement that runs at module level or in a class body,
    and for a := in one."""
    unmarked = _unmarked_names(node, context.imports) if context.level == "module" else ""
    if unmarked:
        return unmarked
    stores = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)
    value = node.value if isinstance(node, stores) else None
    if value is not None and _mutable_value(value, context.imports):
        return MUTABLE_MESSAGE.format(level=context.level)
    return None


def _changed_object(node: ast.AST, imports: Mapping[str, str]) -> ast.expr | None:
    """The object whose attribute ``node`` sets or deletes, if it does: by
    an assignment, an augmented assignment, del, setattr or delattr."""
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
        return node.value
    if (
        isinstance(node, ast.Call)
        and node.args
        and dotted_name(node.func, imports) in ("setattr", "delattr")
    ):
        return node.args[0]
    return None


def _changed_class(node: ast.AST, context: Context) -> str:
    """What ``node`` sets or deletes on a class of this file, if it runs in
    a function and does."""
    changed = _changed_object(node, context.imports)
    if context.place.function is None or changed is None:
        return ""
    return ast.unparse(node) if _class_named(changed, context.place, context.module) else ""


def check_state(node: ast.AST, context: Context) -> str | None:
    """JPL6: state that is shared and can change."""
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return "global/nonlocal state is not allowed"
    if isinstance(node, ast.Call) and dotted_name(node.func, context.imports) == "globals":
        return "module state through globals() is not allowed"
    changed = _changed_module_state(node, context.imports)
    if changed:
        return f"changing {changed} is not allowed"
    changed = _changed_class(node, context)
    if changed:
        return f"changing class-level state is not allowed: {changed}"
    if not context.level or context.module.is_test:
        return None
    return _stored_state(node, context)


# ---------- JPL8: dynamic code and monkey-patching ----------


def _code_loader(call: ast.Call, imports: Mapping[str, str]) -> str:
    """How ``call`` loads code at runtime, if it does."""
    name = dotted_name(call.func, imports)
    if name in CODE_LOADERS:
        return f"{name}()"
    if isinstance(call.func, ast.Attribute) and call.func.attr in LOADER_METHODS:
        return f"{call.func.attr}()"
    looked_up = call.args[1] if name == "getattr" and len(call.args) > 1 else None
    if not isinstance(looked_up, ast.Constant) or not isinstance(looked_up.value, str):
        return ""
    attribute = looked_up.value
    full = _without_builtins(f"{dotted_name(call.args[0], imports)}.{attribute}")
    if full in DYNAMIC_CODE or full in CODE_LOADERS or attribute in LOADER_METHODS:
        return f"getattr(..., {attribute!r})"
    return ""


def _patched(node: ast.AST, imports: Mapping[str, str]) -> str:
    """What ``node`` sets or deletes on something imported, if anything. A
    name counts as imported only where Python would find the import: a
    parameter or a local variable of the same name is something else."""
    root = _changed_object(node, imports)
    while isinstance(root, (ast.Attribute, ast.Subscript)):  # bounded by expression depth
        root = root.value
    imported = isinstance(root, ast.Name) and root.id in imports
    return ast.unparse(node) if imported else ""


def _referred_code(node: ast.AST, context: Context) -> str:
    """The code runner or loader that ``node`` refers to, if it does: eval
    and the like wherever they appear, and importlib.import_module, runpy
    and exec_module when they are not called on the spot but used as a
    value, which runs them later (a call is reported as a call)."""
    if not isinstance(node, (ast.Name, ast.Attribute)) or not isinstance(node.ctx, ast.Load):
        return ""
    name = dotted_name(node, context.imports)
    if name in DYNAMIC_CODE:
        return name
    if context.called:
        return ""
    if isinstance(node, ast.Attribute) and node.attr in LOADER_METHODS:
        return node.attr
    return name if name in CODE_LOADERS else ""


def check_dynamic_code(node: ast.AST, context: Context) -> str | None:
    """JPL8: code made or loaded at runtime, and monkey-patching."""
    referred = _referred_code(node, context)
    if referred in DYNAMIC_CODE:
        return f"dynamic code via {referred}"
    loader = _code_loader(node, context.imports) if isinstance(node, ast.Call) else referred
    if loader:
        return f"code loaded at runtime via {loader}"
    patched = _patched(node, context.imports)
    return f"monkey-patching: {patched}" if patched else None


# ---------- JPL9: attributes by computed names ----------


def _fixed_name(node: ast.expr, module: Module) -> bool:
    """True for a literal, or a module-level Final string."""
    if isinstance(node, ast.Constant):
        return True
    return isinstance(node, ast.Name) and node.id in module.constants


def _attribute_names(call: ast.Call, imports: Mapping[str, str]) -> list[ast.expr]:
    """The arguments of ``call`` that name an attribute to look up, [] if it
    looks nothing up. Every argument of operator.attrgetter is a name. An
    argument unpacked with * could hold the name. inspect.getattr_static can
    also take it by keyword, as attr= or unpacked with **; the others take
    it only by position."""
    name = dotted_name(call.func, imports)
    if name == "operator.attrgetter":
        return [*call.args, *(keyword.value for keyword in call.keywords)]
    if name in NAME_ARGUMENT:
        position = NAME_ARGUMENT[name]
    elif isinstance(call.func, ast.Attribute) and call.func.attr in NAME_ARGUMENT_FROM_END:
        position = len(call.args) - NAME_ARGUMENT_FROM_END[call.func.attr]
    else:
        return []
    passed: list[ast.expr] = [arg for arg in call.args if isinstance(arg, ast.Starred)]
    if name in NAME_KEYWORD:
        passed += [kw.value for kw in call.keywords if kw.arg in (None, NAME_KEYWORD[name])]
    return passed or call.args[max(position, 0) : position + 1]


def _finder_as_value(node: ast.AST, context: Context) -> bool:
    """True if ``node`` refers to getattr or another function that looks
    attributes up by name without calling it on the spot: whoever calls it
    later can pass any name."""
    if context.called or not isinstance(node, (ast.Name, ast.Attribute)):
        return False
    if not isinstance(node.ctx, ast.Load):
        return False
    if isinstance(node, ast.Attribute) and node.attr in NAME_ARGUMENT_FROM_END:
        return True
    return dotted_name(node, context.imports) in NAME_FINDERS


def _is_namespace(node: ast.expr, imports: Mapping[str, str]) -> bool:
    """True for vars(...), globals(), locals() or ``x.__dict__``: dicts that
    map names to the values of attributes or variables."""
    if isinstance(node, ast.Call):
        return dotted_name(node.func, imports) in NAMESPACES
    return isinstance(node, ast.Attribute) and node.attr == "__dict__"


def _keys_given(mapping: ast.expr) -> list[ast.expr]:
    """The names that ``mapping`` brings to update() or |=: the keys of a
    dict display (or what ** unpacks there), else the mapping itself."""
    if not isinstance(mapping, ast.Dict):
        return [mapping]
    pairs = zip(mapping.keys, mapping.values, strict=True)
    return [value if key is None else key for key, value in pairs]


def _method_keys(call: ast.Call) -> list[ast.expr]:
    """The names that a method of a namespace dict uses: the key of get,
    pop, setdefault and the like, and the names that update() is given."""
    method = call.func.attr if isinstance(call.func, ast.Attribute) else ""
    if method in NAMESPACE_METHODS:
        return call.args[:1]
    if method != "update":
        return []
    unpacked = [keyword.value for keyword in call.keywords if keyword.arg is None]
    return [*unpacked, *(key for arg in call.args for key in _keys_given(arg))]


def _membership_keys(test: ast.Compare, imports: Mapping[str, str]) -> NamespaceUse | None:
    """The keys that ``key in namespace`` (or ``not in``) looks up."""
    keys = [test.left, *test.comparators[:-1]]
    found = [
        (key, namespace)
        for key, operator, namespace in zip(keys, test.ops, test.comparators, strict=True)
        if isinstance(operator, (ast.In, ast.NotIn)) and _is_namespace(namespace, imports)
    ]
    return ("... in {}", found[0][1], [key for key, _ in found]) if found else None


def _namespace_keys(node: ast.AST, imports: Mapping[str, str]) -> NamespaceUse | None:
    """How ``node`` uses vars(), globals(), locals() or a __dict__ by key,
    if it does: a template for the message, what to show in it, and the
    keys it uses."""
    if isinstance(node, ast.Compare):
        return _membership_keys(node, imports)
    use: tuple[str, ast.expr, ast.expr, list[ast.expr]]
    if isinstance(node, ast.Subscript):
        use = ("{}[...]", node.value, node.value, [node.slice])
    elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.BitOr):
        use = ("{} |= ...", node.target, node.target, _keys_given(node.value))
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        use = ("{}()", node.func.value, node.func, _method_keys(node))
    else:
        return None
    template, namespace, shown, keys = use
    return (template, shown, keys) if _is_namespace(namespace, imports) else None


def check_attribute_access(node: ast.AST, context: Context) -> str | None:
    """JPL9: attributes found by a name computed at runtime."""
    module = context.module
    if isinstance(node, ast.Call):
        names = _attribute_names(node, context.imports)
        if not all(_fixed_name(name, module) for name in names):
            return f"{ast.unparse(node.func)}() with a computed name"
    if _finder_as_value(node, context):
        return f"{ast.unparse(node)} used as a value can take a computed name"
    used = _namespace_keys(node, context.imports)
    if used is None or all(_fixed_name(key, module) for key in used[2]):
        return None
    template, shown, _ = used
    return f"{template.format(ast.unparse(shown))} with a computed name"


# ---------- running the checks ----------


def _walruses(statement: ast.AST) -> list[ast.NamedExpr]:
    """The := expressions in ``statement``'s own expressions (not in the
    statements inside it). Each sets a name where the statement runs, also
    from inside a comprehension, but not from a lambda's body."""
    children = ast.iter_child_nodes(statement)
    return _walruses_in(child for child in children if not isinstance(child, BLOCK_NODES))


def _statement_levels(tree: ast.Module) -> dict[int, str]:
    """The statements that run at module level or in a class body (also
    inside if, try, with or for blocks, and in the body of a class defined
    inside a function), and the := expressions in them, by id: "module" or
    "class"."""
    levels: dict[int, str] = {}
    stack: list[tuple[ast.AST, str]] = [(statement, "module") for statement in tree.body]
    while stack:  # bounded: each statement is visited once
        node, level = stack.pop()
        if level:
            levels[id(node)] = level
            levels.update((id(walrus), level) for walrus in _walruses(node))
        if isinstance(node, ast.ClassDef):
            stack.extend((child, "class") for child in node.body)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stack.extend((child, "") for child in node.body)
        else:
            blocks = [
                child for child in ast.iter_child_nodes(node) if isinstance(child, BLOCK_NODES)
            ]
            stack.extend((child, level) for child in blocks)
    return levels


def _places(tree: ast.Module, module: Module) -> dict[int, Place]:
    """Where each node of the file runs, by id. The parts of a function's
    signature that are not default values are left out."""
    bodies = [(None, tree.body), *((f, f.node.body) for f in module.functions)]
    return {
        id(node): Place(function, shadowed)
        for function, body in bodies
        for node, shadowed in _own_nodes(body)
    }


def check_statements(tree: ast.Module, module: Module) -> list[Violation]:
    levels = _statement_levels(tree)
    places = _places(tree, module)
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    found = []
    for node in ast.walk(tree):
        place = places.get(id(node), AT_MODULE_LEVEL)
        imports = _imports_at(place, module)
        level = levels.get(id(node), "")
        context = Context(module, place, imports, level, id(node) in called)
        checks = (
            ("JPL2", check_loop(node, context)),
            ("JPL6", check_state(node, context)),
            ("JPL8", check_dynamic_code(node, context)),
            ("JPL9", check_attribute_access(node, context)),
        )
        line = _line(node)
        found += [
            Violation(module.path, line, rule, message) for rule, message in checks if message
        ]
    return found


def _check_parsed(source: str | bytes, path: str, is_test: bool) -> list[Violation]:
    try:
        tree = ast.parse(source, filename=path)
    except (SyntaxError, ValueError) as error:
        line = (error.lineno if isinstance(error, SyntaxError) else None) or 1
        return [Violation(path, line, "JPL0", f"cannot be parsed: {error}")]
    module = read_module(tree, path, is_test)
    violations = check_recursion(module)
    violations += check_function_length(module)
    violations += check_statements(tree, module)
    return sorted(violations, key=lambda v: (v.path, v.line, v.rule, v.message))


def check_source(
    source: str | bytes, path: str = "<string>", relative: str | None = None
) -> list[Violation]:
    """Run every check on one file's source code. ``path`` names the file in
    the violations, and ``relative`` (by default ``path``) is its path within
    the target it was found under, which tells whether it is a test file:
    one named test_*.py, or one in a directory named tests. Bytes are decoded
    the way Python decodes a file, so a BOM or an encoding comment works. A
    file that cannot be parsed or checked gives one JPL0 violation, not an
    exception, so that a run still checks and reports every other file."""
    is_test = _is_test_file(PurePath(path if relative is None else relative))
    try:
        return _check_parsed(source, path, is_test)
    except Exception as error:  # any failure, such as a parser that gives up on deep nesting
        return [Violation(path, 1, "JPL0", f"cannot be checked: {type(error).__name__}: {error}")]


def python_files(targets: Sequence[str]) -> list[tuple[Path, PurePath]]:
    """The Python files of ``targets``, each with its path within the target
    it was found under. That path starts with the target directory's own
    name, like tests/test_a.py for the target tests or /repo/tests; for a
    target that is a file, it is the file's name."""
    files: list[tuple[Path, PurePath]] = []
    for target in targets:
        path = Path(target)
        if path.is_dir():
            found = sorted(path.rglob("*.py"))
            files += [(file, PurePath(path.name, file.relative_to(path))) for file in found]
        else:
            files.append((path, PurePath(path.name)))
    return files


def main(argv: Sequence[str] | None = None) -> int:
    targets = list(sys.argv[1:] if argv is None else argv) or ["searchengine"]
    violations: list[Violation] = []
    for path, relative in python_files(targets):
        try:
            source = path.read_bytes()
        except OSError as error:
            violations.append(Violation(str(path), 1, "JPL0", f"cannot be read: {error}"))
            continue
        violations += check_source(source, str(path), str(relative))
    for violation in violations:
        print(violation)
    print(f"JPL check: {len(violations)} violation(s)")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
