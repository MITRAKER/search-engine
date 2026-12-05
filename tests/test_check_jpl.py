"""Tests for the NASA/JPL rule checker in scripts/check_jpl.py.

Each rule gets cases it must catch and cases it must leave alone, because a
checker that cries wolf gets switched off just like one that misses things.
"""

import ast
import sys
import textwrap
from pathlib import Path

import pytest

from scripts import check_jpl

ROOT = Path(__file__).resolve().parent.parent


def found(source: str, path: str = "module.py") -> list[str]:
    """Each violation in ``source`` as "line rule", in order."""
    violations = check_jpl.check_source(textwrap.dedent(source), path)
    return [f"{violation.line} {violation.rule}" for violation in violations]


def rules(source: str, path: str = "module.py") -> list[str]:
    violations = check_jpl.check_source(textwrap.dedent(source), path)
    return [violation.rule for violation in violations]


def messages(source: str, path: str = "module.py") -> list[str]:
    violations = check_jpl.check_source(textwrap.dedent(source), path)
    return [f"{violation.rule} {violation.message}" for violation in violations]


def test_clean_code_passes():
    assert rules("def add(a, b):\n    return a + b\n") == []


def test_a_violation_prints_as_path_line_rule_message():
    violation = check_jpl.Violation("a.py", 3, "JPL1", "f is recursive")
    assert str(violation) == "a.py:3: JPL1 f is recursive"


# ---------- JPL1: recursion ----------


def test_direct_recursion():
    assert messages("def f(n):\n    return f(n - 1)\n") == ["JPL1 f is recursive"]


def test_mutual_recursion():
    source = """
        def ping():
            return pong()

        def pong():
            return ping()
    """
    assert found(source) == ["2 JPL1", "5 JPL1"]


def test_method_recursion_through_self():
    source = """
        class A:
            def walk(self):
                return self.walk()
    """
    assert messages(source) == ["JPL1 A.walk is recursive"]


def test_recursion_through_the_class_name():
    source = """
        class Tree:
            def walk(self, n):
                return 0 if n == 0 else Tree.walk(self, n - 1)

            @staticmethod
            def depth(n):
                return 0 if n == 0 else Tree.depth(n - 1)
    """
    assert messages(source) == ["JPL1 Tree.walk is recursive", "JPL1 Tree.depth is recursive"]


def test_recursion_through_type_of_self():
    source = """
        class Tree:
            def walk(self, n):
                return 0 if n == 0 else type(self).walk(self, n - 1)
    """
    assert messages(source) == ["JPL1 Tree.walk is recursive"]


@pytest.mark.parametrize(
    "call",
    [
        "type(self).size(self)",  # another method
        "type(other).walk(other, n - 1)",  # the class of something else
        "type(self, n).walk(self, n - 1)",  # not type(self)
    ],
)
def test_type_of_self_reaches_only_the_method_it_names(call):
    source = f"""
        class Tree:
            def walk(self, other, n):
                return {call}

            def size(self):
                return 1
    """
    assert rules(source) == []


@pytest.mark.parametrize(
    ("call", "recursive"),
    [
        ("Outer.Inner.depth(n - 1)", ["Outer.Inner.depth"]),
        ("cls.Leaf.depth(n - 1)", ["Outer.Inner.depth", "Outer.Inner.Leaf.depth"]),
    ],
)
def test_recursion_through_a_nested_class_by_its_dotted_name(call, recursive):
    source = f"""
        class Outer:
            class Inner:
                @classmethod
                def depth(cls, n):
                    return 0 if n == 0 else {call}

                class Leaf:
                    @staticmethod
                    def depth(n):
                        return Outer.Inner.depth(n)
    """
    assert messages(source) == [f"JPL1 {name} is recursive" for name in recursive]


def test_recursion_through_the_constructor_of_a_nested_class():
    source = """
        class Outer:
            class Node:
                def __init__(self, depth):
                    self.child = Outer.Node(depth - 1) if depth else None
    """
    assert messages(source) == ["JPL1 Outer.Node.__init__ is recursive"]


@pytest.mark.parametrize(
    "call",
    [
        "Outer.Inner.size(n - 1)",  # another method of the nested class
        "Outer.depth(n - 1)",  # Outer has no method depth
        "Outer.Missing.depth(n - 1)",  # no such nested class
        "outer.Inner.depth(n - 1)",  # an argument that has an attribute Inner
        "Outer.Inner.depth.cache(n - 1)",  # an attribute of the method
    ],
)
def test_a_dotted_name_reaches_only_the_class_it_names(call):
    source = f"""
        class Outer:
            class Inner:
                @staticmethod
                def depth(n, outer=None):
                    return 0 if n == 0 else {call}

                @staticmethod
                def size(n):
                    return n
    """
    assert rules(source) == []


@pytest.mark.parametrize(
    "construct", ["Node(depth - 1)", "type(self)(depth - 1)", "self.make(depth - 1)"]
)
def test_recursion_through_the_constructor(construct):
    source = f"""
        class Node:
            def __init__(self, depth):
                self.child = {construct} if depth else None

            @classmethod
            def make(cls, depth):
                return cls(depth)
    """
    assert "JPL1 Node.__init__ is recursive" in messages(source)


def test_recursion_of_a_nested_function():
    source = """
        def outer(depth):
            def inner(n):
                return 0 if n == 0 else inner(n - 1)

            return inner(depth)
    """
    assert messages(source) == ["JPL1 outer.<locals>.inner is recursive"]


def test_recursion_inside_a_comprehension():
    source = """
        def outer(tree):
            def walk(node):
                return [walk(child) for child in node]

            return walk(tree)
    """
    assert messages(source) == ["JPL1 outer.<locals>.walk is recursive"]


@pytest.mark.parametrize(
    ("block", "also_found"),
    [
        ("if sys.platform == 'win32':", []),
        ("if __name__ == '__main__':", []),
        ("for _ in range(1):", ["4 JPL6"]),  # the loop sets the module-level name _
        ("with open(__file__):", []),
    ],
)
def test_functions_inside_blocks_are_checked(block, also_found):
    source = f"""
        import sys

        {block}
            def countdown(n):
                return countdown(n - 1)
    """
    assert found(source) == [*also_found, "5 JPL1"]


def test_functions_inside_try_and_match_are_checked():
    source = """
        try:
            import tomllib
        except ImportError:
            def fallback(n):
                return fallback(n + 1)

        match tomllib:
            case None:
                def other(n):
                    return other(n + 1)
    """
    assert found(source) == ["5 JPL1", "10 JPL1"]


def test_async_recursion():
    assert rules("async def f():\n    await f()\n") == ["JPL1"]


def test_calling_a_same_named_method_elsewhere_is_not_recursion():
    source = """
        class A:
            def add(self, x):
                return self.items.add(x)
    """
    assert rules(source) == []


def test_a_factory_whose_closure_calls_it_is_not_recursion():
    # The closure runs later, after make_counter has returned.
    source = """
        def make_counter(start):
            def advance():
                return make_counter(start + 1)

            return advance
    """
    assert rules(source) == []


def test_a_local_function_shadows_a_module_level_one():
    source = """
        def build():
            def step():
                return 1

            return step()  # the local step, not the module-level one

        def step():
            return build()
    """
    assert rules(source) == []


@pytest.mark.parametrize(
    "binding",
    [
        "def g(f): return f()",  # a parameter
        "def g(): f = len; return f([])",  # a variable
        "def g():\n    import f\n    return f()",  # an import
        "def g():\n    try: pass\n    except E as f: return f()",  # a caught exception
    ],
)
def test_a_local_name_shadows_a_function(binding):
    source = f"def f():\n    return g(len)\n{binding}\n"
    assert rules(source) == []


def test_a_default_value_runs_when_the_function_is_defined():
    source = """
        def outer(n):
            def inner(x=outer(n - 1)):
                return x

            return inner
    """
    assert messages(source) == ["JPL1 outer is recursive"]


def test_a_class_body_runs_when_the_class_is_defined():
    source = """
        def build(n):
            class Local:
                value = build(n - 1)

            return Local
    """
    assert messages(source) == ["JPL1 build is recursive"]


def test_a_call_in_a_lambda_counts_for_the_function_holding_it():
    source = "def f(xs):\n    return sorted(xs, key=lambda x: f(x))\n"
    assert rules(source) == ["JPL1"]


def test_a_comprehension_variable_is_not_a_local_of_the_function():
    source = """
        def node(tree):
            names = [node.name for node in tree.children]
            return node(tree.left) if names else 0
    """
    assert messages(source) == ["JPL1 node is recursive"]


@pytest.mark.parametrize(
    "use",
    [
        "[run() for run in tasks]",
        "{run(): 1 for run in tasks}",
        "[task for task in tasks for run in task if run()]",
        "list(map(lambda run: run(), tasks))",
        "[(lambda run: run())(task) for task in tasks]",
    ],
)
def test_a_lambda_parameter_or_comprehension_variable_hides_a_function(use):
    source = f"""
        def run(task):
            return schedule([task])

        def schedule(tasks):
            return {use}
    """
    assert rules(source) == []


@pytest.mark.parametrize(
    "use",
    [
        "[run(task) for task in tasks]",
        "list(map(lambda task: run(task), tasks))",
        "[run for run in run(tasks)]",  # the first iterable runs outside
        "(lambda run=run(tasks): run)()",  # so do default values
    ],
)
def test_a_function_is_still_found_inside_lambdas_and_comprehensions(use):
    source = f"""
        def run(task):
            return schedule([task])

        def schedule(tasks):
            return {use}
    """
    assert messages(source) == ["JPL1 run is recursive", "JPL1 schedule is recursive"]


def test_a_walrus_in_a_comprehension_binds_in_the_function():
    source = """
        def node(tree):
            if any((node := child) for child in tree):
                return node()
            return 0
    """
    assert rules(source) == []


@pytest.mark.parametrize(
    "binding",
    [
        "first = lambda: (node := tree[0])",  # := in a lambda sets a name of the lambda
        "class Visitor:\n        node = 1",  # a class body sets names of the class
        "class Visitor:\n        def node(self):\n            return 1",
        "class Visitor:\n        from tools import node",
    ],
)
def test_names_set_in_a_lambda_or_a_class_body_do_not_hide_a_function(binding):
    source = f"def node(tree):\n    {binding}\n    return node(tree[1:])\n"
    assert messages(source) == ["JPL1 node is recursive"]


def test_inside_a_lambda_a_name_its_walrus_sets_hides_a_function():
    source = """
        def run(task):
            return schedule([task])

        def schedule(tasks):
            return list(map(lambda task: (run := task.run) and run(), tasks))
    """
    assert rules(source) == []


def test_a_function_defined_twice_keeps_the_calls_of_both():
    source = """
        if FLAG:
            def f():
                return g()
        else:
            def f():
                return 1

        def g():
            return f()
    """
    assert found(source) == ["3 JPL1", "6 JPL1", "9 JPL1"]


def test_calls_through_objects_are_left_to_review():
    source = """
        def visit(node, n):
            return node.accept(n)

        class Node:
            def accept(self, n):
                return visit(self, n - 1)
    """
    assert rules(source) == []


@pytest.mark.parametrize(
    "source",
    [
        # step is the wrapper, which calls record, which calls step.
        (
            "def traced(fn):\n    def wrapper(n):\n        record(n)\n        return fn(n)\n"
            "    return wrapper\ndef record(n):\n    return step(n - 1)\n"
            "@traced\ndef step(n):\n    return n\n"
        ),
        # self.step is walk.
        "class Walker:\n    def walk(self, n):\n        return self.step(n - 1)\n    step = walk\n",
    ],
)
def test_calls_through_decorators_and_method_aliases_are_left_to_review(source):
    # The checker's docstring and the coding standard list both as left to review.
    assert rules(source) == []


# ---------- JPL2: unbounded loops ----------


@pytest.mark.parametrize("test", ["True", "1", "'yes'", "not False", "not 0", "not None"])
def test_while_a_true_constant(test):
    assert messages(f"def f():\n    while {test}:\n        pass\n") == [
        f"JPL2 loop has no upper bound (while {test})"
    ]


@pytest.mark.parametrize("test", ["xs", "not done", "False", "0", "not True"])
def test_while_with_a_real_condition_is_fine(test):
    assert rules(f"def f(xs, done):\n    while {test}:\n        xs.pop()\n") == []


@pytest.mark.parametrize(
    ("imports", "iterable", "name"),
    [
        ("import itertools", "itertools.count()", "itertools.count"),
        ("import itertools as it", "it.count(5)", "itertools.count"),
        ("from itertools import cycle", "cycle(xs)", "itertools.cycle"),
        ("import itertools", "itertools.repeat(0)", "itertools.repeat"),
        ("import itertools", "itertools.repeat(0, *n)", None),
        ("", "iter(int, 1)", "iter(function, sentinel)"),
    ],
)
def test_loops_over_endless_iterators(imports, iterable, name):
    source = f"{imports}\ndef f(xs, n):\n    for _ in {iterable}:\n        pass\n"
    expected = [f"JPL2 loop has no upper bound (for over {name})"] if name else []
    assert messages(source) == expected


@pytest.mark.parametrize(
    "iterable", ["itertools.repeat(0, 3)", "itertools.repeat(0, times=3)", "iter(xs)", "xs"]
)
def test_loops_over_bounded_iterators_are_fine(iterable):
    assert rules(f"import itertools\ndef f(xs):\n    for _ in {iterable}:\n        pass\n") == []


@pytest.mark.parametrize(
    ("iterable", "name"),
    [
        ("enumerate(itertools.cycle(xs))", "itertools.cycle"),
        ("zip(itertools.count(), itertools.count(1))", "itertools.count"),
        ("map(str, itertools.count())", "itertools.count"),
        ("map(pow, itertools.count(), itertools.repeat(2))", "itertools.count"),
        ("filter(None, itertools.repeat(0))", "itertools.repeat"),
        ("itertools.islice(itertools.count(), None)", "itertools.count"),
        ("itertools.islice(itertools.cycle(xs), 2, None)", "itertools.cycle"),
        ("enumerate(zip(iter(int, 1), itertools.count()))", "iter(function, sentinel)"),
    ],
)
def test_loops_over_endless_iterators_inside_others(iterable, name):
    source = f"import itertools\ndef f(xs):\n    for _ in {iterable}:\n        pass\n"
    assert messages(source) == [f"JPL2 loop has no upper bound (for over {name})"]


@pytest.mark.parametrize(
    "iterable",
    [
        "enumerate(xs)",
        "filter(None, xs)",
        "zip(itertools.count(), xs)",  # zip stops with the shortest
        "map(pow, xs, itertools.repeat(2))",  # so does map
        "itertools.islice(itertools.count(), 10)",
        "itertools.islice(itertools.count(), 0, n)",
        "zip(*streams)",  # what * unpacks cannot be seen
        "zip()",
        "sorted(itertools.islice(itertools.count(), 3))",
    ],
)
def test_loops_over_iterators_that_stop_are_fine(iterable):
    source = f"import itertools\ndef f(xs, n, streams):\n    for _ in {iterable}:\n        pass\n"
    assert rules(source) == []


def test_comprehensions_and_async_loops_are_checked():
    source = """
        import itertools

        async def first_big(stream):
            async for _ in itertools.count():
                pass
            return next(n for n in itertools.count() if n > 5)
    """
    assert found(source) == ["5 JPL2", "7 JPL2"]


# ---------- JPL4: function length ----------


def test_long_function():
    body = "".join(f"    x{i} = {i}\n" for i in range(60))
    assert messages(f"def f():\n{body}") == ["JPL4 f is 61 lines long (max 60)"]


def test_a_function_of_exactly_60_lines_is_fine():
    body = "".join(f"    x{i} = {i}\n" for i in range(59))
    assert rules(f"def f():\n{body}") == []


def test_long_functions_inside_blocks_and_classes_are_checked():
    body = "".join(f"            x{i} = {i}\n" for i in range(60))
    source = f"try:\n    pass\nexcept ImportError:\n    class A:\n        def f(self):\n{body}"
    assert messages(source) == ["JPL4 A.f is 61 lines long (max 60)"]


# ---------- JPL6: shared state ----------


def test_global_and_nonlocal():
    source = """
        X: Final = 1

        def f():
            global X
            def g():
                nonlocal y
    """
    assert messages(source) == [
        "JPL6 global/nonlocal state is not allowed",
        "JPL6 global/nonlocal state is not allowed",
    ]


def test_globals_is_shared_state():
    assert messages("def f():\n    return globals()\n") == [
        "JPL6 module state through globals() is not allowed"
    ]


@pytest.mark.parametrize(
    "change",
    [
        "sys.modules['x'] = None",
        "sys.modules[__name__].COUNT = 2",
        "del sys.modules['x']",
        "sys.modules.pop('x')",
        "sys.modules.update({})",
        "modules['x'] = None",
        "sys.path.insert(0, 'src')",
        "sys.path.append('src')",
        "sys.path[0] = 'src'",
    ],
)
def test_changing_sys_modules_or_sys_path(change):
    source = f"import sys\nfrom sys import modules\ndef f():\n    {change}\n"
    assert any(message.startswith("JPL6 changing sys.") for message in messages(source))


@pytest.mark.parametrize(
    "read", ["'x' in sys.modules", "sys.modules.get('x')", "sys.path[0]", "list(sys.path)"]
)
def test_reading_sys_modules_or_sys_path_is_fine(read):
    assert rules(f"import sys\ndef f():\n    return {read}\n") == []


@pytest.mark.parametrize(
    ("statement", "names"),
    [
        ("counter = 0", "counter"),
        ("X: int = 1", "X"),
        ("x, (y, z) = 1, (2, 3)", "x, y, z"),
        ("X: Final = 1\nX += 1", "X"),
        ("if A:\n    LIMIT = 1", "LIMIT"),
        ("try:\n    import tomllib\nexcept ImportError:\n    tomllib = None", "tomllib"),
        ("if __name__ == '__main__':\n    args = parse()", "args"),
        ("__counter = 0", "__counter"),  # not a dunder: no underscores at the end
    ],
)
def test_module_level_names_must_be_final(statement, names):
    assert messages(statement) == [f"JPL6 module-level name {names} is not marked Final"]


@pytest.mark.parametrize(
    ("statement", "names", "how"),
    [
        ("for counter in range(3):\n    pass", "counter", "a for loop"),
        ("for key, (a, b) in ITEMS:\n    pass", "key, a, b", "a for loop"),
        ("with open(PATH) as handle:\n    pass", "handle", "a with statement"),
        ("with A() as a, B() as (b, c):\n    pass", "a, b, c", "a with statement"),
        ("if (size := measure()) > 3:\n    pass", "size", ":="),
        ("print([last := n for n in range(3)])", "last", ":="),  # sets a module name
        ("F: Final = lambda x=(size := 3): x", "size", ":="),  # defaults run here
        ("try:\n    pass\nexcept ValueError as error:\n    pass", "error", "an except clause"),
        ("match VALUE:\n    case [first, *rest]:\n        pass", "first, rest", "a match pattern"),
        ("match VALUE:\n    case {'a': 1, **others}:\n        pass", "others", "a match pattern"),
        ("match VALUE:\n    case Point() as point:\n        pass", "point", "a match pattern"),
    ],
)
def test_module_level_names_that_cannot_be_marked_final(statement, names, how):
    assert messages(statement) == [
        f"JPL6 module-level name {names} is set by {how} and cannot be marked Final"
    ]


@pytest.mark.parametrize(
    "statement",
    [
        "def f(items):\n    for item in items:\n        pass",
        "def f(path):\n    with open(path) as handle:\n        return handle.read()",
        "def f():\n    try:\n        pass\n    except ValueError as error:\n        return error",
        "def f(n):\n    return (m := n)",
        "F: Final = lambda: (size := 3)",  # sets a name of the lambda
        "LAST: Final = [n for n in range(3)][-1]",  # n belongs to the comprehension
        "class A:\n    for size in range(3):\n        pass",  # a class attribute
        "for __dunder__ in range(3):\n    pass",
        "for SLOT.x in range(3):\n    pass",  # sets an attribute, not a name
        "with open(PATH):\n    pass",
        "try:\n    pass\nexcept ValueError:\n    pass",
        "match VALUE:\n    case 1 | 2:\n        pass",
        "match VALUE:\n    case _:\n        pass",
        "import json\nfrom os import path",
    ],
)
def test_module_level_code_that_sets_no_unmarked_name_is_fine(statement):
    assert rules(statement) == []


def test_a_match_pattern_is_reported_on_its_own_line():
    source = "match VALUE:\n    case 1:\n        pass\n    case [first]:\n        pass\n"
    assert found(source) == ["4 JPL6"]


def test_a_walrus_sets_a_name_and_keeps_its_value():
    assert messages("SIZES: Final = (cache := [])\n") == [
        (
            "JPL6 a mutable container at module level is shared state"
            " (use a tuple, frozenset or MappingProxyType)"
        ),
        "JPL6 module-level name cache is set by := and cannot be marked Final",
    ]
    assert messages("class A:\n    if (cache := []):\n        pass\n") == [
        (
            "JPL6 a mutable container at class level is shared state"
            " (use a tuple, frozenset or MappingProxyType)"
        )
    ]


@pytest.mark.parametrize(
    "statement",
    [
        "LIMIT: Final = 10",
        "LIMIT: Final[int] = 10",
        "LIMIT: typing.Final = 10",
        "Ranker: TypeAlias = Literal['bm25', 'tfidf']",
        "__all__ = ('a', 'b')",
        "__version__ = '1.0'",
        "LIMIT: Final[int]",  # a declaration, not an assignment
        "def f():\n    x = []\n    return x",  # not module level
        "obj.attribute = 1",  # sets no name
    ],
)
def test_marked_names_and_other_statements_are_fine(statement):
    assert rules(statement) == []


@pytest.mark.parametrize(
    "statement",
    [
        "from typing import TypeVar\nT = TypeVar('T')",
        "import typing\nT = typing.TypeVar('T', bound=int)",
        "import typing as t\nP = t.ParamSpec('P')",
        "from typing import TypeVarTuple\nTs = TypeVarTuple('Ts')",
        "from typing import NewType\nDocId = NewType('DocId', str)",
        "from typing_extensions import TypeVar\nT = TypeVar('T')",
        "import typing_extensions\nDocId = typing_extensions.NewType('DocId', str)",
    ],
)
def test_type_variables_and_new_types_need_no_final_mark(statement):
    # mypy rejects T: Final = TypeVar("T") and DocId: Final = NewType(...).
    assert rules(statement) == []


@pytest.mark.parametrize(
    "statement",
    [
        "T = TypeVar('T')",  # not imported, so not typing's
        "from mylib import NewType\nT = NewType('T', str)",
        "def TypeVar(name):\n    return name\nT = TypeVar('T')",
        "from typing import TypeVar\nT: object = TypeVar('T')",  # annotated
        "import typing\nT = typing.cast(int, 1)",
    ],
)
def test_other_calls_still_need_a_final_mark(statement):
    assert messages(statement) == ["JPL6 module-level name T is not marked Final"]


@pytest.mark.parametrize(
    "value",
    [
        "{}",
        "[]",
        "{1}",
        "[x for x in range(3)]",
        "{x: x for x in range(3)}",
        "{x for x in range(3)}",
        "set()",
        "dict(a=1)",
        "bytearray(3)",
        "collections.defaultdict(list)",
        "deque()",
        "(1, [2])",
        "((1, 2), {3: 4})",
        "tuple([1, [2]])",
        "tuple([x] for x in range(3))",
        "MappingProxyType({'a': [1]})",
        "MappingProxyType({k: [k] for k in 'ab'})",
        "frozenset() if A else []",
        # A freezer copies what it is given, but not what that holds.
        "MappingProxyType(dict(cache=[]))",
        "MappingProxyType(dict([('cache', [])]))",
        "MappingProxyType(dict(**{'cache': []}))",
        "MappingProxyType(collections.OrderedDict(a=set()))",
        "tuple(list([[1], [2]]))",
        "tuple(tuple([[1]]))",
        "tuple([[1]] if A else [])",
    ],
)
def test_mutable_containers_at_module_level(value):
    source = f"""
        import collections
        from collections import deque
        from types import MappingProxyType

        X: Final = {value}
    """
    assert messages(source) == [
        (
            "JPL6 a mutable container at module level is shared state"
            " (use a tuple, frozenset or MappingProxyType)"
        )
    ]


@pytest.mark.parametrize(
    "value",
    [
        "(1, 2)",
        "((1, 2), ('a',))",
        "frozenset({'a', 'b'})",
        "frozenset(['a', 'b'])",
        "tuple([1, 2])",
        "tuple(x for x in range(3))",
        "MappingProxyType({'a': 1})",
        "MappingProxyType({k: len(k) for k in ['a', 'b']})",
        "types.MappingProxyType({'a': (1, 2)})",
        "MappingProxyType(dict(a=1, b=(2, 3)))",
        "MappingProxyType(dict(zip('ab', 'cd')))",
        "tuple(list(range(3)))",
        "frozenset(set('abc'))",
        "tuple([1] if A else [])",
        "re.compile('a|b')",
        "'|'.join(['a', 'b'])",  # the list is not kept
        "A | B",
        "lambda: []",  # a new list on each call
    ],
)
def test_frozen_values_at_module_level_are_fine(value):
    source = f"import re, types\nfrom types import MappingProxyType\nX: Final = {value}\n"
    assert rules(source) == []


def test_mutable_containers_at_class_level():
    source = """
        class A:
            items = []
            names = ("a", "b")
            limit = 3
            if FLAG:
                table = {}

            def method(self):
                cache = {}
                return cache
    """
    assert found(source) == ["3 JPL6", "7 JPL6"]


@pytest.mark.parametrize(
    "where",
    [
        "def make():\n    class Registry:\n        items = []\n    return Registry\n",
        "class A:\n    def make(self):\n        class Registry:\n            items = []\n",
        (
            "def make():\n    def inner():\n        class Registry:\n            if FLAG:\n"
            "                items = []\n    return inner\n"
        ),
    ],
)
def test_classes_defined_inside_functions_are_checked_too(where):
    assert messages(where) == [
        (
            "JPL6 a mutable container at class level is shared state"
            " (use a tuple, frozenset or MappingProxyType)"
        )
    ]


@pytest.mark.parametrize(
    ("change", "shown"),
    [
        ("Doc.count += 1", "Doc.count"),
        ("Doc.cache = {}", "Doc.cache"),
        ("del Doc.cache", "Doc.cache"),
        ("type(self).count = 0", "type(self).count"),
        ("Doc.Page.size = 1", "Doc.Page.size"),
        ("setattr(Doc, 'count', 1)", "setattr(Doc, 'count', 1)"),
        ("delattr(type(self), 'count')", "delattr(type(self), 'count')"),
    ],
)
def test_a_function_may_not_change_class_level_state(change, shown):
    source = f"""
        class Doc:
            count = 0

            class Page:
                size = 0

            def update(self):
                {change}
    """
    assert messages(source) == [f"JPL6 changing class-level state is not allowed: {shown}"]


@pytest.mark.parametrize(
    "source",
    [
        "class Doc:\n    @classmethod\n    def reset(cls):\n        cls.count = 0\n",
        "class Doc:\n    pass\ndef reset():\n    Doc.count = 0\n",
        "def make():\n    class Doc:\n        pass\n    Doc.count = 0\n    return Doc\n",
        "class Doc:\n    def update(self):\n        def bump():\n            Doc.count += 1\n",
    ],
)
def test_class_level_state_is_found_through_cls_and_from_any_function(source):
    assert rules(source) == ["JPL6"]


@pytest.mark.parametrize(
    "change",
    [
        "self.count = 1",  # the instance, not the class
        "other.count = 1",  # something passed in
        "kind.count = 1",  # a variable, even one that may hold a class
        "type(other).count = 1",  # the class of something passed in
        "self.Page.size",  # read, not changed
        "Doc.count",
        "setattr(self, 'count', 1)",
    ],
)
def test_changing_instances_and_reading_classes_is_fine(change):
    source = f"""
        class Doc:
            count = 0

            class Page:
                size = 0

            def update(self, other):
                kind = Doc
                {change}
    """
    assert rules(source) == []


def test_test_files_may_keep_tables_of_cases():
    source = (
        "CASES = [1, 2]\nclass TestA:\n    seen = []\n"
        "def test_b():\n    class Fake:\n        calls = []\n"
    )
    assert rules(source, "tests/test_a.py") == []
    assert rules(source, "test_a.py") == []
    assert rules(source, "src/a.py") == ["JPL6", "JPL6", "JPL6"]


def test_a_test_file_is_told_by_its_path_inside_the_target(tmp_path, capsys):
    package = tmp_path / "tests" / "proj" / "searchengine"
    package.mkdir(parents=True)
    (package / "engine.py").write_text("CACHE = {}\n")
    # A directory named tests above the target does not make a test file,
    assert check_jpl.main([str(package)]) == 1
    expected = f"{package / 'engine.py'}:1: JPL6 module-level name CACHE is not marked Final"
    assert expected in capsys.readouterr().out
    # but the target directory's own name counts.
    assert check_jpl.main([str(tmp_path / "tests")]) == 0


def test_files_are_found_with_their_path_inside_the_target(tmp_path, monkeypatch):
    (tmp_path / "tests" / "unit").mkdir(parents=True)
    (tmp_path / "tests" / "unit" / "test_a.py").write_text("")
    (tmp_path / "b.py").write_text("")
    monkeypatch.chdir(tmp_path)
    test_a = Path("tests", "unit", "test_a.py")
    assert check_jpl.python_files([".", "b.py", str(tmp_path / "tests")]) == [
        (Path("b.py"), Path("b.py")),
        (test_a, test_a),
        (Path("b.py"), Path("b.py")),
        (tmp_path / test_a, test_a),
    ]


def test_check_source_tells_a_test_file_by_the_path_inside_the_target():
    source = "CACHE = {}\n"
    assert check_jpl.check_source(source, "tests/a.py") == []  # the path itself by default
    found_in = check_jpl.check_source(source, "/work/tests/proj/a.py", "proj/a.py")
    assert [violation.rule for violation in found_in] == ["JPL6"]
    assert check_jpl.check_source(source, "/work/proj/a.py", "tests/proj/a.py") == []


def test_test_files_may_loop_over_their_cases_at_module_level():
    source = "for case in CASES:\n    pass\n"
    assert rules(source, "tests/test_a.py") == []
    assert rules(source, "src/a.py") == ["JPL6"]


def test_test_files_are_still_checked_for_other_shared_state():
    source = "import sys\nsys.modules['x'] = None\ndef f():\n    global X\n"
    assert rules(source, "tests/test_a.py") == ["JPL6", "JPL6"]
    source = "class Fake:\n    calls = 0\ndef test_a():\n    Fake.calls += 1\n"
    assert rules(source, "tests/test_a.py") == ["JPL6"]


# ---------- JPL8: dynamic code and monkey-patching ----------


@pytest.mark.parametrize(
    "use",
    [
        "eval('1 + 1')",
        "exec('x = 1')",
        "compile('1', 'f', 'eval')",
        "__import__('os')",
        "run = eval",
        "builtins.eval('1')",
        "builtins_eval('1')",
        "__builtins__.exec('1')",
    ],
)
def test_dynamic_code(use):
    source = f"import builtins\nfrom builtins import eval as builtins_eval\ndef f():\n    {use}\n"
    assert rules(source) == ["JPL8"]


@pytest.mark.parametrize(
    ("call", "how"),
    [
        ("importlib.import_module(name)", "importlib.import_module()"),
        ("import_module(name)", "importlib.import_module()"),
        ("importlib.__import__(name)", "importlib.__import__()"),
        ("runpy.run_path(name)", "runpy.run_path()"),
        ("runpy.run_module(name)", "runpy.run_module()"),
        ("spec.loader.exec_module(module)", "exec_module()"),
        ("loader.load_module(name)", "load_module()"),
        ("getattr(builtins, 'eval', None)", "getattr(..., 'eval')"),
        ("getattr(importlib, 'import_module')", "getattr(..., 'import_module')"),
        ("getattr(__builtins__, 'exec')", "getattr(..., 'exec')"),
        ("getattr(spec.loader, 'exec_module')", "getattr(..., 'exec_module')"),
    ],
)
def test_code_loaded_at_runtime(call, how):
    source = f"""
        import builtins
        import importlib
        import runpy
        from importlib import import_module

        def f(name, spec, module, loader):
            return {call}
    """
    assert messages(source) == [f"JPL8 code loaded at runtime via {how}"]


@pytest.mark.parametrize(
    ("use", "how"),
    [
        ("list(map(importlib.import_module, names))", "importlib.import_module"),
        ("list(map(import_module, names))", "importlib.import_module"),
        ("loader = importlib.import_module", "importlib.import_module"),
        ("functools.partial(runpy.run_path, name)()", "runpy.run_path"),
        ("RUNNERS = (runpy.run_module,)", "runpy.run_module"),
        ("run = spec.loader.exec_module", "exec_module"),
    ],
)
def test_a_code_loader_used_as_a_value_loads_code_at_runtime(use, how):
    source = f"""
        import functools
        import importlib
        import runpy
        from importlib import import_module

        def f(name, names, spec):
            {use}
    """
    assert messages(source) == [f"JPL8 code loaded at runtime via {how}"]


@pytest.mark.parametrize(
    "use",
    ["importlib.util.find_spec(name)", "spec.loader", "importlib.metadata.version(name)"],
)
def test_other_parts_of_importlib_load_no_code(use):
    source = f"import importlib\ndef f(name, spec):\n    return {use}\n"
    assert rules(source) == []


@pytest.mark.parametrize(
    "use", ["re.compile('a')", "ast.literal_eval('1')", "getattr(obj, 'compile', None)"]
)
def test_lookalikes_are_not_dynamic_code(use):
    assert rules(f"import ast, re\ndef f(obj):\n    return {use}\n") == []


@pytest.mark.parametrize(
    ("patch", "shown"),
    [
        ("json.loads = fake", "json.loads"),
        ("json.decoder.scanstring = fake", "json.decoder.scanstring"),
        ("del json.loads", "json.loads"),
        ("setattr(json, 'loads', fake)", "setattr(json, 'loads', fake)"),
        ("delattr(json.decoder, 'x')", "delattr(json.decoder, 'x')"),
        ("Path.home = fake", "Path.home"),
        ("scoring.K1 = 2.0", "scoring.K1"),
        ("bm25.__defaults__ = (1,)", "bm25.__defaults__"),
    ],
)
def test_monkey_patching(patch, shown):
    source = f"""
        import json
        from pathlib import Path
        from . import scoring
        from .scoring import bm25

        def f(fake):
            {patch}
    """
    assert messages(source) == [f"JPL8 monkey-patching: {shown}"]


@pytest.mark.parametrize(
    "change",
    [
        "self.x = 1",
        "obj.x = 1",
        "setattr(obj, 'x', 1)",
        "monkeypatch.setattr(json, 'loads', len)",  # pytest undoes it
    ],
)
def test_setting_attributes_of_local_objects_is_fine(change):
    assert rules(f"import json\ndef f(self, obj, monkeypatch):\n    {change}\n") == []


@pytest.mark.parametrize(
    "source",
    [
        # An import inside one function is not seen in another.
        (
            "def load(text):\n    import json\n    return json.loads(text)\n"
            "def style(json):\n    json.indent = 2\n"
        ),
        # A parameter hides a module-level import of the same name,
        "from . import config\ndef apply(config):\n    config.verbose = True\n",
        # and so do a local variable,
        "import json\ndef f(make):\n    json = make()\n    json.indent = 2\n",
        # a comprehension's variable
        "import json\ndef f(items):\n    return [setattr(json, 'x', 1) for json in items]\n",
        # and a lambda's parameter.
        "import json\nRESET: Final = lambda json: setattr(json, 'x', 1)\n",
        # Inside a lambda, a name its := sets is the lambda's own.
        "import json\ndef f(make):\n    return lambda: ((json := make()), setattr(json, 'x', 1))\n",
    ],
)
def test_a_name_is_imported_only_where_python_finds_the_import(source):
    assert rules(source) == []


@pytest.mark.parametrize(
    "source",
    [
        "def f(fake):\n    import json\n    json.loads = fake\n",
        "import json\ndef f(fake):\n    def g():\n        json.loads = fake\n    return g\n",
        "def f(fake):\n    import json\n    def g():\n        json.loads = fake\n    return g\n",
        "import json\nclass A:\n    def m(self, fake):\n        json.loads = fake\n",
        "import json\ndef f(xs, fake):\n    return [setattr(json, 'loads', fake) for x in xs]\n",
        "import json\ndef f(json_module):\n    json.loads = json_module.loads\n",
        # A := in a lambda, or a class body, sets a name of the lambda or the class.
        "import json\ndef f(fake):\n    g = lambda: (json := fake)\n    json.loads = fake\n",
        "import json\ndef f(fake):\n    class A:\n        json = fake\n    json.loads = fake\n",
    ],
)
def test_an_import_is_found_in_the_function_and_the_functions_inside_it(source):
    assert rules(source) == ["JPL8"]


def test_every_check_looks_imports_up_the_same_way():
    source = """
        def first():
            import itertools as it
            for _ in it.count():
                pass

        def second(it):
            for _ in it.count():
                pass
    """
    assert found(source) == ["4 JPL2"]


# ---------- JPL9: attributes by computed names ----------


@pytest.mark.parametrize(
    "lookup",
    [
        "getattr(obj, name)",
        "getattr(obj, name, None)",
        "setattr(obj, name, 1)",
        "delattr(obj, name)",
        "hasattr(obj, name)",
        "getattr(obj, f'get_{name}')",
        "getattr(obj, NAME)",  # NAME is not Final
        "builtins.getattr(obj, name)",
        "getattr(*pair)",
        "getattr(obj, *names)",
        "inspect.getattr_static(obj, name)",
        "operator.attrgetter('a', name)",
        "operator.methodcaller(name)",
        "object.__getattribute__(obj, name)",
        "obj.__getattribute__(name)",
        "super().__getattr__(name)",
        "object.__setattr__(obj, name, 1)",
        "obj.__setattr__(name, 'value')",
        "obj.__delattr__(name)",
        "vars(obj)[name]",
        "obj.__dict__[name]",
        "locals()[name]",
        "inspect.getattr_static(obj, attr=name)",
        "inspect.getattr_static(obj, **pair)",
        "operator.attrgetter(*names)",
    ],
)
def test_attributes_by_computed_name(lookup):
    source = f"""
        import builtins, inspect, operator

        NAME = "x"

        def f(obj, name, names, pair):
            return {lookup}
    """
    assert "JPL9" in rules(source)


@pytest.mark.parametrize(
    "lookup",
    [
        "getattr(obj, 'x', None)",
        "getattr(obj, NAME, None)",  # NAME is a Final string
        "setattr(obj, NAME, 1)",
        "operator.attrgetter('a', 'b.c')",
        "operator.methodcaller('split', sep)",  # sep is an argument, not a name
        "object.__setattr__(obj, 'x', value)",
        "obj.__getattribute__('x')",
        "vars(obj)['x']",
        "obj.__dict__['x']",
        "table[name]",
        "obj.items[name]",
        "vars(obj).get('x')",
        "obj.__dict__.get(NAME, None)",
        "'x' in vars(obj)",
        "NAME not in obj.__dict__",
        "obj.__dict__.pop('x', None)",
        "obj.__dict__.update(x=1, y=value)",
        "obj.__dict__.update({'x': 1, NAME: value})",
        "vars(obj).items()",  # no name
        "obj.__dict__.copy()",
        "name in table",  # not a dict of attributes
        "table.get(name)",
        "obj.items.update(table)",
        "inspect.getattr_static(obj, attr='x')",
        "inspect.getattr_static(obj, 'x', default=value)",
        "operator.methodcaller('format', **table)",  # keywords for the method, not a name
        "sorted(table, key=operator.attrgetter('x'))",
    ],
)
def test_attributes_by_fixed_name_are_fine(lookup):
    source = f"""
        import inspect, operator

        NAME: Final = "x"

        def f(obj, name, table, sep, value):
            return {lookup}
    """
    assert rules(source) == []


@pytest.mark.parametrize(
    ("use", "shown"),
    [
        ("functools.reduce(getattr, name.split('.'), obj)", "getattr"),
        ("lookup = getattr", "getattr"),
        ("list(map(hasattr, objs, names))", "hasattr"),
        ("functools.partial(builtins.setattr, obj)", "builtins.setattr"),
        ("functools.partial(inspect.getattr_static, obj)", "inspect.getattr_static"),
        ("sorted(objs, key=operator.attrgetter)", "operator.attrgetter"),
        ("list(map(operator.methodcaller, names))", "operator.methodcaller"),
        ("list(map(obj.__getattribute__, names))", "obj.__getattribute__"),
        ("functools.partial(object.__setattr__, obj)", "object.__setattr__"),
    ],
)
def test_a_function_that_finds_attributes_by_name_used_as_a_value(use, shown):
    source = f"""
        import builtins, functools, inspect, operator

        def f(obj, objs, name, names):
            {use}
    """
    assert messages(source) == [f"JPL9 {shown} used as a value can take a computed name"]


@pytest.mark.parametrize(
    ("lookup", "shown"),
    [
        ("vars(obj).get(name)", "vars(obj).get()"),
        ("obj.__dict__.get(name, None)", "obj.__dict__.get()"),
        ("locals().get(name)", "locals().get()"),
        ("obj.__dict__.pop(name)", "obj.__dict__.pop()"),
        ("vars(obj).setdefault(name, 1)", "vars(obj).setdefault()"),
        ("vars(obj).__getitem__(name)", "vars(obj).__getitem__()"),
        ("obj.__dict__.__contains__(name)", "obj.__dict__.__contains__()"),
        ("obj.__dict__.__setitem__(name, 1)", "obj.__dict__.__setitem__()"),
        ("obj.__dict__.__delitem__(name)", "obj.__dict__.__delitem__()"),
        ("vars(obj).get(*names)", "vars(obj).get()"),
        ("name in vars(obj)", "... in vars(obj)"),
        ("name not in obj.__dict__", "... in obj.__dict__"),
        ("'x' in vars(obj) is not name in vars(obj)", "... in vars(obj)"),
        ("obj.__dict__.update(options)", "obj.__dict__.update()"),
        ("obj.__dict__.update(**options)", "obj.__dict__.update()"),
        ("obj.__dict__.update({name: 1})", "obj.__dict__.update()"),
        ("obj.__dict__.update({'x': 1, **options})", "obj.__dict__.update()"),
        ("obj.__dict__.update(options, x=1)", "obj.__dict__.update()"),
    ],
)
def test_attribute_dicts_used_by_computed_name(lookup, shown):
    source = f"def f(obj, name, names, options):\n    return {lookup}\n"
    assert messages(source) == [f"JPL9 {shown} with a computed name"]


def test_merging_computed_names_into_a_dict_of_attributes():
    source = """
        def f(obj, options):
            obj.__dict__ |= options
            obj.__dict__ |= {"x": 1}
            obj.items |= options
    """
    assert found(source) == ["3 JPL9"]
    assert messages(source) == ["JPL9 obj.__dict__ |= ... with a computed name"]


def test_globals_lookup_is_shared_state_and_a_computed_name():
    assert rules("def f(name):\n    return globals()[name]()\n") == ["JPL6", "JPL9"]


# ---------- reading files ----------


def test_a_syntax_error_is_reported_not_raised():
    assert messages("def f(:\n")[0].startswith("JPL0 cannot be parsed")
    assert found("x = 1\ny = (\n") == ["2 JPL0"]


def test_a_null_byte_is_reported_not_raised():
    assert rules("x = 1\0\n") == ["JPL0"]


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("type(self)", True),
        ("type(other)", False),
        ("type(self, bases)", False),
        ("type(*self)", False),
        ("type(object=self)", False),
        ("kind(self)", False),
        ("type", False),
        ("self", False),
    ],
)
def test_type_of_self_is_told_by_its_shape(expression, expected):
    node = ast.parse(expression, mode="eval").body
    assert check_jpl._is_type_of_self(node) is expected


def test_code_that_ast_unparse_cannot_print_is_checked():
    # On Python 3.11, ast.unparse raises ValueError for a no-break space
    # inside an f-string's braces, and the checker used it on every call in a
    # method.
    method = "class A:\n    def label(self, parts):\n        return f\"{'\u00a0'}\".join(parts)\n"
    assert rules(method) == []


def test_a_long_chain_of_calls_in_a_method_is_checked():
    # ast.unparse recurses once per call in the chain, so it ran out of stack.
    method = "class Q:\n    def build(self):\n        return self.q" + ".a()" * 500 + "\n"
    assert rules(method) == []


def test_a_file_too_deep_for_the_parser_is_reported_not_raised():
    # Python's own parser gives up on 10,000 nested signs with a MemoryError.
    found_messages = messages("x = " + "-" * 10_000 + "1\n")
    assert found_messages[0].startswith("JPL0 cannot be checked: MemoryError")


def test_a_check_that_fails_is_reported_not_raised(monkeypatch):
    def fail(module):
        raise RuntimeError("boom")

    monkeypatch.setattr(check_jpl, "check_recursion", fail)
    assert messages("def f():\n    return f()\n") == ["JPL0 cannot be checked: RuntimeError: boom"]


def test_files_are_decoded_like_python_does(tmp_path):
    with_bom = tmp_path / "bom.py"
    with_bom.write_bytes(b"\xef\xbb\xbfdef f() -> int:\n    return 1\n")
    latin1 = tmp_path / "latin1.py"
    latin1.write_bytes(b"# -*- coding: latin-1 -*-\nNAME: Final = 'caf\xe9'\n")
    assert check_jpl.main([str(tmp_path)]) == 0


def test_main_reports_and_fails(tmp_path, capsys):
    (tmp_path / "bad.py").write_text("def f():\n    return f()\n")
    (tmp_path / "good.py").write_text("def g():\n    return 1\n")
    assert check_jpl.main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert f"{tmp_path / 'bad.py'}:1: JPL1 f is recursive" in out
    assert "JPL check: 1 violation(s)" in out


def test_main_reports_a_file_it_cannot_read(tmp_path, capsys):
    assert check_jpl.main([str(tmp_path / "missing.py")]) == 1
    assert "JPL0 cannot be read" in capsys.readouterr().out


def test_main_reports_a_file_it_cannot_check_and_goes_on(monkeypatch, tmp_path, capsys):
    (tmp_path / "a.py").write_text("def f():\n    return f()\n")
    (tmp_path / "b.py").write_text("def g():\n    return g()\n")
    real_check = check_jpl.check_recursion

    def fail_on_a(module):
        if module.path.endswith("a.py"):
            raise RecursionError("too deep")
        return real_check(module)

    monkeypatch.setattr(check_jpl, "check_recursion", fail_on_a)
    assert check_jpl.main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert f"{tmp_path / 'a.py'}:1: JPL0 cannot be checked: RecursionError: too deep" in out
    assert f"{tmp_path / 'b.py'}:1: JPL1 g is recursive" in out
    assert "JPL check: 2 violation(s)" in out


def test_main_reads_its_targets_from_the_command_line(monkeypatch, tmp_path, capsys):
    # The file has a violation, so the run can only pass if main never reads it.
    (tmp_path / "bad.py").write_text("def f():\n    return f()\n")
    monkeypatch.setattr(sys, "argv", ["check_jpl.py", str(tmp_path)])
    assert check_jpl.main() == 1
    out = capsys.readouterr().out
    assert f"{tmp_path / 'bad.py'}:1: JPL1 f is recursive" in out
    assert "JPL check: 1 violation(s)" in out


def test_main_checks_the_package_by_default(monkeypatch, tmp_path, capsys):
    # A searchengine package with a violation, so that checking nothing fails.
    (tmp_path / "searchengine").mkdir()
    (tmp_path / "searchengine" / "bad.py").write_text("def f():\n    return f()\n")
    monkeypatch.chdir(tmp_path)
    assert check_jpl.main([]) == 1
    out = capsys.readouterr().out
    assert f"{Path('searchengine', 'bad.py')}:1: JPL1 f is recursive" in out
    assert "JPL check: 1 violation(s)" in out


def test_project_code_follows_the_rules():
    targets = [str(ROOT / "searchengine"), str(ROOT / "scripts"), str(ROOT / "tests")]
    assert check_jpl.main(targets) == 0
