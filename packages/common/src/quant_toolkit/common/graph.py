"""Register ordinary functions on a dependency graph and evaluate them on demand.

Examples
--------
>>> graph = Graph()
>>> graph.input("rate")
>>> graph.input("notional")
>>> @graph.compute
... def coupon(rate, *, notional):
...     return rate * notional
>>> coupon(0.04, notional=100)
4.0
>>> base = Run(graph, {"rate": 0.04, "notional": 100})
>>> base.pending("coupon")
('coupon',)
>>> base["coupon"]
4.0
>>> base.fork({"rate": 0.05})["coupon"]
5.0
>>> base.pending("coupon")
()
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from inspect import Parameter, ismethod, signature
from itertools import count
from operator import is_
from time import perf_counter
from typing import Any, cast

from quant_toolkit.common.dag import Dag, DagError


class MissingInput(DagError):
    """A requested result requires an unbound input."""


class UndeclaredRead(DagError):
    """A node tried to access a key outside its direct dependencies."""


@dataclass(frozen=True, slots=True)
class Plan[K: Hashable]:
    """Required inputs and ordered computations for a set of targets."""

    targets: frozenset[K]
    inputs: frozenset[K]
    steps: tuple[K, ...]


type _Same = Callable[[Any, Any], bool]


@dataclass(frozen=True, slots=True)
class _Node[K: Hashable]:
    key: K
    allowed: frozenset[K]
    fn: Callable[[View[K]], Any]


class Graph[K: Hashable]:
    """Register inputs and calculations, then share the frozen graph across runs.

    Forward references are allowed until validation. Use compute for named
    formulas and node for arbitrary keys or access to scenario forks.
    """

    def __init__(self) -> None:
        self._dag = Dag[K]()
        self._inputs: dict[K, _Same] = {}
        self._nodes: dict[K, _Node[K]] = {}
        self._plans: dict[frozenset[K], Plan[K]] = {}
        self._frozen = False

    def _declare(self, key: K, *needs: K) -> None:
        if self._frozen:
            raise DagError(f"cannot register {key!r} on a frozen graph")
        if key in self._dag:
            raise DagError(f"key {key!r} already registered")
        self._dag.add(key, *needs)
        self._plans.clear()

    def input(self, key: K, same: _Same | None = None) -> None:
        """Declare a binding. Forks compare by identity unless given an equivalence test."""
        self._declare(key)
        self._inputs[key] = is_ if same is None else same

    def node(self, key: K, *needs: K) -> Callable:
        """Decorate a function of one restricted view, declaring the keys it can read or fork."""

        def register[F: Callable[[View[K]], Any]](fn: F) -> F:
            self._declare(key, *needs)
            self._nodes[key] = _Node(key, frozenset(needs), fn)
            return fn

        return register

    def compute[F: Callable[..., Any]](self, fn: F) -> F:
        """Register a formula by name and return the original function unchanged.

        Each required positional-or-keyword or keyword-only parameter names a
        dependency. Declare external values explicitly with graph.input(key).
        Use graph.compute(fn) to install an existing function on another graph.
        """
        name = getattr(fn, "__name__", None)
        if not name or not callable(fn):
            raise DagError(f"compute requires a named function, got {fn!r}")
        if ismethod(fn):
            raise DagError(f"{name}: bound methods (self or cls) are unsupported")
        try:
            params = signature(fn).parameters
        except (TypeError, ValueError) as exc:
            raise DagError(f"{name}: cannot inspect signature") from exc
        for arg, param in params.items():
            if arg in ("self", "cls"):
                raise DagError(f"{name}: method parameter {arg!r} is unsupported")
            if param.kind not in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY):
                raise DagError(f"{name}: unsupported {param.kind.description} parameter {arg!r}")
            if param.default is not Parameter.empty:
                raise DagError(f"{name}: declare {arg!r} as an input instead of supplying a default")

        # Inferred keys are strings even on graphs that also contain tuple keys.
        keys = tuple(params)
        graph = cast(Graph[str], self)

        @graph.node(name, *keys)
        def evaluate(view: View[str]) -> Any:
            return fn(**{key: view[key] for key in keys})

        return fn

    def check(self) -> None:
        """Validate all components without executing functions or closing registration."""
        self._dag.plan()

    def freeze(self) -> None:
        """Close registration after successful validation."""
        if not self._frozen:
            self.check()
            self._frozen = True

    def plan(self, *targets: K) -> Plan[K]:
        """Cache a plan per target set. An empty request needs no work."""
        keys = frozenset(targets)
        if keys not in self._plans:
            order = self._dag.plan(*targets) if targets else ()
            inputs = frozenset(key for key in order if key in self._inputs)
            steps = tuple(key for key in order if key not in inputs)
            self._plans[keys] = Plan(keys, inputs, steps)
        return self._plans[keys]

    def needs(self, key: K) -> tuple[K, ...]:
        """Direct dependencies in declaration order."""
        return self._dag.needs(key)

    def closure(self, *targets: K) -> frozenset[K]:
        """Targets and their prerequisites, or the entire graph."""
        return self._dag.closure(*targets)

    def dependents(self, *keys: K) -> frozenset[K]:
        """Keys and their downstream consumers."""
        return self._dag.dependents(*keys)

    def leaves(self, *targets: K) -> frozenset[K]:
        """Structural leaves including zero-argument formulas."""
        return self._dag.leaves(*targets)

    def layers(self, *targets: K) -> tuple[tuple[K, ...], ...]:
        """Group prerequisites and targets into independent layers."""
        return self._dag.layers(*targets)


@dataclass(frozen=True, slots=True)
class Event[K: Hashable]:
    """One completed invocation, including time spent in nested scenarios."""

    run_id: int
    parent_id: int | None
    key: K
    seconds: float
    success: bool


class _Profile[K: Hashable]:
    def __init__(self) -> None:
        self.ids = count()
        self.events: list[Event[K]] = []


class Run[K: Hashable]:
    """Evaluate a graph with a local cache. Treat values shared across forks as immutable.

    Parameters
    ----------
    graph : Graph
        Frozen automatically on first use.
    bindings : mapping, optional
        Values for any subset of declared inputs.
    profile : bool
        Record completed calls across this run and its descendants in events.
    """

    def __init__(self, graph: Graph[K], bindings: Mapping[K, Any] | None = None, *, profile: bool = False) -> None:
        graph.freeze()
        self._graph = graph
        self._values = {} if bindings is None else dict(bindings)
        self._validate_inputs(self._values)
        self._profile = _Profile[K]() if profile else None
        self._id = next(self._profile.ids) if self._profile else 0
        self._parent_id: int | None = None

    def _validate_inputs(self, bindings: Mapping[K, Any]) -> None:
        for key in bindings:
            if key not in self._graph._inputs:
                raise DagError(f"{key!r} is not a declared input")

    @property
    def events(self) -> tuple[Event[K], ...]:
        """Profile snapshot in completion order, empty when profiling is disabled."""
        return tuple(self._profile.events) if self._profile else ()

    def pending(self, *targets: K) -> tuple[K, ...]:
        """Uncached steps for this request, excluding forks created during execution."""
        return tuple(key for key in self._graph.plan(*targets).steps if key not in self._values)

    def get(self, *targets: K) -> dict[K, Any]:
        """Compute missing steps once, returning results in first-requested order."""
        plan = self._graph.plan(*targets)
        for key in plan.inputs:
            if key not in self._values:
                raise MissingInput(f"missing input {key!r}")
        for key in plan.steps:
            if key not in self._values:
                self._values[key] = self._evaluate(key)
        return {key: self._values[key] for key in targets}

    def __getitem__(self, key: K) -> Any:
        if key not in self._values:
            self.get(key)
        return self._values[key]

    def _evaluate(self, key: K) -> Any:
        node = self._graph._nodes[key]
        view = View(self, node)
        if self._profile:
            start = perf_counter()
        success = False
        try:
            result = node.fn(view)
            success = True
            return result
        except Exception as exc:
            exc.add_note(f"while evaluating node {key!r}")
            raise
        finally:
            if self._profile:
                self._profile.events.append(Event(self._id, self._parent_id, key, perf_counter() - start, success))

    def fork(self, changes: Mapping[K, Any]) -> Run[K]:
        """Share completed values except those affected by changed inputs."""
        self._validate_inputs(changes)
        changed = {
            key: value
            for key, value in changes.items()
            if key not in self._values or not self._graph._inputs[key](self._values[key], value)
        }
        invalid = self._graph.dependents(*changed) if changed else frozenset()
        child = Run(self._graph)
        child._values = {key: value for key, value in self._values.items() if key not in invalid}
        child._values.update(changed)
        if self._profile:
            child._profile = self._profile
            child._id = next(self._profile.ids)
            child._parent_id = self._id
        return child


class View[K: Hashable]:
    """Access only the owner's direct dependencies, including through nested forks."""

    def __init__(self, run: Run[K], owner: _Node[K]) -> None:
        self._run = run
        self._owner = owner

    def _check(self, key: K) -> None:
        if key not in self._owner.allowed:
            raise UndeclaredRead(f"node {self._owner.key!r} did not declare {key!r}")

    def __getitem__(self, key: K) -> Any:
        self._check(key)
        return self._run[key]

    def fork(self, changes: Mapping[K, Any]) -> View[K]:
        """Rebind declared input dependencies while retaining the same read permissions."""
        for key in changes:
            self._check(key)
        return View(self._run.fork(changes), self._owner)
