"""A small dependency graph over ``graphlib``: declare what each node needs, ask for an order."""

from __future__ import annotations

from collections.abc import Hashable, Iterator
from graphlib import CycleError as _GraphlibCycleError, TopologicalSorter


class DagError(Exception):
    """Base class for graph errors: duplicate nodes, unknown nodes, cycles."""


class CycleError(DagError):
    """The requested nodes depend on each other in a loop.

    Attributes
    ----------
    cycle : tuple
        The nodes of one loop; the first node is repeated at the end (``a -> b -> a``).
    """

    def __init__(self, cycle: tuple):
        self.cycle = cycle
        super().__init__("dependency cycle: " + " -> ".join(map(repr, cycle)))


class Dag[K: Hashable]:
    """Nodes and what each one needs; plans an order in which every node follows its needs.

    The graph is only the dependency structure.  It holds no values and runs nothing, so it is cheap to build
    once, ask for a plan, and execute the plan elsewhere.  Node order is insertion order, so plans are
    deterministic.

    Examples
    --------
    >>> dag = Dag()
    >>> dag.add("value")
    >>> dag.add("pv_gradient", "value")
    >>> dag.add("dv01", "pv_gradient")
    >>> dag.add("pv01", "value")
    >>> dag.plan("dv01")
    ('value', 'pv_gradient', 'dv01')
    >>> dag.layers()
    (('value',), ('pv_gradient', 'pv01'), ('dv01',))
    >>> sorted(dag.dependents("pv_gradient"))
    ['dv01', 'pv_gradient']
    >>> sorted(dag.leaves("dv01", "pv01"))
    ['value']
    """

    def __init__(self) -> None:
        self._needs: dict[K, tuple[K, ...]] = {}
        self._consumers: dict[K, tuple[K, ...]] | None = None  # reverse edges, built on first downstream query

    def add(self, node: K, *needs: K, overwrite: bool = False) -> None:
        """Declare ``node`` and the nodes it needs.

        Needs may be declared before they are added themselves; they must exist by the time a plan is asked for.

        Parameters
        ----------
        node : K
            The node's key.
        *needs : K
            Keys of the nodes this one needs.  Repeats are ignored.
        overwrite : bool
            Replace an existing node's needs.  Default False raises instead.

        Raises
        ------
        DagError
            If ``node`` already exists and ``overwrite`` is False.
        """
        if node in self._needs and not overwrite:
            raise DagError(f"node {node!r} already exists, set overwrite=True to replace its needs")
        self._needs[node] = tuple(dict.fromkeys(needs))
        self._consumers = None  # an overwrite may drop edges, so rebuild rather than patch

    def needs(self, node: K) -> tuple[K, ...]:
        """The nodes ``node`` directly needs, in the order declared."""
        try:
            return self._needs[node]
        except KeyError:
            raise DagError(f"unknown node {node!r}") from None

    def __contains__(self, node: object) -> bool:
        return node in self._needs

    def __len__(self) -> int:
        return len(self._needs)

    def __iter__(self) -> Iterator[K]:
        return iter(self._needs)

    def closure(self, *targets: K) -> frozenset[K]:
        """The targets and everything they need, directly or not; the whole graph with no targets.

        Raises
        ------
        DagError
            If a target, or something a target needs, was never added.
        """
        seen: set[K] = set()
        stack = list(targets) or list(self._needs)
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            for need in self.needs(node):
                if need not in self._needs:
                    raise DagError(f"node {node!r} needs unknown node {need!r}")
                stack.append(need)
        return frozenset(seen)

    def dependents(self, *nodes: K) -> frozenset[K]:
        """The nodes given and everything that needs them, directly or not; empty with no nodes.

        This is the downstream mirror of :meth:`closure`: ``a in dag.closure(b)`` exactly when
        ``b in dag.dependents(a)``.  It answers what to recompute when ``nodes`` change.  A cycle does not
        stop the walk; cycles are reported by :meth:`plan`.

        Raises
        ------
        DagError
            If a node was never added.
        """
        for node in nodes:
            if node not in self._needs:
                raise DagError(f"unknown node {node!r}")
        consumers = self._reverse()
        seen: set[K] = set()
        stack = list(nodes)
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            stack.extend(consumers.get(node, ()))
        return frozenset(seen)

    def leaves(self, *targets: K) -> frozenset[K]:
        """The nodes in ``closure(*targets)`` that need nothing; every leaf of the graph with no targets.

        A leaf is structural only: it may be a computation with no arguments, not necessarily an input.
        Arguments and errors follow :meth:`closure`.
        """
        return frozenset(node for node in self.closure(*targets) if not self._needs[node])

    def _reverse(self) -> dict[K, tuple[K, ...]]:
        if self._consumers is None:
            consumers: dict[K, list[K]] = {}
            for node, needs in self._needs.items():
                for need in needs:
                    consumers.setdefault(need, []).append(node)
            self._consumers = {need: tuple(nodes) for need, nodes in consumers.items()}
        return self._consumers

    def plan(self, *targets: K) -> tuple[K, ...]:
        """An order for the targets and their needs in which every node comes after what it needs.

        Parameters
        ----------
        *targets : K
            Nodes to reach.  With none, the whole graph is planned.  Nodes the targets do not need are left out.

        Returns
        -------
        tuple[K, ...]
            Needs before the nodes that need them; ties follow insertion order.

        Raises
        ------
        DagError
            If a target or a need was never added.
        CycleError
            If the planned nodes depend on each other in a loop.
        """
        sorter = self._sorter(self.closure(*targets))
        try:
            return tuple(sorter.static_order())
        except _GraphlibCycleError as exc:
            raise CycleError(tuple(exc.args[1])) from None

    def layers(self, *targets: K) -> tuple[tuple[K, ...], ...]:
        """The plan grouped into layers: a node's needs all sit in earlier layers, so a layer has no internal order.

        Nodes in one layer do not depend on each other, which is what lets same-kind work in a layer run as one batch.
        Arguments, errors and ordering within a layer follow :meth:`plan`.
        """
        sorter = self._sorter(self.closure(*targets))
        try:
            sorter.prepare()
        except _GraphlibCycleError as exc:
            raise CycleError(tuple(exc.args[1])) from None
        position = {node: i for i, node in enumerate(self._needs)}
        out = []
        while sorter.is_active():
            ready = sorted(sorter.get_ready(), key=position.__getitem__)
            out.append(tuple(ready))
            sorter.done(*ready)
        return tuple(out)

    def _sorter(self, nodes: frozenset[K]) -> TopologicalSorter:
        sorter = TopologicalSorter()
        for node, needs in self._needs.items():  # insertion order keeps plans deterministic
            if node in nodes:
                sorter.add(node, *needs)
        return sorter
