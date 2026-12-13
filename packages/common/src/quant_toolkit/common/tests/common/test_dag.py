from __future__ import annotations

from quant_toolkit.common.dag import CycleError, Dag, DagError
from quant_toolkit.common.testing import UnitTest


def _measures() -> Dag:
    dag = Dag()
    dag.add("value")
    dag.add("pv_gradient", "value")
    dag.add("dv01", "pv_gradient")
    dag.add("gamma", "pv_gradient")
    dag.add("pv01", "value")
    return dag


class TestDag(UnitTest):
    def assertTopological(self, dag: Dag, order: tuple) -> None:
        position = {node: i for i, node in enumerate(order)}
        for node in order:
            for need in dag.needs(node):
                self.assertLess(position[need], position[node])

    def test_plan_orders_needs_first(self):
        dag = _measures()
        order = dag.plan()
        self.assertEqual(set(order), set(dag))
        self.assertEqual(len(order), len(dag))
        self.assertTopological(dag, order)

    def test_plan_prunes_to_what_targets_need(self):
        self.assertEqual(_measures().plan("dv01"), ("value", "pv_gradient", "dv01"))

    def test_plan_of_several_targets_shares_work(self):
        order = _measures().plan("dv01", "gamma")
        self.assertEqual(sorted(order), ["dv01", "gamma", "pv_gradient", "value"])
        self.assertEqual(order.count("pv_gradient"), 1)

    def test_plan_is_deterministic(self):
        self.assertEqual(_measures().plan(), _measures().plan())

    def test_string_target_is_one_node_not_characters(self):
        # a str target must not be iterated into letters
        dag = Dag()
        dag.add("dv01")
        self.assertEqual(dag.plan("dv01"), ("dv01",))

    def test_needs_may_be_added_after_the_node(self):
        dag = Dag()
        dag.add("dv01", "pv_gradient")
        dag.add("pv_gradient")
        self.assertEqual(dag.plan(), ("pv_gradient", "dv01"))

    def test_repeated_needs_are_ignored(self):
        dag = Dag()
        dag.add("b")
        dag.add("a", "b", "b")
        self.assertEqual(dag.needs("a"), ("b",))

    def test_layers_group_independent_nodes(self):
        self.assertEqual(
            _measures().layers(),
            (("value",), ("pv_gradient", "pv01"), ("dv01", "gamma")),
        )

    def test_layers_follow_target_pruning(self):
        self.assertEqual(_measures().layers("pv01"), (("value",), ("pv01",)))

    def test_layers_flatten_to_a_valid_plan(self):
        dag = _measures()
        flat = tuple(node for layer in dag.layers() for node in layer)
        self.assertTopological(dag, flat)

    def test_closure(self):
        self.assertEqual(_measures().closure("gamma"), frozenset({"gamma", "pv_gradient", "value"}))
        self.assertEqual(_measures().closure(), frozenset(_measures()))

    def test_empty_graph(self):
        dag = Dag()
        self.assertEqual(dag.plan(), ())
        self.assertEqual(dag.layers(), ())

    def test_duplicate_node_raises_unless_overwritten(self):
        dag = _measures()
        with self.assertRaises(DagError):
            dag.add("dv01", "value")
        dag.add("dv01", "value", overwrite=True)
        self.assertEqual(dag.needs("dv01"), ("value",))

    def test_unknown_target_raises(self):
        with self.assertRaisesRegex(DagError, "unknown node 'nope'"):
            _measures().plan("nope")

    def test_unknown_need_raises_only_when_planned(self):
        dag = _measures()
        dag.add("par_coupon", "annuity")  # annuity never added
        dag.plan("dv01")  # unrelated gap does not block
        with self.assertRaisesRegex(DagError, "'par_coupon' needs unknown node 'annuity'"):
            dag.plan("par_coupon")
        with self.assertRaises(DagError):
            dag.plan()
        with self.assertRaises(DagError):
            dag.layers()

    def test_cycle_names_the_loop(self):
        dag = Dag()
        dag.add("a", "b")
        dag.add("b", "c")
        dag.add("c", "a")
        for call in (dag.plan, dag.layers):
            with self.assertRaises(CycleError) as ctx:
                call()
            self.assertEqual(set(ctx.exception.cycle), {"a", "b", "c"})
            self.assertEqual(ctx.exception.cycle[0], ctx.exception.cycle[-1])

    def test_cycle_outside_the_targets_does_not_block(self):
        dag = _measures()
        dag.add("x", "y")
        dag.add("y", "x")
        self.assertEqual(dag.plan("pv01"), ("value", "pv01"))

    def test_self_dependency_is_a_cycle(self):
        dag = Dag()
        dag.add("a", "a")
        with self.assertRaises(CycleError):
            dag.plan()

    def test_non_string_keys(self):
        dag = Dag()
        dag.add((1, "x"), 2)
        dag.add(2)
        self.assertEqual(dag.plan(), (2, (1, "x")))


class TestDagDownstream(UnitTest):
    def assertReachabilityAgrees(self, dag: Dag) -> None:
        for a in dag:
            for b in dag:
                self.assertEqual(a in dag.closure(b), b in dag.dependents(a), (a, b))

    def test_dependents_include_seeds_and_all_consumers(self):
        dag = _measures()
        self.assertEqual(dag.dependents("value"), frozenset(dag))
        self.assertEqual(dag.dependents("pv_gradient"), frozenset({"pv_gradient", "dv01", "gamma"}))
        self.assertEqual(dag.dependents("dv01"), frozenset({"dv01"}))
        self.assertEqual(dag.dependents("dv01", "pv01"), frozenset({"dv01", "pv01"}))

    def test_dependents_of_nothing_is_empty(self):
        self.assertEqual(_measures().dependents(), frozenset())
        self.assertEqual(Dag().dependents(), frozenset())

    def test_dependents_unknown_node_raises(self):
        dag = _measures()
        dag.add("par_coupon", "annuity")  # forward declaration, never completed
        for key in ("nope", "annuity"):
            with self.assertRaisesRegex(DagError, f"unknown node '{key}'"):
                dag.dependents(key)

    def test_reachability_agrees_both_ways(self):
        self.assertReachabilityAgrees(_measures())

    def test_reachability_agrees_after_overwrite(self):
        dag = _measures()
        self.assertEqual(dag.dependents("pv_gradient"), frozenset({"pv_gradient", "dv01", "gamma"}))  # warm the index
        dag.add("gamma", "pv01", overwrite=True)  # drops gamma <- pv_gradient, adds gamma <- pv01
        self.assertEqual(dag.dependents("pv_gradient"), frozenset({"pv_gradient", "dv01"}))
        self.assertEqual(dag.dependents("pv01"), frozenset({"pv01", "gamma"}))
        self.assertReachabilityAgrees(dag)

    def test_index_sees_additions_after_a_query(self):
        dag = _measures()
        self.assertNotIn("par_coupon", dag.dependents("value"))
        dag.add("par_coupon", "pv01")
        self.assertIn("par_coupon", dag.dependents("value"))

    def test_forward_declaration_resolves_once_completed(self):
        dag = Dag()
        dag.add("dv01", "pv_gradient")
        dag.add("pv_gradient")
        self.assertEqual(dag.dependents("pv_gradient"), frozenset({"pv_gradient", "dv01"}))
        self.assertEqual(dag.leaves(), frozenset({"pv_gradient"}))
        self.assertReachabilityAgrees(dag)

    def test_dependents_terminate_on_a_cycle(self):
        dag = Dag()
        dag.add("a", "b")
        dag.add("b", "a")
        dag.add("c", "a")
        self.assertEqual(dag.dependents("a"), frozenset({"a", "b", "c"}))

    def test_deep_chain(self):
        n = 5000  # well past the recursion limit; traversal must be iterative
        dag = Dag()
        dag.add(0)
        for i in range(1, n):
            dag.add(i, i - 1)
        self.assertEqual(dag.dependents(0), frozenset(range(n)))
        self.assertEqual(dag.closure(n - 1), frozenset(range(n)))
        self.assertEqual(dag.leaves(n - 1), frozenset({0}))

    def test_leaves(self):
        dag = _measures()
        dag.add("notional")  # a second structural leaf
        dag.add("pv01", "value", "notional", overwrite=True)
        self.assertEqual(dag.leaves(), frozenset({"value", "notional"}))
        self.assertEqual(dag.leaves("dv01"), frozenset({"value"}))
        self.assertEqual(dag.leaves("pv01"), frozenset({"value", "notional"}))
        self.assertEqual(dag.leaves("value"), frozenset({"value"}))

    def test_leaves_of_empty_graph_and_unknown_target(self):
        self.assertEqual(Dag().leaves(), frozenset())
        with self.assertRaises(DagError):
            _measures().leaves("nope")

    def test_mixed_hashable_keys(self):
        dag = Dag()
        dag.add(("curve", "USD"))
        dag.add(1, ("curve", "USD"))
        dag.add("pv", 1)
        self.assertEqual(dag.dependents(("curve", "USD")), frozenset({("curve", "USD"), 1, "pv"}))
        self.assertEqual(dag.leaves("pv"), frozenset({("curve", "USD")}))
