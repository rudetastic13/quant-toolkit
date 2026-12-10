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
