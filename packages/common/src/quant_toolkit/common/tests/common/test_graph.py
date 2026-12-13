from __future__ import annotations

from inspect import signature
from operator import eq
from unittest.mock import patch

from quant_toolkit.common.dag import CycleError, DagError
from quant_toolkit.common.graph import Graph, MissingInput, Plan, Run, UndeclaredRead
from quant_toolkit.common.testing import UnitTest


class TestCompute(UnitTest):
    def test_decorator_preserves_function_and_matches_explicit_node(self):
        inferred = Graph[str]()
        explicit = Graph[str]()
        for graph in (inferred, explicit):
            graph.input("rate")
            graph.input("notional")
        calls = []

        @inferred.compute
        def coupon(rate: float, *, notional: float) -> float:
            """Return the coupon."""
            calls.append(rate)
            return rate * notional

        @explicit.node("coupon", "rate", "notional")
        def explicit_coupon(v):
            return coupon(v["rate"], notional=v["notional"])

        self.assertEqual(coupon.__doc__, "Return the coupon.")
        self.assertEqual(tuple(signature(coupon).parameters), ("rate", "notional"))
        self.assertEqual(coupon(0.04, notional=100), 4)
        self.assertEqual(inferred.needs("coupon"), ("rate", "notional"))
        self.assertEqual(inferred.plan("coupon"), explicit.plan("coupon"))
        bindings = {"rate": 0.04, "notional": 100}
        expected = Run(explicit, bindings)["coupon"]
        calls.clear()
        with patch("quant_toolkit.common.graph.signature", side_effect=AssertionError):
            run = Run(inferred, bindings)
            self.assertEqual(run.pending("coupon"), ("coupon",))
            self.assertEqual(run["coupon"], expected)
            self.assertEqual(run.pending("coupon"), ())
            self.assertEqual(run.get("coupon"), {"coupon": expected})
        self.assertEqual(calls, [0.04])

    def test_install_existing_function_without_global_state(self):
        def spread(bid, ask):
            return ask - bid

        for bid in (1, 2):
            graph = Graph()
            self.assertIs(graph.compute(spread), spread)
            graph.input("ask")
            graph.input("bid")
            self.assertEqual(Run(graph, {"ask": 3, "bid": bid})["spread"], 3 - bid)

    def test_bad_signatures_fail_before_registration(self):
        graph = Graph()
        for fn, arg in (
            (lambda rate=1: rate, "rate"),
            (lambda *, rate=1: rate, "rate"),
            (lambda rate, /: rate, "rate"),
            (lambda *args: args, "args"),
            (lambda **kwargs: kwargs, "kwargs"),
            (lambda self: self, "self"),
            (lambda cls: cls, "cls"),
            (self.setUp, "self"),
        ):
            with self.subTest(arg=arg), self.assertRaisesRegex(DagError, f"{fn.__name__}.*{arg}"):
                graph.compute(fn)
        self.assertEqual(graph.closure(), frozenset())

    def test_unknown_parameter_in_disconnected_component_leaves_graph_editable(self):
        graph = Graph()
        graph.input("rate")
        graph.check()
        before = graph.plan("rate")

        @graph.compute
        def coupon(raet):
            raise AssertionError("validation must not run formulas")

        self.assertIsNot(graph.plan("rate"), before)
        with self.assertRaisesRegex(DagError, "coupon.*raet"):
            Run(graph, {"rate": 1})
        graph.input("raet")
        graph.freeze()
        graph.freeze()
        with self.assertRaisesRegex(DagError, "frozen"):
            graph.input("late")

    def test_duplicate_keys_and_automatic_freeze(self):
        graph = Graph()
        graph.input("x")

        @graph.compute
        def twice(x):
            return 2 * x

        with self.assertRaises(DagError):
            graph.input("twice")
        with self.assertRaises(DagError):
            graph.node("x")(twice)
        with self.assertRaises(DagError):
            graph.compute(twice)
        self.assertEqual(Run(graph, {"x": 3})["twice"], 6)
        with self.assertRaisesRegex(DagError, "frozen"):
            graph.node("late")(twice)

    def test_inferred_cycle(self):
        graph = Graph()

        @graph.compute
        def first(second):
            return second

        @graph.compute
        def second(first):
            return first

        with self.assertRaises(CycleError) as error:
            graph.check()
        self.assertEqual(set(error.exception.cycle), {"first", "second"})


class TestRun(UnitTest):
    def test_planning_and_missing_input_preflight(self):
        graph = Graph()
        graph.input("x")
        graph.input("unused")
        target = ("group", 1)
        calls = []

        @graph.compute
        def constant():
            calls.append("constant")
            return 0

        @graph.node(target, "constant", "x")
        def result(v):
            calls.append(target)
            return v["constant"] or v["x"]

        self.assertEqual(graph.plan(), Plan(frozenset(), frozenset(), ()))
        plan = graph.plan(target, "constant")
        self.assertIs(plan, graph.plan("constant", target, target))
        self.assertEqual(plan.inputs, {"x"})
        self.assertEqual(plan.steps, ("constant", target))
        self.assertEqual(graph.leaves(target), {"constant", "x"})
        self.assertEqual(graph.layers(target), (("x", "constant"), (target,)))
        run = Run(graph)
        self.assertEqual(run.get(), {})
        with self.assertRaisesRegex(MissingInput, "x"):
            run.get("constant", target)
        with self.assertRaises(DagError):
            run["unknown"]
        self.assertEqual(calls, [])
        child = run.fork({"x": None})
        self.assertIsNone(child["x"])
        self.assertEqual(list(child.get(target, "constant", target)), [target, "constant"])
        self.assertEqual(child.get("constant", target), {"constant": 0, target: None})
        self.assertEqual(calls, ["constant", target])
        self.assertEqual(run.pending(target), plan.steps)

    def test_forks_reuse_only_unaffected_results(self):
        graph = Graph()
        graph.input("x", same=eq)
        graph.input("y")

        @graph.compute
        def left(x):
            return bytes(1_000_000)

        @graph.compute
        def right(y):
            return object()

        @graph.compute
        def both(left, right):
            return left, right

        x, y = (1,), (2,)
        base = Run(graph, {"x": x, "y": y})
        original = base["both"]
        for child in (base.fork({}), base.fork({"x": tuple([1]), "y": y})):
            self.assertIs(child["x"], x)
            self.assertIs(child["both"], original)
        child = base.fork({"y": tuple([2])})
        sibling = base.fork({"x": (3,)})
        self.assertEqual(child.pending("both"), ("right", "both"))
        self.assertEqual(sibling.pending("both"), ("left", "both"))
        self.assertIs(child["both"][0], original[0])
        self.assertIsNot(child["right"], original[1])
        self.assertIs(sibling["both"][1], original[1])
        self.assertIs(child.fork({"x": (4,)})["both"][1], child["right"])
        self.assertIs(base["both"], original)
        for key in ("unknown", "both"):
            with self.assertRaises(DagError):
                Run(graph, {key: 1})
            with self.assertRaises(DagError):
                base.fork({key: 1})

    def test_failed_step_retries_and_profile_tracks_child(self):
        graph = Graph()
        graph.input("x")
        attempts = []

        @graph.compute
        def flag(x):
            return bool(x)

        @graph.compute
        def check(flag):
            attempts.append(flag)
            if not flag and attempts.count(False) == 1:
                raise ValueError("retry")
            return flag

        with patch("quant_toolkit.common.graph.perf_counter", side_effect=AssertionError):
            plain = Run(graph, {"x": 1})
            self.assertTrue(plain["check"])
            self.assertEqual(plain.events, ())
        base = Run(graph, {"x": 1}, profile=True)
        self.assertTrue(base["check"])
        child = base.fork({"x": 0})
        with self.assertRaisesRegex(ValueError, "retry") as error:
            child["check"]
        self.assertIn("check", error.exception.__notes__[0])
        self.assertTrue(base["check"])
        self.assertEqual(child.pending("check"), ("check",))
        self.assertFalse(child["check"])
        events = base.events
        self.assertEqual(events, child.events)
        self.assertEqual([event.key for event in events], ["flag", "check", "flag", "check", "check"])
        self.assertFalse(events[-2].success)
        self.assertTrue(events[-1].success)
        self.assertEqual(events[-1].parent_id, events[0].run_id)
        self.assertNotEqual(events[-1].run_id, events[0].run_id)


class TestView(UnitTest):
    def test_nested_gradient_depends_on_volatility(self):
        graph = Graph()
        for key in ("rate", "vol", "step"):
            graph.input(key)

        @graph.compute
        def gradient(rate, vol):
            return 2 * rate * vol

        @graph.node("gamma", "rate", "step", "gradient")
        def gamma(v):
            r, h = v["rate"], v["step"]
            up = v.fork({"rate": r + h})
            down = v.fork({"rate": r - h})
            return (up["gradient"] - down["gradient"]) / (2 * h)

        base = Run(graph, {"rate": 0.04, "vol": 0.2, "step": 1e-5}, profile=True)
        self.assertEqual(base.pending("gamma"), ("gradient", "gamma"))
        self.assertAlmostEqual(base["gamma"], 0.4)
        self.assertEqual([e.key for e in base.events], ["gradient"] * 3 + ["gamma"])
        self.assertAlmostEqual(base.fork({"vol": 0.3})["gamma"], 0.6)
        self.assertAlmostEqual(base["gamma"], 0.4)

    def test_restricted_forks_check_before_cache_or_evaluation(self):
        graph = Graph()
        graph.input("rate")

        @graph.compute
        def gradient(rate):
            return rate * 2

        @graph.node("gamma", "rate")
        def gamma(v):
            return v.fork({}).fork({})["gradient"]

        @graph.node("recursive")
        def recursive(v):
            return v.fork({})["recursive"]

        @graph.node("hidden")
        def hidden(v):
            return v.fork({"rate": 0.2})

        @graph.node("computed", "gradient")
        def computed(v):
            return v.fork({"gradient": 1})

        run = Run(graph, {"rate": 0.1})
        self.assertEqual(run["gradient"], 0.2)
        for key, attempted in (("gamma", "gradient"), ("recursive", "recursive"), ("hidden", "rate")):
            with self.assertRaisesRegex(UndeclaredRead, f"{key}.*{attempted}"):
                run[key]
        with self.assertRaisesRegex(DagError, "gradient"):
            run["computed"]
