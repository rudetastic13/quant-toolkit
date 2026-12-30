"""pv01, annuity and par_coupon: fixed coupon flows only, principal excluded."""
import dataclasses
from unittest.mock import patch

import numpy as np

from quant_toolkit.common.graph import Run
from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.instruments.enums import PrincipalExchange
from quant_toolkit.finance.instruments.leg import FixedCoupon
from quant_toolkit.finance.instruments.priceable import compile_instruments
from quant_toolkit.finance.products import BasisSwap, Deposit, FixedFloatSwap, SofrFuture, Swaption
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import YieldCurve
from quant_toolkit.finance.markets.vols import FlatVolSurface, ModelVolCube, VolNamespace, VolUnits
from quant_toolkit.finance.pricing import Valuation
from quant_toolkit.finance.pricing.graphs import (
    ADJOINT_FUTURES_GRAPH,
    ADJOINT_LEG_GRAPH,
    ADJOINT_SWAPTION_GRAPH,
    FUTURES_GRAPH,
    LEG_GRAPH,
    SWAPTION_GRAPH,
)
from quant_toolkit.finance.pricing.pricers import LegPricer
from quant_toolkit.finance.pricing.pricers.curve_measures import curve_rows, position_curves
from quant_toolkit.finance.pricing.types import Backend

CURVE = "USD.SOFR.1D"
BP = 1e-4
REQUESTS = ["pv", "pv01", "annuity", "par_coupon", "cashflows"]


def _market(as_of: Date) -> MarketContext:
    origin = as_of.to_numpy()
    dates = np.array([origin + np.timedelta64(d, "D") for d in (0, 365, 3 * 365, 7 * 365, 12 * 365)])
    t = (dates.astype(np.int64) - dates[0].astype(np.int64)) / 365.0
    z = np.array([0.0, 0.035, 0.04, 0.045, 0.047])
    sofr = YieldCurve.build(dates, np.exp(-z * t), key="USD.SOFR.1D")
    vols = VolNamespace()
    vols.bind(CURVE, ModelVolCube(FlatVolSurface(0.01), VolUnits.Normal))
    return MarketContext(as_of, {sofr.name: sofr, "USD.STDCSA": sofr}, vols=vols)


class TestCouponMeasures(UnitTest):

    def setUp(self):
        self.as_of = Date(2026, 6, 1)
        self.market = _market(self.as_of)

    def _swap(self, notional=10e6, rate=0.04):
        return FixedFloatSwap(
            notional=notional, rate_index="USD.SOFR.1D", fixed_rate=rate, tenor="5Y", as_of=self.as_of
        )

    def _with_fixed_leg(self, swap, edit):
        """The swap with ``edit(leg)`` applied to its fixed leg."""
        return swap.replace(fixed_leg=edit(swap.fixed_leg))

    def test_pv01_is_the_pv_change_for_one_bp_of_coupon(self):
        for notional in (10e6, -10e6):
            with self.subTest(notional=notional):
                base = self._swap(notional)(self.market, REQUESTS)
                bumped = self._swap(notional, rate=0.0401)(self.market).pv
                np.testing.assert_allclose(base.get("pv01")[0], bumped - base.pv, rtol=1e-9)
                self.assertEqual(np.sign(base.get("pv01")[0]), np.sign(notional))
                np.testing.assert_allclose(base.get("annuity")[0], abs(base.get("pv01")[0]) / 1e-4, rtol=1e-12)

    def test_par_coupon_zeroes_the_swap(self):
        par = self._swap()(self.market, REQUESTS).get("par_coupon")[0]
        self.assertAlmostEqual(self._swap(rate=par)(self.market).pv, 0.0, delta=1e-6)

    def test_principal_exchange_does_not_enter_the_annuity(self):
        plain = self._swap()
        exchanged = self._with_fixed_leg(
            plain, lambda leg: leg.replace(principal=dataclasses.replace(leg.principal, exchange=PrincipalExchange.Final))
        )
        a, b = plain(self.market, REQUESTS), exchanged(self.market, REQUESTS)
        self.assertNotAlmostEqual(a.pv, b.pv, delta=1.0)                      # the principal flow is priced
        np.testing.assert_allclose(b.get("pv01"), a.get("pv01"), rtol=1e-12)  # but is not a coupon
        self.assertEqual(int(b.cashflows.is_principal.sum()), 1)
        self.assertEqual(int(a.cashflows.is_principal.sum()), 0)
        par = b.get("par_coupon")[0]
        at_par = self._with_fixed_leg(exchanged, lambda leg: leg.replace(coupon=FixedCoupon(par)))
        self.assertAlmostEqual(at_par(self.market).pv, 0.0, delta=1e-6)

    def test_deposit_reports_its_coupon_not_its_principal(self):
        deposit = Deposit(notional=1e6, rate=0.05, tenor="3M", as_of=self.as_of)
        result = deposit(self.market, REQUESTS)
        self.assertLess(result.get("annuity")[0], 0.3 * 1e6)   # ~ notional * 0.25 * df, not notional * df

    def test_floating_only_instrument_has_zero_pv01_and_no_par_coupon(self):
        swap = self._swap()
        floating = swap.floating_leg

        class FloatOnly:
            currency, funding_id = swap.currency, swap.funding_id
            legs = ((floating, 1.0),)

        result = LegPricer().compile([FloatOnly()]).price(self.market, REQUESTS)
        self.assertEqual(result.get("pv01")[0], 0.0)
        self.assertEqual(result.get("annuity")[0], 0.0)
        self.assertTrue(np.isnan(result.get("par_coupon")[0]))

    def test_coupon_measures_are_on_request_only(self):
        self.assertEqual(self._swap()(self.market).extras, {})
        self.assertLessEqual({"pv01", "annuity", "par_coupon"}, set(self._swap().requests()))

    def test_combined_batch_shares_one_pass_and_preserves_request_order(self):
        program = LegPricer().compile([self._swap(), self._swap(-10e6)])
        names = ["pv01", "pv", "leg_pvs", "par_coupon", "annuity"]
        with patch.object(program, "reprice", wraps=program.reprice) as reprice:
            result = program.price(self.market, names)
            reprice.assert_called_once()
        self.assertIsNone(result.cashflows)
        self.assertEqual(list(result.as_dict(names)), names)
        self.assertEqual(result.leg_pv.shape, (4,))
        self.assertAlmostEqual(result.get("pv01")[0], -result.get("pv01")[1], delta=1e-10)
        self.assertAlmostEqual(result.get("par_coupon")[0], result.get("par_coupon")[1], delta=1e-12)

    def test_instrument_valuation_returns_only_public_measures_in_request_order(self):
        swap = self._swap()
        base = swap.valuation(self.market)
        self.assertIsInstance(base, Valuation)
        self.assertEqual(base.requests(), ("annuity", "leg_pvs", "par_coupon", "pv", "pv01"))
        expected = swap(self.market, base.requests())
        values = base["par_coupon", "pv", "par_coupon"]
        self.assertEqual(list(values), ["par_coupon", "pv"])
        for name, value in base.get(*base.requests()).items():
            np.testing.assert_array_equal(value, expected.get(name))
            self.assertFalse(value.flags.writeable)
        with self.assertRaises(ValueError):
            base["pv"][0] = 0.0
        future = SofrFuture.from_contract_month(contract="SR3", month="U26", as_of=self.as_of)
        with self.assertRaisesRegex(NotImplementedError, "SofrFuture"):
            future.valuation(self.market)

    def test_batch_valuation_prices_once_per_market_and_isolates_scenarios(self):
        program = LegPricer().compile([self._swap(), self._swap(-10e6)])
        up = self.market.bump(CURVE, BP)
        down = self.market.bump(CURVE, -BP)
        expected = [program.price(m, ["pv", "par_coupon"]) for m in (self.market, up, down)]
        with patch.object(program, "reprice", wraps=program.reprice) as reprice:
            base = program.valuation(self.market)
            for name in ("kernel", "market", "cashflows", "typo"):
                with self.assertRaisesRegex(ValueError, name):
                    base.get("pv", name)
            reprice.assert_not_called()
            pv = base["pv"]
            base.get("annuity", "pv01")
            self.assertIs(base.with_market(self.market)["pv"], pv)
            scenarios = (base, base.with_market(up), base.with_market(down))
            reprice.assert_called_once()
            for scenario, result in zip(scenarios, expected, strict=True):
                np.testing.assert_array_equal(scenario["par_coupon"], result.get("par_coupon"))
                np.testing.assert_array_equal(scenario["pv"], result.instrument_pv)
            self.assertEqual(reprice.call_count, 3)
            np.testing.assert_array_equal(base["pv"], expected[0].instrument_pv)

    def test_graph_extends_requests_and_reuses_only_geometry_on_market_fork(self):
        program = LegPricer().compile([self._swap()])
        run = Run(LEG_GRAPH, {"program": program, "market": self.market, "backend": None}, profile=True)
        base = run["pv"].copy()
        self.assertNotIn("geometry", [event.key for event in run.events])
        run.get("annuity", "par_coupon")
        self.assertEqual(run.pending("pv01"), ("pv01",))
        np.testing.assert_allclose(run["pv01"], run["annuity"] * BP, rtol=1e-12)
        keys = [event.key for event in run.events]
        self.assertEqual(keys.count("fixed_coupons"), 1)
        self.assertEqual(keys.count("kernel"), 1)

        shocked = self.market.bump(CURVE, BP)
        child = run.fork({"market": shocked})
        self.assertIs(child["geometry"], run["geometry"])
        self.assertIn("kernel", child.pending("par_coupon"))
        fresh = program.price(shocked, ["par_coupon"])
        np.testing.assert_array_equal(child["par_coupon"], fresh.get("par_coupon"))
        self.assertNotEqual(child["pv"][0], base[0])
        np.testing.assert_array_equal(run["pv"], base)

    def test_coupon_and_risk_share_adjoint_only_when_backend_allows(self):
        program = LegPricer().compile([self._swap()], backend=Backend.Numpy)
        engine = program.prepare(self.market, backend=Backend.Numba)
        names = ["pv", "annuity", "par_coupon", "dv01", "zero_ladder"]
        with (
            patch.object(engine, "value_and_grad", wraps=engine.value_and_grad) as adjoint,
            patch.object(program, "reprice", wraps=program.reprice) as reprice,
        ):
            fused = program.price(self.market, names, backend=Backend.Numba)
            adjoint.assert_called_once()
            reprice.assert_not_called()
            adjoint.reset_mock()
            separate = program.price(self.market, names)
            adjoint.assert_called_once()
            reprice.assert_called_once()
        self.assertEqual(list(fused.extras), ["annuity", "dv01", "par_coupon", "zero_ladder"])
        for name in ("pv", "par_coupon", "annuity", "dv01"):
            np.testing.assert_allclose(fused.get(name), separate.get(name), rtol=1e-11, atol=1e-12)

    def test_a_coupon_change_after_another_edit_still_applies(self):
        # regression: on the old flat leg, an earlier replace froze the coupon the pricer read
        fixed = self._swap().receive_leg
        leg = fixed.replace(principal=dataclasses.replace(fixed.principal, exchange=PrincipalExchange.Final))
        self.assertEqual(leg.coupon, fixed.coupon)
        self.assertEqual(leg.replace(coupon=FixedCoupon(0.05)).fixed_rate, 0.05)


class TestDv01(UnitTest):

    def setUp(self):
        self.as_of = Date(2026, 6, 1)
        self.market = _market(self.as_of)
        self.swap = FixedFloatSwap(
            notional=10e6, rate_index="USD.SOFR.1D", fixed_rate=0.04, tenor="5Y", as_of=self.as_of
        )

    def _bumped(self, instrument, measure):
        up = instrument(self.market.bump(CURVE, BP), [measure]).get(measure)
        down = instrument(self.market.bump(CURVE, -BP), [measure]).get(measure)
        return (up - down) / 2.0

    def test_swap_dv01_matches_a_parallel_bump_and_the_ladder(self):
        result = self.swap(self.market, ["dv01", "zero_ladder"])
        np.testing.assert_allclose(result.get("dv01"), self._bumped(self.swap, "pv"), rtol=1e-6)
        np.testing.assert_allclose(
            result.get("dv01"), result.get("zero_ladder").block(CURVE).sum(axis=1) * BP, rtol=1e-12
        )
        self.assertLess(result.get("dv01")[0], 0.0)   # receiving fixed loses when rates rise

    def test_curve_setting_picks_the_block(self):
        default = self.swap(self.market, ["dv01"]).get("dv01")
        # discounting is the SOFR curve under another key, so it reports under the same block
        np.testing.assert_allclose(self.swap(self.market, ["dv01"], curve="USD.STDCSA").get("dv01"), default)
        with self.assertRaises(KeyError):
            self.swap(self.market, ["dv01"], curve="USD.NOPE.1D")

    def test_default_curve_groups_are_lazy_and_shared_across_markets(self):
        program = compile_instruments([self.swap], backend=Backend.Numba)
        shocked = self.market.bump(CURVE, 0.005)
        with patch("quant_toolkit.finance.pricing.pricers.base.curve_rows", wraps=curve_rows) as group:
            program.price(self.market, ["zero_ladder"])
            explicit = program.price(self.market, ["dv01"], curve=CURVE)
            group.assert_not_called()
            base = program.price(self.market, ["dv01", "gamma_1bp"])
            moved = program.price(shocked, ["dv01"])
            group.assert_called_once_with(program.inputs)
        np.testing.assert_array_equal(base.get("dv01"), explicit.get("dv01"))
        self.assertNotEqual(moved.get("dv01")[0], base.get("dv01")[0])
        np.testing.assert_array_equal(moved.get("dv01"), program.price(shocked, ["dv01"], curve=CURVE).get("dv01"))

    def test_mixed_positions_keep_ambiguous_basis_out_of_default_curve_groups(self):
        deposit = Deposit(notional=1e6, rate=0.05, tenor="3M", as_of=self.as_of)
        basis = BasisSwap(
            receive_index=CURVE, pay_index="USD.FEDFUND.1D", spread_on="pay", notional=1e6, as_of=self.as_of, tenor="5Y"
        )
        program = LegPricer().compile([self.swap, basis, deposit, self.swap])
        self.assertEqual(position_curves(program.inputs), [CURVE, None, "USD.STDCSA", CURVE])
        groups = curve_rows(program.inputs)
        np.testing.assert_array_equal(groups[CURVE], [0, 3])
        np.testing.assert_array_equal(groups["USD.STDCSA"], [2])

    def test_unknown_setting_raises(self):
        with self.assertRaisesRegex(TypeError, "curve"):
            self.swap(self.market, ["dv01"], crv=CURVE)

    def test_fixed_only_instrument_reports_against_its_discount_curve(self):
        deposit = Deposit(notional=1e6, rate=0.05, tenor="3M", as_of=self.as_of)
        np.testing.assert_allclose(
            deposit(self.market, ["dv01"]).get("dv01"), self._bumped(deposit, "pv"), rtol=1e-6
        )

    def test_swaption_and_future_answer_dv01(self):
        option = Swaption(notional=1e6, strike=0.04, expiry="1Y", swap_tenor="5Y", as_of=self.as_of)
        np.testing.assert_allclose(option(self.market, ["dv01"]).get("dv01"), self._bumped(option, "pv"), rtol=1e-5)
        future = SofrFuture.from_contract_month(contract="SR3", month="U26", as_of=self.as_of, entry_price=96.0)
        np.testing.assert_allclose(future(self.market, ["dv01"]).get("dv01"), self._bumped(future, "pnl"), rtol=1e-5)

    def test_product_gradient_pins_and_primal_reuse(self):
        option = Swaption(notional=1e6, strike=0.04, expiry="1Y", swap_tenor="5Y", as_of=self.as_of)
        future = SofrFuture.from_contract_month(contract="SR3", month="U26", as_of=self.as_of, entry_price=96.0)
        for product, measure in ((option, "pv"), (future, "pnl")):
            with self.subTest(measure=measure):
                expected = self._bumped(product, measure)
                program = compile_instruments([product], backend=Backend.Numba)
                engine = program.program.prepare(self.market)
                with (
                    patch.object(engine, "value_and_grad", wraps=engine.value_and_grad) as gradient,
                    patch.object(engine, "reprice", wraps=engine.reprice) as reprice,
                ):
                    result = program.price(self.market, [measure, "dv01", "zero_ladder"])
                    gradient.assert_called_once()
                    reprice.assert_not_called()
                self.assertEqual(result.gradient_backend, Backend.Numba)
                np.testing.assert_allclose(result.get("dv01"), expected, rtol=1e-5)
                numerical = compile_instruments([product], gradient_backend=Backend.Numpy)
                with self.assertWarnsRegex(RuntimeWarning, "finite differences"):
                    result = numerical.price(self.market, [measure, "dv01", "zero_ladder"])
                self.assertEqual(result.gradient_backend, Backend.Numpy)
                self.assertEqual(result.gradient_method, "finite_difference")
                self.assertEqual(numerical.risk(self.market).gradient_backend, Backend.Numpy)
                # Price bumps include third-order terms at the 1bp step.
                np.testing.assert_allclose(result.get("dv01"), expected, rtol=1e-5)

    def test_template_re_expresses_risk_and_leaves_the_rest_alone(self):
        from quant_toolkit.finance.pricing.calibration import Quote, swap_helper
        from quant_toolkit.finance.pricing.risk import RiskEngine
        from quant_toolkit.finance.pricing.risk.template import QuoteRisk, RiskTemplate

        helpers = [swap_helper(rate=0.0, tenor=t, as_of=self.as_of) for t in ("1Y", "3Y", "7Y", "12Y")]
        for h in helpers:
            h.quote = Quote(float(h.implied(self.market)), h.quote.kind)
        template = RiskTemplate.identity(helpers, name="par 1Y-12Y")

        plain = self.swap(self.market, ["pv", "pv01", "dv01", "zero_ladder"])
        viewed = self.swap(self.market, ["pv", "pv01", "dv01", "zero_ladder"], template=template)
        self.assertEqual(viewed.pv, plain.pv)                                  # a template changes no PV
        np.testing.assert_array_equal(viewed.get("pv01"), plain.get("pv01"))

        ladder = viewed.get("zero_ladder")
        self.assertIsInstance(ladder, QuoteRisk)
        expected = RiskEngine(self.swap._compiled_program(), self.market, template=template).quote_risk()
        np.testing.assert_allclose(ladder.values, expected.values, rtol=1e-12)
        np.testing.assert_allclose(ladder.unexplained, expected.unexplained, atol=1e-9)

        self.assertEqual(viewed.get("dv01").shape, (1,))                       # a number per position
        np.testing.assert_allclose(viewed.get("dv01"), ladder.dv01.sum(axis=1), rtol=1e-12)
        self.assertLess(viewed.get("dv01")[0], 0.0)
        # a bound template is accepted too, and gives the same answer
        bound = template.bind(self.market)
        np.testing.assert_allclose(
            self.swap(self.market, ["dv01"], template=bound).get("dv01"), viewed.get("dv01"), rtol=1e-12
        )


class TestParallelGamma(UnitTest):

    def setUp(self):
        self.as_of = Date(2026, 6, 1)
        self.market = _market(self.as_of)
        self.swap = FixedFloatSwap(
            notional=10e6, rate_index="USD.SOFR.1D", fixed_rate=0.04, tenor="5Y", as_of=self.as_of
        )
        self.option = Swaption(notional=10e6, strike=0.046, expiry="1Y", swap_tenor="5Y", as_of=self.as_of)

    def test_product_graphs_share_one_gradient_and_fork_only_for_gamma(self):
        future = SofrFuture.from_contract_month(contract="SR3", month="U26", as_of=self.as_of, entry_price=96.0)
        for instrument, forward, graph, field in (
            (self.swap, LEG_GRAPH, ADJOINT_LEG_GRAPH, "pv"),
            (self.option, SWAPTION_GRAPH, ADJOINT_SWAPTION_GRAPH, "vega"),
            (future, FUTURES_GRAPH, ADJOINT_FUTURES_GRAPH, "price"),
        ):
            with self.subTest(type(instrument).__name__):
                program = compile_instruments([instrument], backend=Backend.Numba)
                self.assertEqual(program.measures, frozenset(graph.measures))
                self.assertNotIn("adjoint", forward.closure("kernel"))
                run = graph.run(program, self.market, profile=True)
                base = run.get(field, "dv01")
                self.assertNotIn("zero_ladder", [event.key for event in run.events])
                run.get("zero_ladder", "gamma_ladder", "gamma_1bp")
                keys = [event.key for event in run.events if event.parent_id is None]
                for key in ("adjoint", "pillar_gradient", "reported_gradient", "curve_groups", "parallel_gamma"):
                    self.assertEqual(keys.count(key), 1)
                children = [event for event in run.events if event.parent_id is not None and event.key == "adjoint"]
                self.assertEqual(len(children), 2)
                np.testing.assert_array_equal(base[field], forward.run(program, self.market)[field])
                np.testing.assert_allclose(run["gamma_ladder"].values.sum(axis=1), run["gamma_1bp"], rtol=1e-12)
                changed = self.market.bump(CURVE, 1e-3)
                fork = run.fork({"market": changed})
                self.assertIn("adjoint", fork.pending("dv01"))
                np.testing.assert_array_equal(fork["dv01"], program.price(changed, ["dv01"]).get("dv01"))
                self.assertIs(run["dv01"], base["dv01"])

    def test_template_fork_reuses_gradient_and_transforms_quotes_once(self):
        program = compile_instruments([self.swap], backend=Backend.Numba)
        base = ADJOINT_LEG_GRAPH.run(program, self.market, profile=True)
        pillar = base["zero_ladder"]
        quoted = base.fork({"settings": {"template": self._template()}})
        quoted.get("dv01", "zero_ladder", "gamma_1bp", "gamma_ladder")
        self.assertIs(quoted["adjoint"], base["adjoint"])
        self.assertIs(base["zero_ladder"], pillar)
        self.assertIs(quoted["reported_gradient"], quoted["zero_ladder"])
        np.testing.assert_allclose(quoted["dv01"], quoted["zero_ladder"].values.sum(axis=1) * BP, rtol=1e-12)

    def test_gamma_1bp_is_the_change_in_dv01_per_bp(self):
        for instrument in (self.swap, self.option):
            with self.subTest(type(instrument).__name__):
                result = instrument(self.market, ["dv01", "gamma_1bp", "gamma_ladder"])
                up = instrument(self.market.bump(CURVE, BP), ["dv01"]).get("dv01")
                down = instrument(self.market.bump(CURVE, -BP), ["dv01"]).get("dv01")
                np.testing.assert_allclose(result.get("gamma_1bp"), (up - down) / 2.0, rtol=1e-3)
                np.testing.assert_allclose(
                    result.get("gamma_ladder").block(CURVE).sum(axis=1), result.get("gamma_1bp"), rtol=1e-12
                )

    def test_second_order_explain_of_a_parallel_move(self):
        m = 25.0   # bp
        result = self.option(self.market, ["pv", "dv01", "gamma_1bp"])
        actual = self.option(self.market.bump(CURVE, m * BP), ["pv"]).get("pv") - result.get("pv")
        first = result.get("dv01") * m
        second = first + 0.5 * result.get("gamma_1bp") * m * m
        self.assertLess(abs(second[0] - actual[0]), 0.2 * abs(first[0] - actual[0]))   # gamma closes most of the gap

    def test_reconciles_with_the_engine_cross_gamma(self):
        from quant_toolkit.finance.pricing.risk import RiskEngine

        matrix = RiskEngine(self.swap._compiled_program(), self.market).gamma(CURVE)   # 0.5 * H * bp**2, one swap
        np.testing.assert_allclose(self.swap(self.market, ["gamma_1bp"]).get("gamma_1bp")[0], 2.0 * matrix.sum(), rtol=1e-5)

    def test_swaption_curve_gamma_is_not_its_forward_gamma(self):
        result = self.option(self.market, ["gamma", "gamma_1bp"])
        self.assertGreater(result.get("gamma_1bp")[0], 0.0)         # long option: long curve gamma
        self.assertNotAlmostEqual(result.get("gamma")[0], result.get("gamma_1bp")[0])

    def test_bad_step_is_refused(self):
        with self.assertRaisesRegex(ValueError, "gamma_step"):
            self.swap(self.market, ["gamma_1bp"], gamma_step=0.0)

    def _template(self):
        from quant_toolkit.finance.pricing.calibration import Quote, swap_helper
        from quant_toolkit.finance.pricing.risk.template import RiskTemplate

        helpers = [swap_helper(rate=0.0, tenor=t, as_of=self.as_of) for t in ("1Y", "3Y", "7Y", "12Y")]
        for h in helpers:
            h.quote = Quote(float(h.implied(self.market)), h.quote.kind)
        return RiskTemplate.identity(helpers, name="par 1Y-12Y")

    def _quotes_moved(self, bound, size):
        market = self.market
        for k in range(len(bound.template.instruments)):
            market = bound.apply(market, k, size)
        return market

    def test_quote_gamma_frozen_is_the_hessian_through_the_template(self):
        from quant_toolkit.finance.pricing.risk import RiskEngine
        from quant_toolkit.finance.pricing.risk.template import QuoteRisk

        bound = self._template().bind(self.market)
        result = self.swap(self.market, ["dv01", "gamma_1bp", "gamma_ladder"], template=bound)
        matrix = RiskEngine(self.swap._compiled_program(), self.market).gamma(CURVE)   # 0.5 * H * bp**2
        move = bound.transfer.sum(axis=1)                                             # pillar move per unit of all quotes
        np.testing.assert_allclose(result.get("gamma_1bp")[0], 2.0 * move @ matrix @ move, rtol=1e-4)
        ladder = result.get("gamma_ladder")
        self.assertIsInstance(ladder, QuoteRisk)
        np.testing.assert_allclose(ladder.values.sum(axis=1), result.get("gamma_1bp"), rtol=1e-12)

    def test_quote_gamma_rebound_is_the_change_in_quote_dv01(self):
        template = self._template()
        bound = template.bind(self.market)
        for instrument in (self.swap, self.option):
            with self.subTest(type(instrument).__name__):
                rebound = instrument(self.market, ["gamma_1bp"], template=bound, rebind_template=True).get("gamma_1bp")
                up = instrument(self._quotes_moved(bound, BP), ["dv01"], template=template).get("dv01")
                down = instrument(self._quotes_moved(bound, -BP), ["dv01"], template=template).get("dv01")
                np.testing.assert_allclose(rebound, (up - down) / 2.0, rtol=1e-3)
                frozen = instrument(self.market, ["gamma_1bp"], template=bound).get("gamma_1bp")
                self.assertTrue(np.isfinite(frozen).all())
                self.assertNotEqual(float(frozen[0]), float(rebound[0]))   # the map's curvature is a real term
