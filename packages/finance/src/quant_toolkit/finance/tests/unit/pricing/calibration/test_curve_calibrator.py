"""CurveCalibrator unit tests.

Round-trip: build a synthetic 'true' curve whose nodes sit exactly on the calibration
pillars, generate each instrument's quote from it, then calibrate from an empty market (the target
also serving as the ``USD.STDCSA`` discount curve) and recover the true node DFs.  Also: reprice consistency, global-vs-bootstrap agreement,
validation failures, explicit market composition, and that the input market is never mutated.
"""

from typing import ClassVar
from unittest.mock import patch

import numpy as np
import pytest

from quant_toolkit.common.math.interpolation import Linear
from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.markets import HistoricalFixings
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import CurveInterpolator, YieldCurve, ZeroCurve
from quant_toolkit.finance.pricing.types import Backend
from quant_toolkit.finance.pricing.calibration import (
    LOCAL_INTERPOLATORS,
    Bootstrapper,
    CurveCalibrator,
    CurveDefinition,
    GlobalSolver,
    Quote,
    deposit_helper,
    fra_helper,
    futures_helper,
    spread_helper,
    swap_helper,
)

CURVE = "USD.SOFR.1D"


def _helpers(as_of: Date):
    return [
        deposit_helper(rate=0.0, tenor="1M", as_of=as_of),
        deposit_helper(rate=0.0, tenor="3M", as_of=as_of),
        deposit_helper(rate=0.0, tenor="6M", as_of=as_of),
        fra_helper(rate=0.0, start="6M", end="12M", as_of=as_of),
        swap_helper(rate=0.0, tenor="2Y", as_of=as_of),
        swap_helper(rate=0.0, tenor="3Y", as_of=as_of),
        swap_helper(rate=0.0, tenor="5Y", as_of=as_of),
        swap_helper(rate=0.0, tenor="10Y", as_of=as_of),
    ]


@pytest.mark.calibration
class TestCurveCalibrator(UnitTest):

    def setUp(self):
        self.as_of = Date(2026, 6, 1)
        self.origin = np.datetime64("2026-06-01", "D")
        self.helpers = _helpers(self.as_of)

        # True curve: nodes exactly on the calibration pillars so recovery is machine-clean.
        pillars = sorted(h.pillar_date for h in self.helpers)
        nd = np.array([self.origin, *pillars], dtype="datetime64[D]")
        t = (nd.astype(np.int64) - self.origin.astype(np.int64)) / 365.0
        z = np.interp(t, [0.0, t[-1]], [0.03, 0.05])  # upward-sloping 3% -> 5%
        dfs = np.exp(-z * t)
        dfs[0] = 1.0
        self.true_nd = nd
        self.true = ZeroCurve((nd.astype(np.int64) - self.origin.astype(np.int64)).astype(np.float64), dfs)

        sofr = YieldCurve.from_registry(self.origin, self.true, key="USD.SOFR.1D")
        true_mkt = MarketContext(as_of=self.as_of, curves={sofr.name: sofr, "USD.STDCSA": sofr})

        # Quotes generated from the true curve.
        for h in self.helpers:
            h.quote = Quote(h.implied(true_mkt), h.quote.kind)

        self.base = MarketContext(as_of=self.as_of)
        self.defn = CurveDefinition("USD.SOFR.1D", CurveInterpolator.LogLinearDF, discount_keys=("USD.STDCSA",))

    def test_round_trip_recovers_true_dfs(self):
        res = CurveCalibrator(self.helpers, GlobalSolver(), self.defn).calibrate(self.base)
        # Calibrated nodes coincide with the true nodes → compare DFs directly.
        np.testing.assert_allclose(res.zero_curve.dfs, self.true.dfs, atol=1e-9)
        self.assertEqual(res.origin, self.origin)

    def test_global_solve_shares_one_adjoint_per_trial(self):
        from quant_toolkit.finance.pricing.calibration import batch
        from quant_toolkit.finance.pricing.risk.jacobian import QuoteJacobian

        with (
            patch.object(batch, "compile_swap_quotes", wraps=batch.compile_swap_quotes) as compile_swaps,
            patch.object(QuoteJacobian, "evaluate", autospec=True, side_effect=QuoteJacobian.evaluate) as evaluate,
        ):
            fit = CurveCalibrator(self.helpers, GlobalSolver(), self.defn).calibrate(self.base, jacobian=True)
        compile_swaps.assert_called_once()
        self.assertEqual(evaluate.call_count, fit.solver_result.iterations)
        self.assertIs(fit.jacobian, fit.solver_result.residual_jacobian)

    def test_diagnostics_use_the_solver_jacobian_without_requesting_quote_risk(self):
        fit = CurveCalibrator(self.helpers, GlobalSolver(), self.defn).calibrate(self.base)
        self.assertIsNone(fit.jacobian)
        self.assertEqual(fit.diagnostics.rank, len(self.helpers))
        self.assertEqual(fit.diagnostics.warnings, ())
        self.assertAlmostEqual(fit.diagnostics.condition, np.linalg.cond(fit.solver_result.residual_jacobian))
        self.assertIn("Jacobian rank 8/8", fit.report())

    def test_bootstrap_only_diagnoses_an_explicit_jacobian(self):
        calibrator = CurveCalibrator(self.helpers, Bootstrapper(), self.defn, warn_condition=1.0)
        self.assertIsNone(calibrator.calibrate(self.base).diagnostics)
        fit = calibrator.calibrate(self.base, jacobian=True)
        self.assertAlmostEqual(fit.diagnostics.condition, np.linalg.cond(fit.jacobian))
        self.assertIn("ill-conditioned", fit.diagnostics.warnings[0])
        self.assertIn(fit.diagnostics.warnings[0], fit.report())

    def test_residuals_are_zero(self):
        res = CurveCalibrator(self.helpers, GlobalSolver(), self.defn).calibrate(self.base)
        self.assertLess(np.abs(res.residuals).max(), 1e-10)

    def test_report_tracks_sorted_quotes_and_shared_funding(self):
        result = CurveCalibrator(self.helpers[::-1], GlobalSolver(), self.defn).calibrate(self.base)
        self.assertEqual(result.target, CURVE)
        self.assertEqual(result.dependencies, ())  # STDCSA aliases the target
        np.testing.assert_array_equal([row.pillar_date for row in result.rows], result.pillar_dates)
        np.testing.assert_array_equal([row.quote for row in result.rows], [h.quote.value for h in self.helpers])
        np.testing.assert_allclose([row.residual_bp for row in result.rows], 1e4 * result.residuals, atol=1e-11)
        self.assertEqual(result.rows[0].discount_keys, ())
        self.assertEqual(result.rows[-1].discount_keys, ("USD.STDCSA",))
        self.assertIn("GlobalSolver", result.report())
        self.assertIn("Residual (bp)", result.report())

    def test_mixed_batch_matches_scalar_residuals_across_markets(self):
        from quant_toolkit.finance.pricing.calibration.batch import QuoteBatch

        market = MarketContext(
            self.as_of, {CURVE: self.true, "USD.STDCSA": self.true, "USD.FEDFUND.1D": self.true + 0.001}
        )
        helpers = [
            self.helpers[-1],
            futures_helper(price=96, contract="SR3", month="Z26", as_of=self.as_of, convexity=0.0002),
            self.helpers[0],
            spread_helper(spread=0.001, tenor="7Y", rate_index=CURVE, over="FEDFUND", as_of=self.as_of),
            futures_helper(
                price=96,
                contract="SR1",
                month="U26",
                as_of=self.as_of,
                convexity=lambda trial: trial[CURVE].zero_curve.params[0] * 0.01,
            ),
            self.helpers[3],
            self.helpers[-2],
        ]
        batch = QuoteBatch(helpers)
        for trial in (market, market.bump(CURVE, 0.001)):
            actual = batch.residuals(trial)
            np.testing.assert_allclose(actual, [h.residual(trial) for h in helpers], atol=1e-14, rtol=0)

    def test_partly_fixed_sr3_recovers_remaining_forward(self):
        # March IMM to June IMM. Weekday fixings accrue through the following business day.
        dates = np.arange("2026-03-18", "2026-06-01", dtype="datetime64[D]")
        starts = dates[np.is_busday(dates)]
        history = HistoricalFixings(dates=starts, values=np.full(starts.size, 0.03))
        curve = YieldCurve.build(
            np.array([self.origin, "2026-06-17"], dtype="datetime64[D]"),
            np.exp(-0.045 * np.array([0, 16]) / 365),
            key=CURVE,
            historical_fixings=history,
        )
        market = MarketContext(self.as_of, {CURVE: curve, "USD.STDCSA": curve})
        realized = np.prod(1 + 0.03 * np.diff(np.append(starts, self.origin)).astype(float) / 360)
        projected = np.exp(0.04 * 16 / 365)
        quote = (realized * projected - 1) * 360 / 91 + 0.0002
        helper = futures_helper(
            price=100 * (1 - quote), contract="SR3", month="H26", as_of=self.as_of, convexity=0.0002
        )
        result = CurveCalibrator([helper], GlobalSolver(), self.defn).calibrate(market)
        self.assertAlmostEqual(result.zero_curve.params[0], 0.04, delta=1e-10)
        self.assertAlmostEqual(helper.implied(result.market), quote, delta=1e-12)

    def test_invalid_curve_roles_and_missing_quotes_fail_before_solving(self):
        unrelated = swap_helper(rate=0.04, as_of=self.as_of, target="USD.FEDFUND.1D")
        with self.assertRaisesRegex(ValueError, "does not read target"):
            CurveCalibrator([unrelated], GlobalSolver(), CurveDefinition(unrelated.curve)).calibrate(self.base)
        with self.assertRaisesRegex(KeyError, "discount.*USD.STDCSA"):
            CurveCalibrator(self.helpers, GlobalSolver(), CurveDefinition(CURVE)).calibrate(self.base)
        missing = deposit_helper(rate=np.nan, tenor="1M", as_of=self.as_of)
        with self.assertRaisesRegex(ValueError, "finite"):
            CurveCalibrator([missing], GlobalSolver(), self.defn).calibrate(self.base)

    def test_global_and_bootstrap_agree(self):
        rg = CurveCalibrator(self.helpers, GlobalSolver(), self.defn).calibrate(self.base)
        rb = CurveCalibrator(self.helpers, Bootstrapper(), self.defn).calibrate(self.base)
        np.testing.assert_allclose(rg.zero_curve.dfs, rb.zero_curve.dfs, atol=1e-9)

    def test_result_is_explicitly_composed_and_input_is_untouched(self):
        res = CurveCalibrator(self.helpers, GlobalSolver(), self.defn).calibrate(self.base)
        yield_curve = YieldCurve.from_registry(res.origin, res.zero_curve, key="USD.SOFR.1D")
        out = self.base.with_curve(yield_curve)
        self.assertIs(out[CURVE].zero_curve, res.zero_curve)
        # Calibration returns mathematical state and never mutates the input market.
        self.assertNotIn(CURVE, self.base)

    def test_named_local_interpolators(self):
        local = {CurveInterpolator.LogLinearDF, CurveInterpolator.RateLinear}
        self.assertEqual(LOCAL_INTERPOLATORS, local)
        for scheme in CurveInterpolator:
            with self.subTest(scheme=scheme):
                self.assertIs(scheme.is_local, scheme in local)
                self.assertIs(CurveDefinition(CURVE, scheme).is_local, scheme.is_local)

    def test_bootstrap_uses_declared_locality(self):
        class LocalScheme:
            is_local: ClassVar[bool] = True
            fit = Linear().fit

        defn = CurveDefinition(CURVE, LocalScheme(), discount_keys=("USD.STDCSA",))
        self.assertTrue(defn.is_local)
        result = CurveCalibrator(self.helpers, Bootstrapper(), defn).calibrate(self.base)
        np.testing.assert_allclose(result.zero_curve.dfs, self.true.dfs, atol=1e-9)

    def test_bootstrap_rejects_global_interpolator(self):
        defn = CurveDefinition("USD.SOFR.1D", CurveInterpolator.LogCubicDF, discount_keys=("USD.STDCSA",))
        self.assertFalse(defn.is_local)
        with self.assertRaisesRegex(ValueError, "requires a local interpolator"):
            CurveCalibrator(self.helpers, Bootstrapper(), defn).calibrate(self.base)

    def test_duplicate_pillars_raise(self):
        dup = [
            swap_helper(rate=0.0, tenor="5Y", as_of=self.as_of),
            swap_helper(rate=0.0, tenor="5Y", as_of=self.as_of),
        ]
        for h in dup:
            h.quote = Quote(0.04, h.quote.kind)
        with self.assertRaises(ValueError):
            CurveCalibrator(dup, GlobalSolver(), self.defn).calibrate(self.base)

    def test_wrong_target_name_raises(self):
        defn = CurveDefinition("USD.FEDFUND.1D", CurveInterpolator.LogLinearDF, discount_keys=("USD.STDCSA",))
        with self.assertRaises(ValueError):
            CurveCalibrator(self.helpers, GlobalSolver(), defn).calibrate(self.base)

    def test_empty_instruments_raise(self):
        with self.assertRaises(ValueError):
            CurveCalibrator([], GlobalSolver(), self.defn).calibrate(self.base)

    def test_jax_jacobian_rejects_non_loglinear_interpolation_up_front(self):
        # The JAX curve model only supports LogLinearDF; the guard must fire before any
        # jax import / tracing, with a message naming the offending interpolator.
        defn = CurveDefinition("USD.SOFR.1D", CurveInterpolator.RateLinear, discount_keys=("USD.STDCSA",))
        with self.assertRaises(NotImplementedError) as ctx:
            CurveCalibrator(self.helpers, GlobalSolver(), defn).calibrate(
                self.base, jacobian=True, jacobian_backend=Backend.Jax
            )
        self.assertIn("RateLinear", str(ctx.exception))

    def test_calibration_can_pin_a_numerical_jacobian(self):
        calibrator = CurveCalibrator(self.helpers, GlobalSolver(), self.defn)
        native = calibrator.calibrate(self.base, jacobian=True)
        with self.assertWarnsRegex(RuntimeWarning, "finite differences"):
            numerical = calibrator.calibrate(self.base, jacobian=True, jacobian_backend=Backend.Numpy)
        # Same tolerance as the independent implied-quote bumps below.
        np.testing.assert_allclose(numerical.jacobian, native.jacobian, rtol=1e-6, atol=1e-8)

    def test_numba_jacobian_on_any_scheme_matches_finite_differences(self):
        # The Numba adjoint consumes the curve's exact affine map, so the calibration
        # Jacobian is available for every scheme, not only LogLinearDF.
        h = 1e-6
        for scheme in (CurveInterpolator.RateLinear, CurveInterpolator.LogCubicDF, CurveInterpolator.RateCubic):
            with self.subTest(scheme=scheme.name):
                defn = CurveDefinition("USD.SOFR.1D", scheme, discount_keys=("USD.STDCSA",))
                res = CurveCalibrator(self.helpers, GlobalSolver(), defn).calibrate(self.base, jacobian=True)
                helpers = sorted(self.helpers, key=lambda hp: hp.pillar_date)
                zc = res.zero_curve
                t, z0 = zc.x[1:] / 365.0, zc.node_zero_rates
                fd = np.empty_like(res.jacobian)
                for k in range(z0.size):
                    e = np.zeros(z0.size)
                    e[k] = h
                    cols = []
                    for z in (z0 + e, z0 - e):
                        curve = zc.with_dfs(np.concatenate([[1.0], np.exp(-z * t)]))
                        mkt = defn.bind(self.base, curve)
                        cols.append(np.array([hp.implied(mkt) for hp in helpers]))
                    fd[:, k] = (cols[0] - cols[1]) / (2.0 * h)
                # The affine map is exact (to 1e-18); the finite difference is not: under a global
                # cubic each refit carries ~1e-16 of spline roundoff, which the 2h divisor turns
                # into ~5e-11 on a far-pillar coupling of size ~1e-6.  Hence the absolute floor.
                np.testing.assert_allclose(res.jacobian, fd, rtol=1e-6, atol=1e-8)

    def test_rate_linear_calibrates_without_jacobian(self):
        defn = CurveDefinition("USD.SOFR.1D", CurveInterpolator.RateLinear, discount_keys=("USD.STDCSA",))
        res = CurveCalibrator(self.helpers, GlobalSolver(), defn).calibrate(self.base)
        self.assertLess(np.abs(res.residuals).max(), 1e-10)


@pytest.mark.calibration
class TestWithCurve(UnitTest):

    def setUp(self):
        self.as_of = Date(2026, 6, 1)
        self.origin = np.datetime64("2026-06-01", "D")
        x = np.array([0.0, 731.0])
        self.c1 = ZeroCurve(x, np.array([1.0, 0.92]))
        self.c2 = ZeroCurve(x, np.array([1.0, 0.95]))
        sofr = YieldCurve.from_registry(self.origin, self.c1, key="USD.SOFR.1D")
        self.mkt = MarketContext(as_of=self.as_of, curves={sofr.name: sofr, "USD.STDCSA": sofr}, vols=object())

    def test_with_curve_rebinds_and_leaves_original_intact(self):
        replacement = self.mkt[CURVE].with_zero_curve(self.c2)
        out = self.mkt.with_curve(replacement)
        self.assertIs(out[CURVE].zero_curve, self.c2)
        self.assertIs(self.mkt[CURVE].zero_curve, self.c1)  # original unchanged
        # vols remain shared by reference; curve composition preserves curve-owned fixings.
        self.assertIs(out.vols, self.mkt.vols)

    def test_with_curve_binds_new_name(self):
        fedfund = YieldCurve.from_registry(self.origin, self.c2, key="USD.FEDFUND.1D")
        out = self.mkt.with_curve(fedfund)
        self.assertIs(out["USD.FEDFUND.1D"].zero_curve, self.c2)
        self.assertNotIn("USD.FEDFUND.1D", self.mkt)


@pytest.mark.calibration
class TestCalibrateTheOwnedLeaf(UnitTest):
    """A registered key is calibrated in place: the atom it owns is solved, everything else held."""


    TERM1M = "USD.CME-TERM-SOFR.1M"
    TERM6M = "USD.CME-TERM-SOFR.6M"

    def setUp(self):
        from quant_toolkit.finance.markets.curves import bp

        from quant_toolkit.finance.markets.curves import dates_to_x

        self.as_of = Date(2026, 6, 1)
        self.origin = np.datetime64("2026-06-01", "D")

        def helpers_for(rate_index, tenors):
            return [swap_helper(rate=0.0, tenor=t, as_of=self.as_of, rate_index=rate_index) for t in tenors]

        self.ois = helpers_for("USD.SOFR.1D", ("1Y", "2Y", "3Y", "5Y", "10Y"))
        self.basis_1m = helpers_for("USD.CME-TERM-SOFR.1M", ("1Y", "2Y", "3Y", "5Y"))
        self.basis_6m = helpers_for("USD.CME-TERM-SOFR.6M", ("2Y", "5Y"))
        # the "true" SOFR curve sits on the OIS pillars, so a log-linear fit can recover it exactly
        pillars = np.array(sorted(h.pillar_date for h in self.ois), dtype="datetime64[D]")
        x = np.concatenate([[0.0], dates_to_x(self.origin, pillars)])
        z = np.array([0.0, 0.035, 0.037, 0.039, 0.041, 0.044])
        dfs = np.exp(-z * x / 365.0)
        dfs[0] = 1.0
        self.sofr = ZeroCurve(x, dfs)
        # the "true" market: 1M term SOFR is SOFR + 10bp, 6M is 1M + 5bp, both flat spreads
        truth = MarketContext(self.as_of)
        truth[CURVE] = self.sofr
        truth["USD.STDCSA"] = self.sofr
        truth[self.TERM1M] = truth[CURVE].zero_curve + 10 * bp
        truth[self.TERM6M] = truth[self.TERM1M].zero_curve + 5 * bp
        self.truth = truth.freeze()
        for h in (*self.ois, *self.basis_1m, *self.basis_6m):
            h.quote = Quote(h.implied(self.truth), h.quote.kind)

    def _sequential(self):
        ois = CurveCalibrator(
            self.ois,
            GlobalSolver(),
            CurveDefinition(CURVE, CurveInterpolator.LogLinearDF, discount_keys=("USD.STDCSA",)),
        ).calibrate(MarketContext(self.as_of))
        market = MarketContext(self.as_of, ois.market)  # a mutable copy to assemble on
        defn_1m = CurveDefinition(self.TERM1M)
        market[self.TERM1M] = market[CURVE].zero_curve + defn_1m.flat_on_pillars(market, self.basis_1m)
        one_m = CurveCalibrator(self.basis_1m, GlobalSolver(), defn_1m).calibrate(market)
        market = MarketContext(self.as_of, one_m.market)
        defn_6m = CurveDefinition(self.TERM6M)
        market[self.TERM6M] = market[self.TERM1M].zero_curve + defn_6m.flat_on_pillars(market, self.basis_6m)
        six_m = CurveCalibrator(self.basis_6m, GlobalSolver(), defn_6m).calibrate(market)
        return ois, one_m, six_m

    def test_sequential_basis_bootstrap_recovers_the_spreads(self):
        ois, one_m, six_m = self._sequential()
        np.testing.assert_allclose(ois.zero_curve.dfs, self.sofr.dfs, atol=1e-10)
        np.testing.assert_allclose(
            one_m.zero_curve.params, 0.0010, atol=1e-9
        )  # the 1M spread atom: 10bp at every pillar
        np.testing.assert_allclose(six_m.zero_curve.params, 0.0005, atol=1e-9)  # the 6M-over-1M spread: 5bp
        self.assertLess(np.abs(one_m.residuals).max(), 1e-10)
        self.assertLess(np.abs(six_m.residuals).max(), 1e-10)
        final = six_m.market
        self.assertIs(final[self.TERM6M].zero_curve["base"], final[self.TERM1M].zero_curve)  # 6M is still built on the 1M object
        self.assertIs(final[self.TERM1M].zero_curve["base"], final[CURVE].zero_curve)  # ... which is still built on SOFR
        self.assertIs(final["USD.STDCSA"].zero_curve, final[CURVE].zero_curve)
        self.assertTrue(final.frozen)

    def test_basis_jacobian_is_over_the_owned_spread_only(self):
        ois, one_m, _ = self._sequential()
        market = MarketContext(self.as_of, ois.market)
        defn = CurveDefinition(self.TERM1M)
        market[self.TERM1M] = market[CURVE].zero_curve + defn.flat_on_pillars(market, self.basis_1m)
        res = CurveCalibrator(self.basis_1m, GlobalSolver(), defn).calibrate(market, jacobian=True)
        self.assertEqual(res.jacobian.shape, (4, 4))
        helpers = sorted(self.basis_1m, key=lambda h: h.pillar_date)
        h = 1e-6
        fd = np.empty_like(res.jacobian)
        for k in range(4):
            e = np.zeros(4)
            e[k] = h
            up = res.market.with_params(self.TERM1M, res.zero_curve.params + e)
            dn = res.market.with_params(self.TERM1M, res.zero_curve.params - e)
            fd[:, k] = [(hp.implied(up) - hp.implied(dn)) / (2 * h) for hp in helpers]
        np.testing.assert_allclose(res.jacobian, fd, rtol=1e-5, atol=1e-8)

    def test_a_registered_atom_is_recalibrated_in_place_and_its_aliases_follow(self):
        market = MarketContext(
            self.as_of, {CURVE: self.sofr.with_params(self.sofr.params + 0.01), "USD.STDCSA": self.sofr}
        )
        market["USD.STDCSA"] = market[CURVE]  # alias the (wrong) starting curve
        res = CurveCalibrator(self.ois, GlobalSolver(), CurveDefinition(CURVE)).calibrate(market)
        np.testing.assert_allclose(res.zero_curve.dfs, self.sofr.dfs, atol=1e-10)
        self.assertIs(res.market["USD.STDCSA"].zero_curve, res.market[CURVE].zero_curve)
        self.assertIs(res.market[CURVE].zero_curve, res.zero_curve)
        self.assertIs(market[CURVE].zero_curve, market["USD.STDCSA"].zero_curve)  # the input market is untouched

    def test_registered_key_must_own_one_atom_on_the_instrument_pillars(self):
        from quant_toolkit.finance.markets.curves import CompositeCurve, bp

        market = MarketContext(self.as_of, {CURVE: self.sofr, "USD.STDCSA": self.sofr})
        market[self.TERM1M] = market[CURVE].zero_curve + 10 * bp  # one spread node, not one per instrument
        with self.assertRaisesRegex(ValueError, "pillars"):
            CurveCalibrator(self.basis_1m, GlobalSolver(), CurveDefinition(self.TERM1M)).calibrate(market)
        market = MarketContext(self.as_of, {CURVE: self.sofr, "USD.STDCSA": self.sofr})
        market[self.TERM1M] = CompositeCurve(
            {"base": market[CURVE].zero_curve, "a": ZeroCurve.constant(0.001, 365.0), "b": ZeroCurve.constant(0.001, 730.0)}
        )
        with self.assertRaisesRegex(ValueError, "owns 2 atoms"):
            CurveCalibrator(self.basis_1m, GlobalSolver(), CurveDefinition(self.TERM1M)).calibrate(market)
