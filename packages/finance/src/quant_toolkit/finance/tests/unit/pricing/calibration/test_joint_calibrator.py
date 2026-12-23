"""Recovery and isolation for explicit joint curve calibration."""

from dataclasses import replace

import numpy as np
import pytest

from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.pricing.calibration import (
    Bootstrapper,
    CurveCalibrator,
    CurveDefinition,
    GlobalSolver,
    JointCalibrationResult,
    JointCalibrator,
    Quote,
    SolverResult,
    SpreadHelper,
    compile_calibration,
    spread_helper,
    swap_helper,
)
from quant_toolkit.finance.pricing.risk.jacobian import template_jacobian
from quant_toolkit.finance.products import BasisSwap

pytestmark = [pytest.mark.unit, pytest.mark.calibration]
AS_OF = Date(2026, 6, 1)
SOFR = "USD.SOFR.1D"
FED = "USD.FEDFUND.1D"
CSA = "USD.STDCSA"
OIS = CurveDefinition(SOFR, discount_keys=(CSA,))
FUNDS = CurveDefinition(FED)


def _coupled():
    # SOFR is fitted to spreads against Fed Funds. The Fed Funds swaps
    # discount on the SOFR funding alias, so both off-diagonal blocks matter.
    spreads = [
        spread_helper(rate_index=FED, over=SOFR, target=SOFR, spread=0.0, tenor=t, as_of=AS_OF)
        for t in ("1Y", "3Y", "5Y")
    ]
    swaps = [swap_helper(rate_index=FED, rate=0.0, tenor=t, as_of=AS_OF) for t in ("1Y", "5Y")]
    base = MarketContext(AS_OF)
    sofr = OIS.flat_on_pillars(base, spreads).with_params(np.array([0.035, 0.039, 0.043]))
    fed = FUNDS.flat_on_pillars(base, swaps).with_params(np.array([0.033, 0.042]))
    truth = FUNDS.bind(OIS.bind(base, sofr), fed)
    helpers = [swaps[1], spreads[2], swaps[0], spreads[1], spreads[0]]
    for helper in helpers:
        helper.quote = Quote(helper.implied(truth), helper.quote.kind)
    return helpers, truth


def test_program_collapses_only_the_coupled_group():
    helpers, truth = _coupled()
    ust = "USD.UST-OTR.1D"
    extra = spread_helper(rate_index=ust, over=FED, spread=0.0005, tenor="3Y", as_of=AS_OF)
    plan = compile_calibration([extra, *reversed(helpers)], as_of=AS_OF)
    assert plan.groups == ((FED, SOFR), (ust,))
    assert "Joint" in plan.explain()
    assert plan.dependencies[ust] == (FED, SOFR)
    fit = plan.calibrate(jacobian=True)
    assert isinstance(fit.results[SOFR], JointCalibrationResult)
    assert fit.results[FED] is fit.results[SOFR]
    assert fit.diagnostics[SOFR].rank == 5
    assert fit.results[SOFR].jacobian.shape == (5, 5)
    for key in (SOFR, FED):
        np.testing.assert_allclose(fit.market.owned(key)[0].params, truth.owned(key)[0].params, atol=1e-9, rtol=0)
    np.testing.assert_allclose([h.residual(fit.market) for h in [extra, *helpers]], 0.0, atol=1e-10)
    with pytest.raises(ValueError, match="simultaneous solver"):
        compile_calibration(helpers, as_of=AS_OF, solver=Bootstrapper())


def test_coupled_recovery_and_full_jacobian():
    helpers, truth = _coupled()
    base = MarketContext(AS_OF)
    result = JointCalibrator(helpers, [FUNDS, OIS], GlobalSolver()).calibrate(base, jacobian=True)
    assert not base and result.market.frozen
    assert result.market[SOFR].zero_curve is result.market[CSA].zero_curve
    assert result.slices == {FED: slice(0, 2), SOFR: slice(2, 5)}
    assert result.solver_result.converged
    assert SOFR in result.report() and FED in result.report()
    np.testing.assert_allclose(result.residuals, 0, atol=1e-10)
    ordered = sorted(helpers, key=lambda h: (h.curve != FED, h.pillar_date))
    np.testing.assert_array_equal([row.quote for row in result.rows], [h.quote.value for h in ordered])
    jac = result.jacobian
    assert jac is result.solver_result.residual_jacobian
    assert jac.shape == (5, 5)
    assert result.diagnostics.rank == result.diagnostics.n_params == 5
    assert result.diagnostics.condition == pytest.approx(np.linalg.cond(jac), rel=1e-12)
    assert "Jacobian rank 5/5" in result.report()
    assert np.any(abs(jac[:2, 2:]) > 1e-6) and np.any(abs(jac[2:, :2]) > 1e-6)
    for key, block in result.slices.items():
        np.testing.assert_allclose(result.solver_result.x[block], truth.owned(key)[0].params, atol=1e-9, rtol=0)
        # Independent scalar repricing on a 0.01 bp central bump.
        for column in range(block.start, block.stop):
            shift = np.zeros(block.stop - block.start)
            shift[column - block.start] = 1e-6
            up, down = result.market.bump(key, shift), result.market.bump(key, -shift)
            expected = [(h.implied(up) - h.implied(down)) / 2e-6 for h in ordered]
            np.testing.assert_allclose(jac[:, column], expected, rtol=1e-6, atol=1e-8)

    reversed_fit = JointCalibrator(helpers[::-1], [OIS, FUNDS], GlobalSolver()).calibrate(base)
    assert reversed_fit.jacobian is None
    assert reversed_fit.diagnostics.condition == pytest.approx(result.diagnostics.condition, rel=1e-10)
    for key in (SOFR, FED):
        np.testing.assert_allclose(
            reversed_fit.market.owned(key)[0].params, truth.owned(key)[0].params, atol=1e-9, rtol=0
        )


@pytest.mark.parametrize("side", ["pay", "receive"])
def test_basis_quote_gradient_with_zero_coupon_on_the_spread_leg(side):
    helpers, truth = _coupled()
    # SOFR is also the discount curve. Its annuity derivative matters even
    # when the quoted leg itself has zero PV.
    market = truth.with_params(SOFR, np.zeros(3))
    swap = BasisSwap(
        receive_index=SOFR if side == "receive" else FED,
        pay_index=SOFR if side == "pay" else FED,
        spread_on=side,
        notional=1.0,
        as_of=AS_OF,
        tenor="5Y",
    )
    helper = replace(helpers[1], swap=swap)
    risk = template_jacobian([helper], market)
    np.testing.assert_allclose(risk.pv, [helper.implied(market)], atol=1e-13, rtol=0)
    for key, n in ((SOFR, 3), (FED, 2)):
        bumps = np.eye(n) * 1e-6
        reference = [
            (helper.implied(market.bump(key, bump)) - helper.implied(market.bump(key, -bump))) / 2e-6 for bump in bumps
        ]
        np.testing.assert_allclose(risk.block(key)[0], reference, rtol=1e-6, atol=1e-8)


def test_custom_scaled_residual_is_distinct_from_the_quote_gradient():
    class ScaledSpread(SpreadHelper):
        def residual(self, market):
            return 2.0 * super().residual(market)

    helpers, _ = _coupled()
    base = MarketContext(AS_OF)
    fit = JointCalibrator(helpers, [OIS, FUNDS], GlobalSolver())
    reference = fit.calibrate(base, jacobian=True)
    custom = [ScaledSpread(h.swap, h.quote, h.curve) if isinstance(h, SpreadHelper) else h for h in helpers]
    scaled = replace(fit, instruments=custom).calibrate(base, jacobian=True)
    np.testing.assert_allclose(scaled.jacobian, reference.jacobian, rtol=1e-6, atol=1e-8)
    # Solver conditioning includes the residual scaling even when quote risk is requested.
    assert scaled.diagnostics.condition == pytest.approx(np.linalg.cond(scaled.solver_result.residual_jacobian))
    block = scaled.slices[SOFR]
    np.testing.assert_allclose(
        scaled.solver_result.residual_jacobian[block], 2 * reference.jacobian[block], rtol=1e-5, atol=1e-7
    )


def test_registered_spread_and_base_agree_with_sequential_fit():
    helpers = [swap_helper(rate=0.04, tenor=t, as_of=AS_OF) for t in ("1Y", "5Y")]
    spreads = [spread_helper(rate_index=FED, spread=-0.001, tenor=t, as_of=AS_OF) for t in ("1Y", "5Y")]
    base = MarketContext(AS_OF)
    base[SOFR] = OIS.flat_on_pillars(base, helpers, 0.02)
    base[CSA] = base[SOFR]
    base[FED] = base[SOFR].zero_curve + FUNDS.flat_on_pillars(base, spreads)
    base.freeze()
    first = CurveCalibrator(helpers, GlobalSolver(), OIS).calibrate(base)
    second = CurveCalibrator(spreads, GlobalSolver(), FUNDS).calibrate(first.market)
    joint = JointCalibrator(helpers + spreads, [FUNDS, OIS], GlobalSolver()).calibrate(base)
    for key in (SOFR, FED):
        np.testing.assert_allclose(
            joint.market.owned(key)[0].params, second.market.owned(key)[0].params, atol=1e-9, rtol=0
        )
    assert joint.market[FED].zero_curve["base"] is joint.market[SOFR].zero_curve
    np.testing.assert_allclose(base.owned(SOFR)[0].params, 0.02, atol=1e-14)
    np.testing.assert_allclose(base.owned(FED)[0].params, 0, atol=1e-14)


def test_invalid_groups_and_aliases_fail_before_solving():
    helpers, _ = _coupled()
    base = MarketContext(AS_OF)
    fit = JointCalibrator(helpers, [OIS, FUNDS], GlobalSolver())
    with pytest.raises(ValueError, match="distinct"):
        replace(fit, targets=[OIS, OIS]).calibrate(base)
    with pytest.raises(ValueError, match="undeclared"):
        replace(fit, targets=[OIS]).calibrate(base)
    with pytest.raises(ValueError, match="no instruments"):
        replace(fit, instruments=[helpers[0]]).calibrate(base)
    with pytest.raises(ValueError, match="strictly increasing"):
        replace(fit, instruments=[*helpers, helpers[0]]).calibrate(base)
    with pytest.raises(ValueError, match="simultaneous"):
        replace(fit, solver=Bootstrapper()).calibrate(base)
    with pytest.raises(ValueError, match="conflicting discount alias"):
        replace(fit, targets=[OIS, replace(FUNDS, discount_keys=(CSA,))]).calibrate(base)
    with pytest.raises(KeyError, match=CSA):
        replace(fit, targets=[CurveDefinition(SOFR), FUNDS]).calibrate(base)
    assert not base


def test_failed_solve_cannot_publish_trial_curves():
    class FailedSolver:
        requires_local_interpolation = False

        def solve(self, residual_fn, x0):
            residual_fn(x0)
            return SolverResult(x0, False, 1, 0.01, "stalled")

    helpers, _ = _coupled()
    base = MarketContext(AS_OF)
    with pytest.raises(RuntimeError, match="stalled"):
        JointCalibrator(helpers, [OIS, FUNDS], FailedSolver()).calibrate(base)
    assert not base and not base.frozen


def test_repeated_basis_quote_cannot_identify_two_curves():
    quote = spread_helper(rate_index=FED, over=SOFR, spread=0.0, tenor="2Y", as_of=AS_OF)
    helpers = [quote, replace(quote, curve=SOFR)]
    with pytest.raises(RuntimeError, match="rank-deficient.*rank 1/2"):
        JointCalibrator(helpers, [OIS, FUNDS], GlobalSolver()).calibrate(MarketContext(AS_OF))
