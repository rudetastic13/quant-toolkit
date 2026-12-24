"""Quote bindings and scenario forks: what solves again, what is shared, and agreement with fresh solves."""

from dataclasses import dataclass, replace

import numpy as np
import pytest

from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import ZeroCurve, bp
from quant_toolkit.finance.pricing.calibration import (
    Bootstrapper,
    CurveDefinition,
    GlobalSolver,
    JointCalibrationResult,
    SpreadHelper,
    calibrate,
    compile_calibration,
    deposit_helper,
    futures_helper,
    spread_helper,
    swap_helper,
)
from quant_toolkit.finance.pricing.calibration.batch import QuoteBatch

pytestmark = [pytest.mark.unit, pytest.mark.calibration]
AS_OF = Date(2026, 6, 1)
SOFR = "USD.SOFR.1D"
FED = "USD.FEDFUND.1D"
UST = "USD.UST-OTR.1D"
FTP = "USD.XXX-FTP.1D"
CSA = "USD.STDCSA"
TENORS = ("1Y", "3Y", "5Y", "10Y")
CHAIN = {SOFR: [0.034, 0.037, 0.039, 0.042], UST: [0.001, 0.0015, 0.002, 0.003], FTP: [0.003, 0.0035, 0.004, 0.005]}
# Both routes stop once quotes fit to 1e-10. Zero rates on these well-conditioned strips agree far more closely.
ZERO_RATE_TOL = 1e-12


@dataclass
class CountingSolver(GlobalSolver):
    calls: int = 0

    def solve(self, residual_fn, x0, *, jacobian=None):
        self.calls += 1
        return super().solve(residual_fn, x0, jacobian=jacobian)

    def since(self):
        """Solves since the last check."""
        calls, self.calls = self.calls, 0
        return calls


def _chain(quotes=CHAIN):
    """SOFR swaps, UST over SOFR, then FTP over UST, listed downstream first and longest first."""
    helpers = [
        *(swap_helper(rate=q, tenor=t, as_of=AS_OF) for q, t in zip(quotes[SOFR], TENORS)),
        *(spread_helper(spread=q, tenor=t, as_of=AS_OF) for q, t in zip(quotes[UST], TENORS)),
        *(spread_helper(spread=q, tenor=t, as_of=AS_OF, rate_index=FTP, over=UST) for q, t in zip(quotes[FTP], TENORS)),
    ]
    return helpers[::-1]


def _coupled():
    """Fed swaps discount on SOFR and the SOFR basis quotes read Fed, so the two solve together."""
    return [
        swap_helper(rate_index=FED, rate=0.041, tenor="1Y", as_of=AS_OF),
        swap_helper(rate_index=FED, rate=0.039, tenor="5Y", as_of=AS_OF),
        spread_helper(rate_index=FED, over=SOFR, target=SOFR, spread=0.001, tenor="1Y", as_of=AS_OF),
        spread_helper(rate_index=FED, over=SOFR, target=SOFR, spread=0.002, tenor="5Y", as_of=AS_OF),
    ]


def _params(market, key):
    return np.concatenate([atom.params for atom in market.owned(key)])


def _assert_same_fit(actual, expected, targets, atol=ZERO_RATE_TOL):
    for key in targets:
        np.testing.assert_allclose(_params(actual, key), _params(expected, key), atol=atol, rtol=0, err_msg=key)


@pytest.mark.parametrize("solver", [CountingSolver, Bootstrapper])
@pytest.mark.parametrize("shift", [1 * bp, -100 * bp, np.array([0.0, 0.0, 5 * bp, 0.0])], ids=["1bp", "-100bp", "5Y"])
@pytest.mark.parametrize("target, stale", [(FTP, (FTP,)), (UST, (UST, FTP)), (SOFR, (SOFR, UST, FTP))])
def test_a_quote_move_solves_only_its_curve_and_what_reads_it(target, stale, shift, solver):
    solver = solver()
    base = compile_calibration(_chain(), as_of=AS_OF, solver=solver).bind()
    before = {key: _params(base.market, key).copy() for key in CHAIN}
    moved = np.array(CHAIN[target]) + shift
    if isinstance(solver, CountingSolver):
        assert solver.since() == 3

    shocked = base.fork({target: moved})
    assert shocked.pending() == tuple((key,) for key in stale)
    fresh = calibrate(_chain({**CHAIN, target: moved}), as_of=AS_OF, solver=type(solver)()).market
    _assert_same_fit(shocked.market, fresh, CHAIN)
    if isinstance(solver, CountingSolver):
        assert solver.since() == len(stale)
    for key in CHAIN:
        np.testing.assert_array_equal(_params(base.market, key), before[key])
        if key not in stale:
            np.testing.assert_array_equal(_params(shocked.market, key), before[key])
    assert shocked.market[CSA].zero_curve is shocked.market[SOFR].zero_curve


def test_a_fork_starts_from_the_parent_solution():
    base = compile_calibration(_chain(), as_of=AS_OF).bind()
    quotes = {UST: base.quotes[UST] + bp}
    cold = base.fork(quotes).result.results[UST].solver_result  # nothing solved in base yet
    assert base.pending() == ((SOFR,), (UST,), (FTP,))
    assert base.market.frozen
    warm = base.fork(quotes).result.results[UST].solver_result
    assert warm.iterations < cold.iterations
    np.testing.assert_allclose(warm.x, cold.x, atol=ZERO_RATE_TOL, rtol=0)


def test_forks_chain_and_siblings_stay_apart():
    solver = CountingSolver()
    base = compile_calibration(_chain(), as_of=AS_OF, solver=solver).bind()
    assert base.market.frozen
    rng = np.random.default_rng(7)
    run, quotes = base, dict(CHAIN)
    for _ in range(12):
        key = list(CHAIN)[rng.integers(3)]
        quotes[key] = quotes[key] + rng.normal(scale=10 * bp, size=len(TENORS))
        run = run.fork({key: quotes[key]})
        assert run.market.frozen
    _assert_same_fit(run.market, calibrate(_chain(quotes), as_of=AS_OF).market, CHAIN)

    up, down = base.fork({SOFR: base.quotes[SOFR] + bp}), base.fork({SOFR: base.quotes[SOFR] - bp})
    assert np.all(_params(up.market, SOFR) > _params(base.market, SOFR))
    assert np.all(_params(down.market, SOFR) < _params(base.market, SOFR))
    solver.since()
    undone = up.fork({SOFR: base.quotes[SOFR]})
    _assert_same_fit(undone.market, base.market, CHAIN)
    assert solver.since() == 3


def test_an_unchanged_snapshot_does_no_work():
    solver = CountingSolver()
    base = compile_calibration(_chain(), as_of=AS_OF, solver=solver).bind()
    assert base.market.frozen
    solver.since()
    assert base.fork({}).pending() == base.fork(CHAIN).pending() == ()
    same = base.fork(CHAIN)
    _assert_same_fit(same.market, base.market, CHAIN, atol=0)
    # A full snapshot in which one target moved is an ordinary FTP scenario.
    moved = base.fork({**CHAIN, FTP: base.quotes[FTP] + bp})
    assert moved.pending() == ((FTP,),)
    assert solver.since() == 0


def test_bind_replaces_quotes_for_some_targets_and_leaves_the_program_alone():
    program = compile_calibration(_chain(), as_of=AS_OF)
    moved = np.array(CHAIN[SOFR]) + 20 * bp
    run = program.bind({"usd.sofr.1d": moved})
    moved[:] = np.nan  # the run holds its own copy
    expected = {**CHAIN, SOFR: np.array(CHAIN[SOFR]) + 20 * bp}
    for key in CHAIN:
        np.testing.assert_array_equal(run.quotes[key], expected[key])
        np.testing.assert_array_equal(program.quotes[key], CHAIN[key])
        assert np.all(np.diff(program.pillar_dates[key]) > np.timedelta64(0, "D"))
    _assert_same_fit(run.market, calibrate(_chain(expected), as_of=AS_OF).market, CHAIN)
    _assert_same_fit(program.calibrate().market, calibrate(_chain(), as_of=AS_OF).market, CHAIN)
    row = run.result.results[SOFR].rows[0]
    assert row.quote == expected[SOFR][0]
    assert abs(row.residual_bp) < 1e-6


def test_reading_one_curve_solves_only_what_it_needs():
    solver = CountingSolver()
    external = ZeroCurve.constant(0.03, 365.0)
    market = MarketContext(AS_OF, {"USD.LCH": external})
    run = compile_calibration(_chain(), market=market, solver=solver).bind()
    assert run["USD.LCH"].zero_curve is external
    assert solver.since() == 0
    discount = run[CSA]
    assert run.pending() == ((UST,), (FTP,))
    ust = run[UST]
    assert solver.since() == 2
    assert run.market[FTP] is run[FTP]
    assert solver.since() == 1
    np.testing.assert_array_equal(discount.zero_curve.params, run.market[SOFR].zero_curve.params)
    np.testing.assert_array_equal(ust.zero_curve.params, run.market[UST].zero_curve.params)
    with pytest.raises(KeyError, match="USD.CME"):
        run["USD.CME"]


def test_reading_a_registered_composite_fits_every_curve_under_it():
    solver = CountingSolver()
    helpers = [h for h in _chain() if h.curve == SOFR]
    definition = CurveDefinition(SOFR)
    market = MarketContext(AS_OF)
    market[SOFR] = definition.flat_on_pillars(market, helpers, 0.03)
    market["USD.CME"] = market[SOFR].zero_curve + 10 * bp
    run = compile_calibration(helpers, market=market, solver=solver).bind().fork({SOFR: np.array(CHAIN[SOFR]) + bp})
    days = np.array([400.0, 3000.0])
    spread = run["USD.CME"].zero_curve.zero_rate(days) - run[SOFR].zero_curve.zero_rate(days)
    np.testing.assert_allclose(spread, 10 * bp, atol=1e-15, rtol=0)
    assert solver.since() == 1


def test_a_joint_group_solves_once_and_an_independent_branch_is_reused():
    solver = CountingSolver()
    # UST is projected against SOFR, downstream of the pair. The FTP deposit reads nothing else.
    helpers = [
        *_coupled(),
        spread_helper(spread=0.002, tenor="3Y", as_of=AS_OF),
        deposit_helper(rate=0.04, tenor="3M", rate_index=FTP, as_of=AS_OF),
    ]
    pair = (FED, SOFR)
    base = compile_calibration(helpers, as_of=AS_OF, solver=solver).bind(jacobian=True)
    assert base.market.frozen
    assert solver.since() == 3
    moved = {FED: base.quotes[FED] + 25 * bp, SOFR: base.quotes[SOFR] - 2 * bp}
    shocked = base.fork(moved)
    assert set(shocked.pending()) == {pair, (UST,)}
    fit = shocked.result
    assert solver.since() == 2
    for h in helpers:
        if h.curve in moved:
            row = [k.pillar_date for k in helpers if k.curve == h.curve].index(h.pillar_date)
            h.quote = replace(h.quote, value=float(moved[h.curve][row]))
    fresh = calibrate(helpers, as_of=AS_OF, jacobian=True)
    _assert_same_fit(fit.market, fresh.market, (*pair, UST, FTP))
    joint = fit.results[FED]
    assert isinstance(joint, JointCalibrationResult) and joint is fit.results[SOFR]
    np.testing.assert_allclose(joint.jacobian, fresh.results[FED].jacobian, atol=1e-10, rtol=0)
    assert base.fork({UST: base.quotes[UST] + bp}).pending() == ((UST,),)


def test_fork_differences_recover_the_inverse_quote_jacobian():
    base = compile_calibration(_chain(), as_of=AS_OF).bind(jacobian=True)
    inverse = np.linalg.inv(base.result.results[SOFR].jacobian)
    step = 0.1 * bp
    columns = []
    for bump in step * np.eye(len(TENORS)):
        up, down = (base.fork({SOFR: base.quotes[SOFR] + side * bump})[SOFR].zero_curve.params for side in (1, -1))
        columns.append((up - down) / (2 * step))
    # Central differences leave an O(step**2) error plus solver noise over the step.
    np.testing.assert_allclose(np.column_stack(columns), inverse, atol=1e-7, rtol=0)


def test_a_failed_scenario_publishes_nothing_and_leaves_the_base_usable():
    @dataclass
    class Fussy(GlobalSolver):
        limit: float = 0.06

        def solve(self, residual_fn, x0, *, jacobian=None):
            out = super().solve(residual_fn, x0, jacobian=jacobian)
            return out if np.all(out.x < self.limit) else replace(out, converged=False, message="rate limit")

    base = compile_calibration(_chain(), as_of=AS_OF, solver=Fussy()).bind()
    before = {key: _params(base.market, key).copy() for key in CHAIN}
    bad = base.fork({UST: base.quotes[UST] + 200 * bp})
    for _ in range(2):  # a failure is not cached as a result
        with pytest.raises(RuntimeError, match="did not converge") as error:
            bad.market
        assert UST in "".join(error.value.__notes__)
    np.testing.assert_array_equal(bad[SOFR].zero_curve.params, before[SOFR])
    assert bad.pending() == ((UST,), (FTP,))
    for key in CHAIN:
        np.testing.assert_array_equal(_params(base.market, key), before[key])
    repaired = bad.fork({UST: base.quotes[UST] + bp})
    fresh = calibrate(_chain({**CHAIN, UST: np.array(CHAIN[UST]) + bp}), as_of=AS_OF).market
    _assert_same_fit(repaired.market, fresh, CHAIN)


def test_custom_helpers_receive_the_scenario_quote():
    class ScaledSpread(SpreadHelper):
        def residual(self, market):
            return 5 * (self.implied(market) - self.quote.value)

    vanilla = spread_helper(spread=0.002, tenor="3Y", as_of=AS_OF)
    custom = ScaledSpread(vanilla.swap, vanilla.quote, vanilla.curve)
    base = compile_calibration([*(h for h in _chain() if h.curve == SOFR), custom], as_of=AS_OF).bind()
    assert base.market.frozen
    shocked = base.fork({UST: [0.0045]})
    assert abs(custom.implied(shocked.market) - 0.0045) < 1e-10
    assert abs(custom.implied(base.market) - 0.002) < 1e-10
    assert custom.quote.value == 0.002
    assert shocked.result.results[UST].rows[0].quote == 0.0045

    strip = QuoteBatch([custom])
    np.testing.assert_allclose(strip.with_quotes(np.array([0.003])).residuals(base.market), [-0.005], atol=1e-9)
    np.testing.assert_allclose(strip.residuals(base.market), [0.0], atol=1e-9)


def test_a_callable_convexity_follows_the_curve_it_reads():
    future = futures_helper(
        price=96,
        contract="SR3",
        month="Z26",
        as_of=AS_OF,
        convexity=lambda market: 0.01 * market[FED].zero_curve.params[0],
    )
    deposit = deposit_helper(rate=0.035, tenor="3M", rate_index=FED, as_of=AS_OF)
    base = compile_calibration([future, deposit], as_of=AS_OF).bind()
    assert base.market.frozen
    shocked = base.fork({FED: [0.055]})
    assert shocked.pending() == ((FED,), (SOFR,))
    assert abs(future.residual(shocked.market)) < 1e-10
    assert not np.array_equal(_params(shocked.market, SOFR), _params(base.market, SOFR))


def test_runs_reuse_the_compiled_strips(monkeypatch):
    program = compile_calibration([*_chain(), *(h for h in _coupled() if h.curve == FED)], as_of=AS_OF)

    def recompiled(*args, **kwargs):
        raise AssertionError("strip compiled again")

    monkeypatch.setattr(QuoteBatch, "__init__", recompiled)
    monkeypatch.setattr("quant_toolkit.finance.pricing.risk.jacobian.QuoteJacobian.__init__", recompiled)
    base = program.bind(jacobian=True)
    assert base.market.frozen
    fit = base.fork({SOFR: base.quotes[SOFR] + bp}).result
    assert all(item.jacobian is not None and item.diagnostics is not None for item in fit.results.values())


def test_shared_values_are_read_only():
    program = compile_calibration(_chain(), as_of=AS_OF)
    run = program.bind(jacobian=True)
    fit = run.result.results[SOFR]
    for values in (
        program.quotes[SOFR],
        program.pillar_dates[SOFR],
        run.quotes[SOFR],
        fit.solver_result.x,
        fit.residuals,
        fit.jacobian,
    ):
        with pytest.raises(ValueError, match="read-only"):
            values[0] = values[1]
    for mapping in (program.quotes, run.quotes):
        with pytest.raises(TypeError):
            mapping[SOFR] = np.zeros(4)


@pytest.mark.parametrize(
    "quotes, message",
    [
        ({FED: [0.03]}, "not a calibration target"),
        ({CSA: CHAIN[SOFR]}, "alias of 'USD.SOFR.1D'"),
        ({SOFR: CHAIN[SOFR], "usd.sofr.1d": CHAIN[SOFR]}, "duplicate quotes"),
        ({SOFR: 0.04}, r"4 quotes in pillar order, got shape \(\)"),
        ({SOFR: CHAIN[SOFR][:3]}, r"got shape \(3,\)"),
        ({SOFR: [0.03, np.nan, 0.04, 0.04]}, "non-finite"),
    ],
)
def test_reject_bad_quotes_before_solving(quotes, message):
    solver = CountingSolver()
    program = compile_calibration(_chain(), as_of=AS_OF, solver=solver)
    run = program.bind()
    for call in (program.bind, run.fork):
        with pytest.raises(ValueError, match=message):
            call(quotes)
    assert solver.since() == 0
