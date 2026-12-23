"""Projected daily compounding against the original fixing grid."""

from dataclasses import replace

import numpy as np
import pytest

from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency, Term
from quant_toolkit.finance.instruments.enums import MarginTreatment, RateKind
from quant_toolkit.finance.instruments.schedules.observation import LookbackStyle
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import YieldCurve
from quant_toolkit.finance.markets.fixings import HistoricalFixings
from quant_toolkit.finance.pricing.engines.numba import NumbaProgram
from quant_toolkit.finance.pricing.engines.numpy.program import NumpyProgram
from quant_toolkit.finance.pricing.engines.observations import telescoped_inputs
from quant_toolkit.finance.pricing.pricers import SwapPricer
from quant_toolkit.finance.pricing.types import Backend
from quant_toolkit.finance.products import FixedFloatSwap

pytestmark = pytest.mark.unit
SOFR = "USD.SOFR.1D"
START = Date(2026, 6, 1)
LAG = Term.from_str("2BD")


def _market(date=START, *, history=True, basis=DayCountMethod.Actual360):
    origin = date.to_numpy()
    days = np.array([0, 91, 365, 730, 2190])
    dates = origin + days.astype("timedelta64[D]")
    fixings = None
    if history:
        past = np.arange(origin - np.timedelta64(800, "D"), origin)
        fixings = HistoricalFixings(past, np.linspace(0.01, 0.03, past.size))
    z = np.array([0, 0.041, 0.039, 0.035, 0.044])
    curve = YieldCurve.build(dates, np.exp(-z * days / 365), key=SOFR, historical_fixings=fixings)
    curve = replace(curve, family=replace(curve.family, day_count_method=basis))
    return MarketContext(date, {SOFR: curve, "USD.STDCSA": curve})


def _swap(**kwargs):
    return FixedFloatSwap(notional=1e6, fixed_rate=0.04, as_of=START, tenor="5Y", **kwargs)


def _with_leg(swap, leg):
    return FixedFloatSwap(fixed_leg=swap.fixed_leg, floating_leg=leg, receive_fixed=True)


def _check_parity(program, market):
    # No market at construction keeps NumPy on the contractual grid. Clear the
    # eligibility metadata to run the same grid through the original adjoint.
    full = program.inputs
    reference = NumpyProgram(full).reprice(market)
    daily = NumbaProgram(replace(full, obs_plain_daily=None), market).value_and_grad(market)
    merged = program.gradient(market, backend=Backend.Numba)
    for result in (program.reprice(market, backend=Backend.Numpy), merged.primal):
        # Daily DF divisions accumulate roundoff. Allow 1e-12 in rates and
        # sub-microdollar differences on these $1m trades.
        np.testing.assert_allclose(result.rate, reference.rate, rtol=0, atol=1e-12)
        np.testing.assert_allclose(result.flow_pv, reference.flow_pv, rtol=0, atol=1e-7)
        np.testing.assert_allclose(result.instrument_pv, reference.instrument_pv, rtol=0, atol=5e-7)
    for role in ("index", "funding"):
        np.testing.assert_allclose(
            merged.cashflow_gradient(SOFR, role=role),
            daily.cashflow_gradient(SOFR, role=role),
            rtol=1e-11,
            atol=1e-7,
        )


def test_daily_compounding_preserves_contract_and_separates_coupons():
    program = SwapPricer().compile([_swap()])
    full = program.inputs
    market = _market()
    assert full.obs_w.size > 1000
    assert np.any(full.obs_w >= 3 / 360)  # weekend and holiday weights
    for backend in (Backend.Numpy, Backend.Numba):
        engine = program.prepare(market, backend=backend)
        grid = engine.inputs
        assert grid.obs_w.size == full.n_obs_periods == 5
        np.testing.assert_array_equal(grid.obs_starts, full.obs_starts[full.obs_offsets])
        np.testing.assert_array_equal(
            grid.obs_ends, full.obs_ends[np.append(full.obs_offsets[1:], full.obs_w.size) - 1]
        )
        np.testing.assert_array_equal(grid.obs_w, np.add.reduceat(full.obs_w, full.obs_offsets))
        assert engine is program.prepare(market.bump(SOFR, 1e-4), backend=backend)
    assert program.inputs is full and full.obs_w.size > 1000
    _check_parity(program, market)
    _check_parity(program, market.bump(SOFR, -1e-4))


@pytest.mark.parametrize("backend", [Backend.Numpy, Backend.Numba])
def test_rolling_origin_retains_history_and_rebuilds_the_projected_tail(backend):
    program = SwapPricer().compile([_swap(payment_delay=LAG)], backend=backend)
    original = program.prepare(_market())
    rolled = _market(Date(2026, 7, 1))
    assert not original.compatible(rolled)
    prepared = program.prepare(rolled)
    assert prepared is not original
    historical = program.inputs.obs_starts < rolled.origin
    dates = program.inputs.obs_starts[historical]
    assert dates.size > 0
    np.testing.assert_array_equal(prepared.inputs.obs_starts[: dates.size], dates)
    assert prepared.inputs.obs_w.size == dates.size + program.inputs.n_obs_periods
    _check_parity(program, rolled)
    with pytest.raises(ValueError, match="historical fixings"):
        program.reprice(_market(Date(2026, 7, 1), history=False))
    # First payment expired, second partially fixed. Earlier rows stay intact.
    _check_parity(program, _market(Date(2027, 7, 1)))


@pytest.mark.parametrize(
    "terms",
    [
        {"rate_lookback": LAG},
        {"rate_lockout": LAG},
        {"rate_lockout": Term.from_str("1BD")},
        {"float_rate_kind": RateKind.Averaged},
        {
            "rate_index": "USD.CME-TERM-SOFR.1M",
            "float_rate_kind": RateKind.Compounded,
            "reset_frequency": Frequency.Monthly,
            "float_frequency": Frequency.Quarterly,
        },
        {"spread": 0.001},
        {"index_floor": 0.0},
        {"float_day_count": DayCountMethod.Actual365},
    ],
)
def test_ineligible_periods_stay_on_the_full_grid(terms):
    full = SwapPricer().compile([_swap(**terms)]).inputs
    assert telescoped_inputs(full, START.to_numpy()) is full


def test_observation_shift_remains_daily_even_when_weights_match():
    swap = _swap(rate_lookback=LAG)
    leg = swap.floating_leg
    observation = replace(leg.observation, lookback_style=LookbackStyle.ObservationShift)
    full = SwapPricer().compile([_with_leg(swap, leg.replace(observation=observation))]).inputs
    assert telescoped_inputs(full, START.to_numpy()) is full


def test_mixed_book_preserves_period_shaping_and_unmerged_rows():
    swap = _swap(spread=0.001, cap=0.042, floor=0.039, payment_delay=LAG)
    leg = swap.floating_leg
    exclusive = replace(leg.coupon, margin_treatment=MarginTreatment.Exclusive)
    stub = leg.replace(coupon=exclusive, first_regular_accrual_date=Date(2026, 9, 3))
    book = [_swap(rate_lockout=LAG), _with_leg(swap, stub), _swap(float_rate_kind=RateKind.Averaged)]
    program = SwapPricer().compile(book)
    market = _market()
    grid = program.prepare(market, backend=Backend.Numba).inputs
    counts = np.diff(np.append(grid.obs_offsets, grid.obs_w.size))
    assert (counts[:5] > 1).all() and (counts[-5:] > 1).all()
    # Stub and ordinary periods collapse. An accrual boundary on a fixing
    # holiday can leave a separate short first or last weight.
    assert counts.size == 16 and counts[5] == 1
    assert (counts[5:-5] <= 3).all()
    _check_parity(program, market)


def test_weight_and_window_mismatches_interrupt_a_run():
    full = SwapPricer().compile([_swap()]).inputs
    full.obs_w[3] *= 0.5
    full.obs_starts[7] += np.timedelta64(1, "D")
    full.obs_ends[7] += np.timedelta64(1, "D")
    compact = telescoped_inputs(full, START.to_numpy())
    np.testing.assert_array_equal(compact.obs_starts[:5], full.obs_starts[[0, 3, 4, 7, 8]])
    assert compact.obs_w[1] == full.obs_w[3]


def test_numpy_checks_the_current_projection_basis_on_reuse():
    program = SwapPricer().compile([_swap()])
    program.reprice(_market())
    changed = _market(basis=DayCountMethod.Actual365)
    daily = NumpyProgram(program.inputs).reprice(changed)
    np.testing.assert_array_equal(program.reprice(changed).rate, daily.rate)
