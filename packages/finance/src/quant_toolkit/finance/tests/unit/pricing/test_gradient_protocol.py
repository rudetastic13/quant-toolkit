"""Engine dispatch, finite-difference cost and cashflow risk parity."""

import warnings
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from quant_toolkit.common.registry import Registry
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.instruments.priceable import compile_instruments
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import YieldCurve, bp
from quant_toolkit.finance.pricing.engines import DifferentiableEngine, GradientResult, PricingEngine, registry
from quant_toolkit.finance.pricing.engines.numba import NumbaAdjointResult, NumbaProgram
from quant_toolkit.finance.pricing.engines.numpy.program import NumpyProgram
from quant_toolkit.finance.pricing.kernels.inputs import KernelResult
from quant_toolkit.finance.pricing.risk import RiskEngine
from quant_toolkit.finance.pricing.types import Backend
from quant_toolkit.finance.products import Deposit, FixedFloatSwap

pytestmark = pytest.mark.unit
ORIGIN = Date(2026, 6, 1)
SOFR = "USD.SOFR.1D"
FUNDING = "USD.STDCSA"
FED = "USD.FEDFUND.1D"


def _market(days=(0, 365, 730, 2190)):
    dates = ORIGIN.to_numpy() + np.array(days, dtype="timedelta64[D]")
    curve = YieldCurve.build(dates, np.exp(-0.04 * np.array(days) / 365), key=SOFR)
    market = MarketContext(ORIGIN, {SOFR: curve, FUNDING: curve})
    market[FED] = curve.zero_curve - 5 * bp
    return market.freeze()


@pytest.fixture
def market():
    return _market()


@pytest.fixture
def book():
    return [
        FixedFloatSwap(notional=1e6, fixed_rate=0.04, tenor="5Y", rate_index=FED, as_of=ORIGIN),
        Deposit(notional=1e6, rate=0.0, tenor="6M", as_of=ORIGIN),
    ]


def test_preparation_and_protocols(book, market):
    program = compile_instruments(book)
    numpy = program.prepare(market)
    native = program.prepare(market, backend=Backend.Numba)
    assert isinstance(numpy, PricingEngine)
    assert not isinstance(numpy, DifferentiableEngine)
    assert isinstance(native, DifferentiableEngine)
    assert NumbaAdjointResult is GradientResult
    result = program.gradient(market)
    assert (result.backend, result.method) == (Backend.Numba, "native")
    shocked = market.bump(SOFR, 1e-4)
    assert native is program.prepare(shocked, backend=Backend.Numba)
    assert not np.array_equal(result.primal.instrument_pv, program.gradient(shocked).primal.instrument_pv)
    changed = _market((0, 90, 365, 730, 2190))
    assert program.gradient(changed).layout.n_params == result.layout.n_params + 1
    assert native is not program.prepare(changed, backend=Backend.Numba)


def test_independent_valuations_reuse_preparation_and_isolate_prices(book, market):
    program = compile_instruments(book, backend=Backend.Numba)
    engine = program.prepare(market)
    base = program.valuation(market)
    bumped = program.valuation(market.bump(SOFR, 1e-4))
    with patch.object(engine, "reprice", wraps=engine.reprice) as reprice:
        pv = base["pv"]
        assert not np.array_equal(bumped["pv"], pv)
        assert base["pv"] is pv
        assert reprice.call_count == 2


def test_engine_rebuild_refreshes_native_capability(book, market, monkeypatch):
    engines = Registry("test")
    engines.register(Backend.Numba, NumbaProgram)
    monkeypatch.setattr(registry, "program_registry", engines)
    program = compile_instruments(book, backend=Backend.Numba, gradient_backend=Backend.Numba)
    assert program.native_backend(market) == Backend.Numba

    engines.register(Backend.Numba, NumpyProgram, overwrite=True)
    changed = _market((0, 90, 365, 730, 2190))
    assert program.native_backend(changed) is None
    assert isinstance(program.prepare(changed), NumpyProgram)
    with pytest.raises(NotImplementedError, match="native"):
        program.gradient(changed, method="native")


def test_cashflow_report_recovers_missing_discount_factors(book, market):
    program = compile_instruments(book)
    engine = program.prepare(market)
    raw = engine.reprice(market)
    with patch.object(engine, "reprice", return_value=replace(raw, df=None)):
        report = program.price(market, ["cashflows"]).cashflows
    zero_cash = raw.rate == 0.0
    assert zero_cash.any() and not zero_cash.all()
    assert np.isnan(report.df[zero_cash]).all()
    np.testing.assert_allclose(report.df[~zero_cash], raw.df[~zero_cash], rtol=1e-14, atol=0.0)


def test_native_override_and_execution_errors(book, market, monkeypatch):
    class Spy(NumbaProgram):
        calls = 0

        def value_and_grad(self, market):
            self.calls += 1
            return super().value_and_grad(market)

    engines = Registry("test")
    engines.register(Backend.Numpy, NumpyProgram)
    engines.register(Backend.Jax, Spy)
    monkeypatch.setattr(registry, "program_registry", engines)
    program = compile_instruments(book)
    spy = program.prepare(market, backend=Backend.Jax)
    program.price(market, ["pv"], backend=Backend.Jax)
    assert spy.calls == 0
    with patch.object(spy, "reprice", side_effect=AssertionError("unnecessary reprice")):
        result = program.price(market, ["pv", "dv01", "zero_ladder"], backend=Backend.Jax)
    assert spy.calls == 1
    assert (result.gradient_backend, result.gradient_method) == (Backend.Jax, "native")
    with patch.object(spy, "value_and_grad", side_effect=ValueError("missing fixing")):
        with pytest.raises(ValueError, match="missing fixing"):
            program.gradient(market, backend=Backend.Jax)


def test_explicit_backend_and_method(book, market):
    program = compile_instruments(book, backend=Backend.Numba, gradient_backend=Backend.Numpy)
    assert program.price(market, ["pv"]).gradient_method is None
    with pytest.raises(NotImplementedError, match="native"):
        program.gradient(market, method="native")
    with pytest.raises(NotImplementedError, match="registered"):
        program.gradient(market, backend=Backend.Jax)
    with pytest.raises(ValueError, match="method"):
        program.gradient(market, method="typo")
    assert program.gradient(market, backend=Backend.Numba).method == "native"
    with pytest.warns(RuntimeWarning, match="finite differences") as messages:
        result = program.price(market, ["dv01"])
        program.gradient(market)
    assert len(messages) == 1
    assert (result.gradient_backend, result.gradient_method) == (Backend.Numpy, "finite_difference")
    risk = RiskEngine(program, market)
    assert risk.method == "bump"
    assert risk.gradient_backend == Backend.Numpy
    np.testing.assert_array_equal(risk.ladder(SOFR).ladder, program.gradient(market).instrument_gradient(SOFR) * 1e-4)
    with pytest.raises(NotImplementedError, match="native"):
        RiskEngine(program, market, method="adjoint")
    with pytest.raises(NotImplementedError, match="native"):
        program.price(market, ["gamma_1bp"])


def test_finite_difference_cost_and_outputs(book, market):
    program = compile_instruments(book)
    engine = program.prepare(market)
    with warnings.catch_warnings(), patch.object(engine, "reprice", wraps=engine.reprice) as reprice:
        warnings.simplefilter("error")
        result = program.gradient(market, method="finite_difference")
        assert reprice.call_count == 1 + 2 * result.layout.n_params
    with patch.object(engine, "reprice", return_value=KernelResult(np.zeros(2))) as reprice:
        with pytest.raises(NotImplementedError, match="rate and df"):
            program.gradient(market, method="finite_difference")
        reprice.assert_called_once()
    for step in [0, -1, np.nan, np.inf]:
        with pytest.raises(ValueError, match="step"):
            program.gradient(market, method="finite_difference", step=step)


@pytest.mark.parametrize("step", [1e-5, 5e-6])
def test_finite_difference_split_on_shared_and_composite_curves(book, market, step):
    program = compile_instruments(book)
    native = program.gradient(market)
    result = program.gradient(market, method="finite_difference", step=step)
    assert result.layout.blocks == native.layout.blocks
    assert result.layout.n_params == 4
    assert result.curve_slice(SOFR) == result.curve_slice(FUNDING)
    assert program.inputs.is_principal.any()
    # Dollar risk per bp. Allow a tenth of a cent for daily compounding and central differences.
    for role in ("index", "funding", "total"):
        for key in (SOFR, FED):
            np.testing.assert_allclose(
                result.cashflow_gradient(key, role=role) * 1e-4,
                native.cashflow_gradient(key, role=role) * 1e-4,
                rtol=1e-7,
                atol=1e-3,
            )
    for key in (SOFR, FED):
        up = program.reprice(market.bump(key, step)).instrument_pv
        down = program.reprice(market.bump(key, -step)).instrument_pv
        total = result.instrument_gradient(key).sum(axis=1)
        np.testing.assert_allclose(total * 1e-4, (up - down) * (1e-4 / (2 * step)), rtol=1e-7, atol=1e-3)
