"""Calibration pairs products with quotes and evaluates residuals in rate units."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Protocol, runtime_checkable

import numpy as np

from quant_toolkit.finance.products import Deposit, Fra, FixedFloatSwap, SofrFuture
from quant_toolkit.finance.instruments.resolver import curve_name
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.rate_generator import RateGenerator
from quant_toolkit.finance.conventions import ConventionRegistry, default_registry
from quant_toolkit.finance.instruments.priceable import compile_instruments
from quant_toolkit.finance.pricing.pricers.base import PricingProgram


class QuoteKind(IntEnum):
    """The measure a quote is expressed in — owned by the instrument, not the calibrator."""

    ParRate = 1      # swaps
    SimpleRate = 2   # deposits / FRAs (money-market simple rate)
    Yield = 3        # bonds — designed seam, no helper yet
    FuturesRate = 4  # (100 - quoted price) / 100
    ParSpread = 5    # par rate of one swap minus par rate of another on the same schedule (ASW-style)


@dataclass(frozen=True)
class Quote:
    """A market quote: a value in the units of its ``kind``."""

    value: float
    kind: QuoteKind


@runtime_checkable
class CalibrationInstrument(Protocol):
    """A single-quote pricer.  ``curve`` is the curve name it pins; ``pillar_date`` is the
    node it anchors; ``implied`` is the model value of the quoted measure."""

    quote: Quote
    curve: str

    @property
    def pillar_date(self) -> np.datetime64: ...

    def implied(self, market: MarketContext) -> float: ...

    def residual(self, market: MarketContext) -> float: ...


def _as_date_array(d) -> np.ndarray:
    return np.array([d.to_numpy()], dtype="datetime64[D]")


@dataclass
class DepositHelper:
    """A cash deposit whose quote is the simple money-market rate over its accrual window."""

    deposit: Deposit
    quote: Quote
    curve: str

    @property
    def pillar_date(self) -> np.datetime64:
        return np.datetime64(self.deposit.maturity.to_numpy(), "D")

    def implied(self, market: MarketContext) -> float:
        starts = _as_date_array(self.deposit.effective)
        ends = _as_date_array(self.deposit.maturity)
        return float(
            RateGenerator(market).simple_rate(
                self.curve,
                starts,
                ends,
                self.deposit.day_count_method,
            )[0]
        )

    def residual(self, market: MarketContext) -> float:
        return self.implied(market) - self.quote.value


@dataclass
class FraHelper:
    """A forward rate agreement whose quote is the simple forward rate over [start, end]."""

    fra: Fra
    quote: Quote
    curve: str

    @property
    def pillar_date(self) -> np.datetime64:
        return np.datetime64(self.fra.maturity.to_numpy(), "D")

    def implied(self, market: MarketContext) -> float:
        starts = _as_date_array(self.fra.effective)
        ends = _as_date_array(self.fra.maturity)
        return float(
            RateGenerator(market).simple_rate(
                self.curve,
                starts,
                ends,
                self.fra.day_count_method,
            )[0]
        )

    def residual(self, market: MarketContext) -> float:
        return self.implied(market) - self.quote.value


@dataclass
class SwapHelper:
    """A unit-coupon swap whose floating PV divided by its annuity gives the par rate."""

    swap: FixedFloatSwap
    quote: Quote
    curve: str
    _program: PricingProgram = field(init=False, repr=False)
    _fixed_idx: tuple[int, ...] = field(init=False, repr=False)
    _float_idx: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._program = compile_instruments([self.swap])
        self._fixed_idx, self._float_idx = ((0,), (1,)) if self.swap.receive_fixed else ((1,), (0,))

    @property
    def pillar_date(self) -> np.datetime64:
        ki = self._program.inputs
        last = ki.pay_dates.max()
        if ki.obs_ends.size:
            last = max(last, ki.obs_ends.max())
        return np.datetime64(last, "D")

    def implied(self, market: MarketContext) -> float:
        return RateGenerator(market).par_rate_from_program(
            self._program,
            fixed_legs=self._fixed_idx,
            floating_legs=self._float_idx,
        )

    def residual(self, market: MarketContext) -> float:
        return self.implied(market) - self.quote.value


@dataclass
class SpreadHelper:
    """Two par swaps on one schedule; the quote is the difference of their par rates.

    The asset-swap style quote of a spread curve: ``swap`` projects off the curve being
    calibrated (``USD.UST-OTR.1D``), ``over`` off the reference index (``USD.SOFR.1D``), both
    fixed legs on the same dates, so ``implied = par(swap) - par(over)`` is the par spread on
    the fixed leg's basis — the bond's par coupon minus the swap's par rate, with the bond
    replaced by the curve it implies.  ``curve`` is ``swap``'s projection curve; ``over`` is
    read, never solved.  Both families must share the fixed-leg conventions for the two
    schedules to coincide.
    """

    swap: SwapHelper
    over: SwapHelper
    quote: Quote
    curve: str

    @property
    def pillar_date(self) -> np.datetime64:
        return self.swap.pillar_date

    def implied(self, market: MarketContext) -> float:
        return self.swap.implied(market) - self.over.implied(market)

    def residual(self, market: MarketContext) -> float:
        return self.implied(market) - self.quote.value


@dataclass
class FuturesHelper:
    """SOFR future helper targeting the convexity-adjusted curve forward."""

    future: SofrFuture
    quote: Quote
    curve: str
    convexity: float | object = 0.0
    _program: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._program = compile_instruments([self.future])

    @property
    def pillar_date(self) -> np.datetime64:
        return np.datetime64(self.future.ref_end.to_numpy(), "D")

    def _convexity(self, market: MarketContext) -> float:
        if callable(self.convexity):
            return float(self.convexity(market))
        return float(self.convexity)

    def implied(self, market: MarketContext) -> float:
        # Read the unadjusted curve period rate directly; FuturesProgram.price adds the
        # contract's display convexity, while calibration consumes CA on the quote side.
        return float(self._program.program.reprice(market).rate[0])

    def residual(self, market: MarketContext) -> float:
        return self.implied(market) - (self.quote.value - self._convexity(market))

    def numba_gradient(self, market: MarketContext) -> np.ndarray:
        return self._program.risk(market, self.curve).rate_gradient[0]


# Templates use NaN for missing quotes. Keep the placeholder off contractual coupons.


def deposit_helper(
    *,
    rate: float,
    tenor: str | None = None,
    as_of=None,
    effective=None,
    maturity=None,
    rate_index: str = "USD.SOFR.1D",
    currency: str = "USD",
    funding_id: str = "STDCSA",
    registry: ConventionRegistry = default_registry,
) -> DepositHelper:
    dep = Deposit(
        rate=0.0 if np.isnan(rate) else rate,
        tenor=tenor,
        as_of=as_of,
        effective=effective,
        maturity=maturity,
        rate_index=rate_index,
        currency=currency,
        funding_id=funding_id,
        registry=registry,
    )
    return DepositHelper(
        deposit=dep,
        quote=Quote(float(rate), QuoteKind.SimpleRate),
        curve=str(dep.rate_index),
    )


def fra_helper(
    *,
    rate: float,
    start: str | None = None,
    end: str | None = None,
    as_of=None,
    effective=None,
    maturity=None,
    rate_index: str = "USD.SOFR.1D",
    currency: str = "USD",
    funding_id: str = "STDCSA",
    registry: ConventionRegistry = default_registry,
) -> FraHelper:
    fra = Fra(
        rate=0.0 if np.isnan(rate) else rate,
        start=start,
        end=end,
        as_of=as_of,
        effective=effective,
        maturity=maturity,
        rate_index=rate_index,
        currency=currency,
        funding_id=funding_id,
        registry=registry,
    )
    return FraHelper(
        fra=fra,
        quote=Quote(float(rate), QuoteKind.SimpleRate),
        curve=str(fra.rate_index),
    )


def swap_helper(
    *,
    rate: float,
    tenor: str = "10Y",
    as_of=None,
    effective=None,
    maturity=None,
    rate_index: str = "USD.SOFR.1D",
    currency: str = "USD",
    funding_id: str = "STDCSA",
    registry: ConventionRegistry = default_registry,
) -> SwapHelper:
    swap = FixedFloatSwap(
        notional=1.0,
        rate_index=rate_index,
        fixed_rate=1.0,
        tenor=tenor,
        as_of=as_of,
        effective=effective,
        maturity=maturity,
        currency=currency,
        funding_id=funding_id,
        registry=registry,
    )
    return SwapHelper(
        swap=swap,
        quote=Quote(float(rate), QuoteKind.ParRate),
        curve=str(swap.rate_index),
    )


def spread_helper(
    *, spread: float, tenor: str = "10Y", as_of=None, effective=None, maturity=None,
    rate_index: str = "USD.UST-OTR.1D", over: str = "USD.SOFR.1D",
    currency: str = "USD", funding_id: str = "STDCSA", registry: ConventionRegistry = default_registry,
) -> SpreadHelper:
    """Par spread of ``rate_index`` over ``over`` for one tenor: the quoted ASW that pins a UST-OTR pillar."""
    swap = swap_helper(
        rate=spread, tenor=tenor, as_of=as_of, effective=effective, maturity=maturity, rate_index=rate_index,
        currency=currency, funding_id=funding_id, registry=registry,
    )
    base = swap_helper(
        rate=0.0, tenor=tenor, as_of=as_of, effective=effective, maturity=maturity, rate_index=over,
        currency=currency, funding_id=funding_id, registry=registry,
    )
    return SpreadHelper(swap=swap, over=base, quote=Quote(float(spread), QuoteKind.ParSpread), curve=swap.curve)


def futures_helper(
    *,
    price: float,
    contract: str,
    month: str | tuple[int, int],
    as_of,
    convexity: float | object = 0.0,
    rate_index: str = "USD.SOFR.1D",
    currency: str = "USD",
    funding_id: str = "STDCSA",
) -> FuturesHelper:
    future = SofrFuture.from_contract_month(
        contract=contract,
        month=month,
        as_of=as_of,
        funding_id=funding_id,
    )
    if curve_name(currency, rate_index) != str(future.rate_index):
        raise ValueError("SOFR futures require USD.SOFR.1D")
    return FuturesHelper(
        future=future,
        quote=Quote((100.0 - float(price)) / 100.0, QuoteKind.FuturesRate),
        curve=str(future.rate_index),
        convexity=convexity,
    )

