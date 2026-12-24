"""Prepare a pillar-ordered strip once and reprice its quotes at each trial market."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from quant_toolkit.finance.instruments.priceable import compile_instruments
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.rate_generator import RateGenerator

from .instruments import (
    CalibrationInstrument,
    DepositHelper,
    FraHelper,
    FuturesHelper,
    SpreadHelper,
    SwapHelper,
    compile_swap_quotes,
)

if TYPE_CHECKING:
    from quant_toolkit.finance.pricing.risk.jacobian import QuoteJacobian


class QuoteBatch:
    """Group built-in helpers by calculation and scatter results back into solver order.

    Quotes are separate from the compiled programs, so with_quotes can price the
    same strip against new market levels. Set derivatives to share one prepared
    QuoteJacobian between solves on the same curve geometry.
    """

    derivatives: QuoteJacobian | None = None

    def __init__(self, helpers: Sequence[CalibrationInstrument], *, require_quotes: bool = True) -> None:
        # Risk templates may contain unquoted instruments with NaN market quotes.
        self.targets = tuple(h.curve for h in helpers)
        self.quotes = np.array([h.quote.value for h in helpers], dtype=np.float64)
        if require_quotes and not np.isfinite(self.quotes).all():
            raise ValueError("calibration requires a finite market quote at every pillar")

        swaps, futures = [], []
        money = defaultdict(list)
        self.other = []
        for row, h in enumerate(helpers):
            # Subclasses may override residual(), so only batch the known implementations.
            if type(h) in (SwapHelper, SpreadHelper):
                swaps.append((row, h))
            elif type(h) is FuturesHelper:
                futures.append((row, h))
            elif type(h) in (DepositHelper, FraHelper):
                product = h.deposit if isinstance(h, DepositHelper) else h.fra
                money[h.curve, product.day_count_method].append((row, product))
            else:
                self.other.append((row, h))

        self.money = [
            (
                key,
                day_count,
                np.array([i for i, _ in group]),
                np.array([p.effective.to_numpy() for _, p in group]),
                np.array([p.maturity.to_numpy() for _, p in group]),
            )
            for (key, day_count), group in money.items()
        ]
        self.swaps = compile_swap_quotes([h for _, h in swaps]) if swaps else None
        if swaps:
            swap_rows = np.array([i for i, _ in swaps])
            basis = np.array([isinstance(h, SpreadHelper) for _, h in swaps])
            self.basis = np.flatnonzero(basis)
            self.basis_rows = swap_rows[basis]
            self.vanilla_rows = swap_rows[~basis]
            self.measures = ("par_spread",) if self.basis.size else ()
            # Reuse both signed leg PVs directly, just like the unit-coupon scalar helper.
            first = 2 * np.flatnonzero(~basis)
            pay_fixed = np.array([not h.swap.receive_fixed for _, h in swaps if isinstance(h, SwapHelper)], dtype=bool)
            self.fixed = first + pay_fixed
            self.floating = first + ~pay_fixed

        self.futures = compile_instruments([h.future for _, h in futures]) if futures else None
        if futures:
            self.future_rows = np.array([i for i, _ in futures])
            self.adjustments = np.array([0.0 if callable(h.convexity) else float(h.convexity) for _, h in futures])
            self.dynamic = [(i, h) for i, h in futures if callable(h.convexity)]

    def with_quotes(self, quotes: np.ndarray) -> QuoteBatch:
        """Replace the quotes, in row order and quote units, and share all compiled programs.

        Custom helpers read their own quote, so they are copied with the new value.
        """
        out = copy(self)
        out.quotes = quotes
        out.other = []
        for row, helper in self.other:
            helper = copy(helper)
            helper.quote = replace(helper.quote, value=float(quotes[row]))
            out.other.append((row, helper))
        return out

    def residuals(self, market: MarketContext) -> np.ndarray:
        """Return fresh decimal-rate residuals. Solvers may retain previous evaluations."""
        values = np.zeros_like(self.quotes)
        rates = RateGenerator(market)
        for key, day_count, rows, starts, ends in self.money:
            values[rows] = rates.simple_rate(key, starts, ends, day_count)
        if self.swaps is not None:
            result = self.swaps.price(market, self.measures)
            if self.fixed.size:
                fixed_pv = result.leg_pv[self.fixed]
                if np.any(np.abs(fixed_pv) < 1e-16):
                    raise ZeroDivisionError("unit fixed-leg annuity is zero; par rate is undefined")
                values[self.vanilla_rows] = -result.leg_pv[self.floating] / fixed_pv
            if self.basis.size:
                values[self.basis_rows] = result.get("par_spread")[self.basis]
        if self.futures is not None:
            values[self.future_rows] = self.futures.program.reprice(market).rate + self.adjustments
            for i, helper in self.dynamic:
                values[i] += helper.convexity_adjustment(market)
        values -= self.quotes
        for i, helper in self.other:
            values[i] = helper.residual(market)
        return values
