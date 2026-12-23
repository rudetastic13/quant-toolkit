"""template_jacobian — ``∂quote/∂z`` of calibration instruments over every curve they touch.

A :class:`~quant_toolkit.finance.pricing.calibration.instruments.CalibrationInstrument` carries one quoted
measure (a par rate, basis spread, simple rate or futures rate) and knows how to compute it off a market.
This module differentiates that measure with respect to the market's curve parameters, laid out
by :class:`~quant_toolkit.finance.pricing.engines.layout.ParamLayout` (one block per owning key), and returns
the rows as a :class:`~quant_toolkit.finance.pricing.risk.pillar.PillarRisk` whose "positions" are the
instruments and whose ``pv`` is their implied quote.

Rows are batched by kind: every swap helper is lowered into one leg program and differentiated
in one adjoint sweep (then the par-rate quotient rule per instrument), futures helpers into one
futures program, deposits and FRAs through their curve's exact affine map.  Rows come back in
the order the helpers were given.

:func:`calibration_jacobian` is the calibrator's view of the same routine: the block of the key
being calibrated, which is exactly the parameters it owns.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from quant_toolkit.finance.dates import period_fractions
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.rate_generator import RateGenerator
from quant_toolkit.finance.pricing.calibration.batch import QuoteBatch
from quant_toolkit.finance.pricing.engines.layout import ParamLayout
from quant_toolkit.finance.pricing.risk.pillar import PillarRisk
from quant_toolkit.finance.pricing.types import Backend

FloatArray = np.ndarray


def _label(helper) -> str:
    return f"{helper.curve} {np.datetime_as_string(np.datetime64(helper.pillar_date, 'D'))}"


def _scatter(rows: FloatArray, source: ParamLayout, target: ParamLayout, into: FloatArray, indices: np.ndarray) -> None:
    """Place program gradients in quote order and owning-key column order."""
    for key, src in source.block_slices.items():
        into[indices, target.block_slices[key]] = rows[:, src]


class QuoteJacobian:
    """Differentiate one compiled quote batch on fixed market geometry.

    Reuse the programs, ownership layout and log-discount derivatives across
    trial parameter values. Only the primal values and adjoints vary.
    """

    def __init__(self, batch: QuoteBatch, market: MarketContext, curves: Sequence[str] = ()) -> None:
        if batch.other:
            raise NotImplementedError(f"no template Jacobian for helper type {type(batch.other[0][1]).__name__}")
        self.batch = batch
        names = list(batch.targets)
        if batch.swaps is not None:
            names.extend(batch.swaps.inputs.curve_names)
        if batch.futures is not None:
            names.extend(batch.futures.program.inputs.curve_names)
        names.extend(curves)
        self.layout = ParamLayout.build(market, dict.fromkeys(names))
        self.money = []
        for key, basis, indices, starts, ends in batch.money:
            curve = market[key]
            tau = period_fractions(basis, starts, ends)
            live = (starts >= curve.origin) & (tau > 0)
            # Fixed resets have no curve risk. For projected rows dR = (R + 1/tau) d(log D_s - log D_e).
            jac = np.zeros((len(indices), self.layout.n_params))
            if live.any():
                dates = np.concatenate((starts[live], ends[live]))
                _, weights = curve.zero_curve.log_df_affine(curve.to_x(dates))
                start, end = np.split(weights, 2)
                np.add.at(jac, np.ix_(live, self.layout.column_maps[key]), start - end)
            self.money.append((indices, jac, np.divide(1.0, tau, out=np.zeros_like(tau), where=live)))

        if batch.swaps is not None and batch.basis.size:
            ki = batch.swaps.inputs
            self.legs = np.asarray(batch.swaps.spread_legs)
            counts = np.diff(np.append(ki.leg_offsets, ki.n_flows))
            quoted = np.zeros(ki.n_legs, dtype=bool)
            quoted[self.legs] = True
            flows = np.flatnonzero(np.repeat(quoted, counts))
            self.flows = flows
            self.offsets = np.cumsum(counts[self.legs]) - counts[self.legs]
            self.coupons = ki.sign[flows] * ki.notional[flows] * ki.period_frac[flows]
            self.coupons[ki.is_principal[flows]] = 0.0
            # dA = sum(signed notional * accrual * DF * d log DF).
            # Use the discount curve directly, even if the floating coupon is zero.
            self.discount_jac = np.zeros((flows.size, self.layout.n_params))
            for ci in np.unique(ki.discount_curve[flows]):
                key = ki.curve_names[ci]
                curve = market[key]
                live = (ki.discount_curve[flows] == ci) & (ki.pay_dates[flows] >= curve.origin)
                if live.any():
                    _, weights = curve.zero_curve.log_df_affine(curve.to_x(ki.pay_dates[flows[live]]))
                    np.add.at(self.discount_jac, np.ix_(live, self.layout.column_maps[key]), weights)

    def evaluate(
        self, market: MarketContext, backend: Backend | None = None, *, targets: Sequence[str] | None = None
    ) -> tuple[FloatArray, FloatArray]:
        """Return decimal implied quotes and derivatives in target order, or over all owned parameters."""
        batch = self.batch
        rows = np.zeros((batch.quotes.size, self.layout.n_params))
        implied = np.empty_like(batch.quotes)
        if batch.swaps is not None:
            result = batch.swaps.gradient(market, backend=backend)
            ki = batch.swaps.inputs
            pv = result.primal
            if batch.fixed.size:
                flow_grad = result.cashflow_index_gradient + result.cashflow_funding_gradient
                leg_grad = np.add.reduceat(flow_grad, ki.leg_offsets, axis=0)
                fixed = pv.leg_pv[batch.fixed]
                if np.any(np.abs(fixed) < 1e-16):
                    raise ZeroDivisionError("unit fixed-leg annuity is zero")
                rate = -pv.leg_pv[batch.floating] / fixed
                grad = -(leg_grad[batch.floating] + rate[:, None] * leg_grad[batch.fixed]) / fixed[:, None]
                implied[batch.vanilla_rows] = rate
                _scatter(grad, result.layout, self.layout, rows, batch.vanilla_rows)
            if batch.basis.size:
                # Par spread = contractual spread - PV / signed annuity.
                weights = self.coupons * pv.df[self.flows]
                annuity = np.add.reduceat(weights, self.offsets)
                if np.any(annuity == 0):
                    raise ZeroDivisionError("spread annuity is zero")
                da = np.add.reduceat(weights[:, None] * self.discount_jac, self.offsets, axis=0)
                shift = -pv.instrument_pv[batch.basis] / annuity
                implied[batch.basis_rows] = ki.spread[ki.leg_offsets[self.legs]] + shift
                grad = -result.instrument_total_gradient[batch.basis] / annuity[:, None]
                _scatter(grad, result.layout, self.layout, rows, batch.basis_rows)
                rows[batch.basis_rows] -= (shift / annuity)[:, None] * da

        if batch.futures is not None:
            result = batch.futures.program.gradient(market, backend=backend)
            risk = batch.futures.risk_from_gradient(result)
            _scatter(risk.rate_gradient, result.layout, self.layout, rows, batch.future_rows)
            implied[batch.future_rows] = result.primal.rate + batch.adjustments
            for i, helper in batch.dynamic:
                implied[i] += helper.convexity_adjustment(market)
                for key, block in self.layout.block_slices.items():
                    helper.add_convexity_gradient(market, key, rows[i, block])

        if batch.money:
            rates = RateGenerator(market)
            for key, basis, indices, starts, ends in batch.money:
                implied[indices] = rates.simple_rate(key, starts, ends, basis)
            for indices, jac, inverse_tau in self.money:
                rows[indices] = (implied[indices] + inverse_tau)[:, None] * jac
        if targets is not None and tuple(targets) != self.layout.blocks:
            rows = np.hstack([rows[:, self.layout.block_slice(key)] for key in targets])
        return implied, rows


def template_jacobian(
    helpers: Sequence, market, *, curves: Sequence[str] | None = None, backend: Backend | None = None
) -> PillarRisk:
    """``∂implied_k/∂z`` for every helper, over every curve block the helpers touch.

    Parameters
    ----------
    helpers : sequence of CalibrationInstrument
        Rows, in this order.
    market : MarketContext
    curves : sequence of str, optional
        Owning keys to lay the columns out over, in this order.  Every block a helper touches
        must be among them; blocks no helper touches are zero columns.  Default: the touched
        blocks in order of first appearance.
    backend : Backend
        Pin the gradient backend. Omit for automatic selection.

    Returns
    -------
    PillarRisk
        ``values`` is ``J_T`` (K, P); ``pv`` is each helper's implied quote; ``labels`` name the
        rows (``"USD.SOFR.1D 2028-06-01"`` by default).
    """
    helpers = list(helpers)
    if not helpers:
        raise ValueError("template_jacobian needs at least one helper")
    batch = QuoteBatch(helpers, require_quotes=False)
    prepared = QuoteJacobian(batch, market, () if curves is None else curves)
    layout = prepared.layout
    if curves is not None:
        missing = [b for b in layout.blocks if b not in curves]
        if missing:
            raise ValueError(
                f"helpers touch curve blocks {missing} that are not in the template's curves {list(curves)}"
            )

    implied, rows = prepared.evaluate(market, backend)
    out = PillarRisk.from_layout(layout, rows, implied, labels=[_label(h) for h in helpers])
    if curves is not None:
        return out.aligned(tuple(curves), {c: layout.pillar_dates(c) for c in curves})
    return out


def calibration_jacobian(
    helpers: Sequence, target_name: str, market, curve=None, *, backend: Backend | None = None
) -> FloatArray:
    """``∂implied/∂z`` over the parameters ``target_name`` owns: the calibrator's Jacobian.

    ``curve`` is accepted for backward compatibility and ignored.
    """
    jac = template_jacobian(helpers, market, backend=backend)
    block = ParamLayout.build(market, [target_name]).block_of(target_name)
    return np.ascontiguousarray(jac.block(block))
