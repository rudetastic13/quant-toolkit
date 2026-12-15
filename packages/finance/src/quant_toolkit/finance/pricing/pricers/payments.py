"""Discount known cash payments without creating coupon or principal flows."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from quant_toolkit.finance.instruments.payment import Payment
from quant_toolkit.finance.markets.context import MarketContext


def payment_pvs(payments: Sequence[Payment], market: MarketContext) -> NDArray[np.float64]:
    """Discount signed amounts, grouping date queries by funding curve.

    Parameters
    ----------
    payments : sequence of Payment
        Unconditional payments in any order, including fees and premiums.
    market : MarketContext
        Discount curves at the valuation date.

    Returns
    -------
    ndarray of float64, shape (n_payments,)
        Signed PV in each payment's own currency, in input order. Earlier
        payments have zero PV. Payments on the valuation date are included.
        Convert currencies before aggregating a multi-currency result.
    """
    values = np.zeros(len(payments), dtype=np.float64)
    dates = np.empty(len(payments), dtype="datetime64[D]")
    groups: dict[str, list[int]] = {}
    for i, payment in enumerate(payments):
        dates[i] = payment.payment_date.to_numpy()
        if dates[i] >= market.origin:
            values[i] = payment.amount
            groups.setdefault(payment.discount_curve, []).append(i)

    for key, rows in groups.items():
        values[rows] *= market[key].discount_factor(dates[rows])
    return values
