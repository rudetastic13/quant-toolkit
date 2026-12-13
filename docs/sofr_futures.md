# SOFR futures

The [contract builder](../packages/finance/src/quant_toolkit/finance/instruments/resolution/futures.py)
resolves reference dates and the observation rule. The [futures program](../packages/finance/src/quant_toolkit/finance/pricing/pricers/futures.py)
compiles one unit-notional leg per contract using the shared rate kernels.

## Contracts and reference dates

| Contract | Accepted months | Reference window used by the builder | Coupon rule |
| --- | --- | --- | --- |
| SR1 | Every month | First weekday of the month to the first weekday of the next month | Arithmetic average |
| SR3 | March, June, September, December | Quarterly IMM date to the next quarterly IMM date | Geometric compounding |

End dates are exclusive. `imm_date` resolves the third Wednesday of a quarterly month.
The builder accepts `"Z26"`, `"2026-12"` or `(2026, 12)` and rejects a reference period
that has ended by `as_of`. The reference leg uses the `no_holidays` calendar.

```python
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.instruments.resolution.futures import SofrFuture

as_of = Date(2026, 6, 1)
future = SofrFuture.from_contract_month(
    contract="SR3", month="Z26", as_of=as_of, contracts=2, entry_price=96.0,
    convexity=0.0001,
)
assert future.ref_start == Date(2026, 12, 16)
assert future.ref_end == Date(2027, 3, 17)
```

## Pricing and risk

Use the same projection and funding keys as the [swap examples](pricing_architecture.md).
The following flat curve is a synthetic test input.

```python
import numpy as np
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import YieldCurve
from quant_toolkit.finance.pricing.pricers import FuturesPricer

dates = np.array(["2026-06-01", "2027-06-01"], dtype="datetime64[D]")
sofr = YieldCurve.build(dates, np.array([1.0, np.exp(-0.04)]), key="USD.SOFR.1D")
market = MarketContext(as_of)
market.add(sofr, funding_names=["USD.STDCSA"])

program = FuturesPricer().compile([future])
result = program.price(market)
np.testing.assert_allclose(result.model_rate, result.forward_rate + future.convexity)
np.testing.assert_allclose(result.model_price, 100 * (1 - result.model_rate))
```

The program computes `pnl = (model_price - entry_price) / 0.01 * point_value * contracts`.
Without an entry price, `pnl` is NaN and `result.value` reports zero.
Use `program.risk(market, "USD.SOFR.1D")` for the separate rate, price and P&L gradients.
For quote risk across a book see [RiskTemplate](risk_and_engine_design.md).

## Calibration

The [helper](../packages/finance/src/quant_toolkit/finance/pricing/calibration/instruments.py)
converts the quoted price to a decimal futures rate. Its `implied` method reads the curve
forward. The residual subtracts the futures rate adjusted for convexity. Pass the adjustment
explicitly when building a helper. The contract used for pricing and the helper are independent.

```python
from quant_toolkit.finance.pricing.calibration import futures_helper

helper = futures_helper(
    price=96.0, contract="SR3", month="Z26", as_of=as_of, convexity=0.0001,
)
np.testing.assert_allclose(helper.quote.value, 0.04)
np.testing.assert_allclose(helper.residual(market), helper.implied(market) - 0.0399)
```

The helper accepts a decimal adjustment or a callable taking the trial market. The default
is zero. Model-derived adjustments such as Ho-Lee or Hull-White remain open work. For a
mixed strip, check pillar dates for collisions before calibration.
