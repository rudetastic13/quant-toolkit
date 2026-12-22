# SOFR futures

The [contract builder](../packages/finance/src/quant_toolkit/finance/products/stir.py)
resolves reference dates and the observation rule. The [futures program](../packages/finance/src/quant_toolkit/finance/pricing/pricers/futures.py)
compiles one unit-notional leg per contract using the shared rate kernels.

## Contracts and reference dates

| Contract | Accepted months | Reference window used by the builder | Coupon rule |
| --- | --- | --- | --- |
| SR1 | Every month | First weekday of the month to the first weekday of the next month | Arithmetic average |
| SR3 | March, June, September, December | Quarterly IMM date to the next quarterly IMM date | Geometric compounding |

End dates are exclusive. `imm_date` resolves the third Wednesday of a quarterly month.
Use dealer roots `SER` and `SFR` or exchange roots `SR1` and `SR3`. Pass `as_of`
to reject expired contracts or resolve a single-digit year to the earliest live
contract. The reference leg uses the `no_holidays` calendar.

```python
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.products import SofrFuture

as_of = Date(2026, 6, 1)
future = SofrFuture("SFRZ26", as_of=as_of, contracts=2, entry_price=96.0, convexity=0.0001)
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
converts the quoted price to a decimal futures rate. Calibration and template risk both
compare the curve forward plus the helper’s convexity adjustment with that rate.
Pass the adjustment explicitly when building a helper. The contract used for pricing
and the helper are independent.

```python
from quant_toolkit.finance.pricing.calibration import futures_helper

helper = futures_helper(
    price=96.0, contract="SR3", month="Z26", as_of=as_of, convexity=0.0001,
)
np.testing.assert_allclose(helper.quote.value, 0.04)
np.testing.assert_allclose(helper.residual(market), helper.implied(market) - 0.04)
```

The default adjustment is zero. A decimal adjustment stays fixed during the solve.
A callable receives each trial market. For callable adjustments the quote Jacobian
adds central differences on the futures program’s curve blocks to the forward adjoint.
Keep any additional model inputs fixed during these bumps.

For a future Hull–White model, match the settlement rule of each contract. SR3 compounds
daily fixings in arrears. Test a partially realized quarter with known fixings held fixed
and a shrinking projection window. SR1 averages daily rates over the month.
The calibration code leaves model selection and parameter fitting to the caller.
