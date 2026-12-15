# Composed leg prototype

See the [design decision](leg_design.md) for the target API and the
[pricing work plan](pricing_backlog.md) for what remains before product cutover.

The [experimental Leg module](../packages/finance/src/quant_toolkit/finance/instruments/leg.py)
sits alongside `CommonInstrument`. Existing products and pricers keep their current interfaces.
A leg combines a coupon and a principal. The principal holds the opening notional, the
amortization rule or explicit balance schedule, and the exchange instructions.

## Build and edit a contract

```python
from dataclasses import replace

from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency
from quant_toolkit.finance.instruments import AmortizationType, CouponType, PrincipalExchange
from quant_toolkit.finance.instruments.leg import (
    Amortization, FixedCoupon, FloatingCoupon, Leg, ObservationConvention, Principal,
)
from quant_toolkit.finance.instruments.resolution import Swap
from quant_toolkit.finance.instruments.schedules import CouponSchedule, FixedCouponEvent, NotionalEvent, NotionalSchedule

start = Date(2026, 1, 15)
step = Date(2028, 1, 15)
fixed = Leg(
    effective=start, maturity=Date(2031, 1, 15), currency="USD", principal=Principal(1e6),
    payment_frequency=Frequency.Quarterly, day_count_method=DayCountMethod.Actual360,
    coupon=FixedCoupon(0.04),
)
floating = fixed.replace(
    coupon=FloatingCoupon("USD.SOFR.1D", coupon_type=CouponType.GeometricAveraged),
    observation=ObservationConvention(reset_frequency=Frequency.Daily),
)
assert floating.principal is fixed.principal
swap = Swap(
    receive_leg=fixed.to_common_instrument(), pay_leg=floating.to_common_instrument(),
    currency="USD", index_name="USD.SOFR.1D",
)

loan = fixed.replace(
    principal=Principal(
        fixed.notional,
        amortization=Amortization(AmortizationType.StraightLine, frequency=Frequency.Annually),
        exchange=PrincipalExchange.Both,
    ),
)
balances = NotionalSchedule([NotionalEvent(step, 750_000)])
scheduled = loan.replace(
    coupon=CouponSchedule([FixedCouponEvent(start, 0.04), FixedCouponEvent(step, 0.05)]),
    principal=replace(loan.principal, amortization=balances),
)
bullet = scheduled.replace(coupon=FixedCoupon(0.045), principal=replace(scheduled.principal, amortization=Amortization()))
assert scheduled.is_fixed and not scheduled.is_constant_coupon
assert bullet.fixed_rate == 0.045
assert bullet.principal.exchange is PrincipalExchange.Both
assert bullet.to_common_instrument().notional_schedule is None
```

## Fees and premiums

An upfront payment on an off-market swap, an unwind fee or an unconditional swaption premium
can settle on its own date. Keep that cash separate from the coupon and outstanding balance.
Use the same discounting convention as the product by passing its `funding_id`, or specify
a different one for the payment.

```python
from quant_toolkit.finance.instruments.payment import Payment
from quant_toolkit.finance.pricing.pricers.payments import payment_pvs

fee = Payment(payment_date=start, amount=-2_500, currency=swap.currency, funding_id=swap.funding_id)
assert fee.discount_curve == "USD.STDCSA"
# With a market bound, payment_pvs([fee], market)[0] gives the fee PV in USD.
```

The [payment calculator](../packages/finance/src/quant_toolkit/finance/pricing/pricers/payments.py)
returns one signed PV per payment in its original currency. Sum a fee with the product PV once
when both are in the same currency and on the same quantity basis. A payment contingent on
exercise belongs in the exercise decision until the obligation becomes unconditional.

A single-period leg with a zero coupon and unused day count has zero interest. A final principal
exchange on that leg gives the same PV as the standalone payment, with an additional zero coupon row.

## Design boundaries

- Construction validates terms. A single rate follows the effective date. Explicit events retain their dates.
  Scheduled floating events must name one common index, which unnamed events can inherit.
- The opening notional applies until the first scheduled balance change. `PrincipalExchange` determines
  whether balance changes settle. The existing compiler builds grids and resolves static balances.
- Sharing `Principal` shares contractual terms. A level-pay balance path still depends on the
  leg's rate and dates. Linked balances between periods of a composite instrument remain future work.
- `Leg` and its new components are frozen. Treat referenced schedules, dates and terms as read-only.
  Editing a shared object in place bypasses construction checks.
- Use `to_common_instrument()` for current product constructors and JSON serialization. Loading that
  document returns a `CommonInstrument`. The [new product documents](leg_design.md#product-serialization-reset)
  will load composed legs directly once the migration is complete.

## Construction cost

Microseconds per leg on an arm64 machine running Python 3.12.16, best of five samples of 2,000 calls.
Each timed call creates the contract and coupon. The shared column reuses a validated principal,
including its balance schedule in the last row. Other columns construct all supplied terms.
The benchmark compares serialized terms outside the timer. It excludes grid generation and pricing.

| Contract | CommonInstrument | Leg | Leg with shared principal | Leg plus conversion |
| --- | ---: | ---: | ---: | ---: |
| Fixed bullet | 5.6 | 3.7 | 2.9 | 10.6 |
| Compounded SOFR | 6.3 | 5.4 | 4.7 | 13.5 |
| Straight-line amortization | 5.5 | 5.8 | 3.9 | 12.8 |
| Dated coupons and balances | 4.9 | 6.2 | 4.8 | 11.2 |

The baseline is `CommonInstrument` at `97fc50a`. With a fresh principal, the prototype
constructs flat coupons faster and spends more time on straight-line and explicitly scheduled
legs. The prototype also checks dated coupon terms and scheduled balances at construction.

A flat `Leg` defers creating a single-event schedule. Conversion constructs and validates a second
contract, so the combined path costs more. The next useful comparison is direct compilation from
`Leg`, checking the same numerical inputs and measuring total time through compilation.

```bash
python -m pytest --no-cov -s packages/finance/src/quant_toolkit/finance/tests/performance/test_leg_construction_perf.py
```
