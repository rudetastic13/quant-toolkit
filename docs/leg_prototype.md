# Composed leg contracts

See the [design decision](leg_design.md) for the target API and the
[pricing work plan](pricing_backlog.md) for what remains before product cutover.

The [Leg package](../packages/finance/src/quant_toolkit/finance/instruments/leg/)
sits alongside `CommonInstrument`. Existing products and pricers keep their current interfaces.
A leg combines a coupon and a principal. The principal holds the opening notional, the
amortization rule or explicit balance schedule, and the exchange instructions.

## Build and edit a contract

```python
from dataclasses import replace

from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency
from quant_toolkit.finance.instruments import AmortizationType, PrincipalExchange
from quant_toolkit.finance.instruments.leg import (
    Amortization, CouponEvent, CouponSchedule, FixedCoupon, FloatingCoupon, Leg,
    NotionalEvent, NotionalSchedule, ObservationConvention, Principal, RateKind,
)
from quant_toolkit.finance.instruments.resolution import Swap

start = Date(2026, 1, 15)
step = Date(2028, 1, 15)
fixed = Leg(
    effective=start, maturity=Date(2031, 1, 15), currency="USD", principal=Principal(1e6),
    payment_frequency=Frequency.Quarterly, day_count_method=DayCountMethod.Actual360,
    coupon=FixedCoupon(0.04),
)
floating = fixed.replace(
    coupon=FloatingCoupon(CurveKey.projection("USD", "SOFR"), rate_kind=RateKind.Compounded),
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
balances = NotionalSchedule((NotionalEvent(step, 750_000),))
scheduled = loan.replace(
    coupon=CouponSchedule((CouponEvent(start, fixed.coupon), CouponEvent(step, FixedCoupon(0.05)))),
    principal=replace(loan.principal, amortization=balances),
)
bullet = scheduled.replace(coupon=FixedCoupon(0.045), principal=replace(scheduled.principal, amortization=Amortization()))
scheduled.validate()
assert Leg.from_json(scheduled.to_json()) == scheduled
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

## Validation and persistence

Low-level construction, replacement and document loading defer validation. Validate a complete leg
explicitly, or [declare it as a component](validation_design.md) of a product. The temporary `to_common_instrument()`
adapter checks the assembled leg before translating it for today's pricers.

```python
incomplete = floating.replace(effective=None, principal=Principal(-1))
report = incomplete.validate(None)
assert len(report.failures) == 2
assert any(error.path == "principal.notional" for error in report.failures)
```

- Provide a projection `CurveKey` for each floating rule. A simple float uses `RateKind.Float`.
  Averaging and compounding require an explicit reset frequency, daily for an overnight index.
- A flat coupon follows the effective date. Explicit events retain their dates. Use tuples for
  the event sequences. The opening notional applies until the first balance change.
- `PrincipalExchange` determines settlement. Sharing a principal shares terms. A level-pay
  balance path still depends on rates and dates.
- The dataclasses and event sequences are frozen. Treat the shared `Date` and `Term` objects as
  read-only, including curve tenors.
- Save the leg directly. The JSON document stores a curve key as text and restores it as a
  `CurveKey`. No derived classifications or pricing grids are persisted.

## Construction cost

Microseconds per leg on Python 3.12.16, best of five samples of 2,000 calls. Each column includes
construction. The shared case reuses a principal. The validation column calls `leg.validate()`
once. Conversion includes validation and rebuilding the legacy representation. The comparison
checks serialized terms outside the timer and excludes grid generation and pricing.

| Contract | CommonInstrument | Leg | Shared principal | Leg + validation | Leg + conversion |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed bullet | 5.6 | 1.6 | 1.4 | 4.6 | 11.7 |
| Compounded SOFR | 6.3 | 2.6 | 2.3 | 6.6 | 15.8 |
| Straight-line amortization | 5.4 | 2.2 | 1.4 | 4.9 | 11.6 |
| Dated coupons and balances | 4.6 | 2.8 | 2.1 | 9.7 | 15.9 |

`CommonInstrument` validates at construction. Compare it with the validation column for
the cost of a checked leg. Dated contracts now validate every event and coupon. The original
prototype reused legacy events in the adapter and recorded 2.29× the legacy construction cost
for dated terms. Rebuilding them now takes about 3.5× including validation. Construction through
compilation is measured separately in
[test_leg_compilation_perf.py](../packages/finance/src/quant_toolkit/finance/tests/performance/test_leg_compilation_perf.py):
the direct path is 0.9–1.0× the `CommonInstrument` path for flat legs and 1.2× for dated terms.

```bash
python -m pytest --no-cov -s packages/finance/src/quant_toolkit/finance/tests/performance/test_leg_construction_perf.py
```
