# Composed legs

Rates products use [`Leg`](../packages/finance/src/quant_toolkit/finance/instruments/leg/)
contracts for recurring cashflows. A leg holds its dating terms, one coupon definition, a principal and the fixing
conventions. [`leg_spec`](../packages/finance/src/quant_toolkit/finance/pricing/pricers/legs.py)
lowers it to the numeric `LegSpec` the compiler assembles into `KernelInputs`. The
[pricing architecture](pricing_architecture.md) shows the products in use.

**Why composed.** The former flat leg kept a shorthand beside the schedule that superseded it.
Replacing the flat rate left the pricer reading the old schedule, and switching dated balances
back to a bullet needed two coordinated edits. Here each decision has one owner, so replacing a
rule with a schedule, or a schedule with a rule, is one edit. Product constructors take
trader terms, resolve conventions and validate the assembled legs in one call.

## Ownership

```mermaid
flowchart LR
    Product[Product constructor] --> Leg
    Coupon[Coupon rule or dated events] --> Leg
    Principal[Principal] --> Leg
    Terms[Amortization rule or dated balances] --> Principal
    Exchange[Exchange instructions] --> Principal
    Pay[Payment convention] --> Leg
    Obs[Observation convention] --> Leg
    Leg -->|leg_spec| LegSpec --> KernelInputs --> Engines
    Payment[Known fee or premium] --> Discount[Discount by currency and funding ID]
```

| Owner | Contractual responsibility |
| --- | --- |
| Product | Pay or receive direction, leg pairing, product-specific checks and funding convention. Validates its legs. A swaption takes its direction and single strike from the underlying swap. |
| `Leg` | Effective, maturity and regular dates, currency and optional funding override. |
| `Leg.payment` | Frequency, day count, roll, direction, accrual and payment calendars, business-day adjustments and payment delay. |
| `Leg.coupon` | One `FixedCoupon`, `FloatingCoupon` or `CouponSchedule`. A single rule follows the effective date. Dated events retain their anchors when the leg moves. |
| `Leg.observation` | Reset frequency, fixing convention and calendar, lookback style, lookback and lockout across floating segments. |
| `Leg.principal` | Unsigned opening notional, an `Amortization` rule or `NotionalSchedule`, and `PrincipalExchange`. The opening amount applies until the first scheduled change. |
| `Payment` | One unconditional signed amount, currency, settlement date and funding identifier: an unwind fee, an upfront amount on an off-market swap, an option premium. |

Contractual terms live in `instruments`, date and balance calculations in `instruments/schedules`,
and the mapping to `LegSpec` in pricing. A product with different contractual checks or exercise
rights merits its own class. To change a coupon or amortization pattern, supply the
corresponding terms on the leg.

The leg's `funding_id` overrides product funding. With no override, products default to `STDCSA`.
Pricing and calibration resolve the key in the leg currency.

## Build and edit a leg

```python
from dataclasses import replace

from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency
from quant_toolkit.finance.instruments import AmortizationType, PrincipalExchange
from quant_toolkit.finance.instruments.leg import (
    Amortization, CouponEvent, CouponSchedule, FixedCoupon, FloatingCoupon, Leg,
    NotionalEvent, NotionalSchedule, ObservationConvention, PaymentConvention, Principal, RateKind,
)
from quant_toolkit.finance.products import FixedFloatSwap

start = Date(2026, 1, 15)
step = Date(2028, 1, 15)
fixed = Leg(
    effective=start, maturity=Date(2031, 1, 15), currency="USD", principal=Principal(1e6),
    payment=PaymentConvention(payment_frequency=Frequency.Quarterly, day_count_method=DayCountMethod.Actual360),
    coupon=FixedCoupon(0.04),
)
floating = fixed.replace(
    coupon=FloatingCoupon(CurveKey.projection("USD", "SOFR"), rate_kind=RateKind.Compounded),
    observation=ObservationConvention(reset_frequency=Frequency.Daily),
)
assert floating.principal is fixed.principal
swap = FixedFloatSwap(fixed_leg=fixed, floating_leg=floating)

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
assert bullet.principal.amortization == Amortization()  # one edit replaced the dated balances
```

## Coupon rules and validation

`CouponEvent(start_date, coupon)` holds the same `FixedCoupon` or `FloatingCoupon` used on a flat
leg. Each rule carries the engine's `RateKind`. Floating rules take an explicit projection
`CurveKey`. Margin treatment, spread and bounds lower directly to the compiled columns.

- Construction, replacement and document loading defer validation. Products validate their legs
  when they are built, collecting child findings through
  [`_validation_components()`](validation_design.md). `validate(None)` returns the complete report
  with indexed child paths.
- The leg checks coverage, a common projection key, reset cadence, amortization dates and
  frequencies. Missing dates skip only the checks that need them. Averaging and compounding
  require an explicit reset frequency, daily for an overnight index.
- Compilation assumes valid terms and checks what needs the generated grid: a dated coupon or
  balance event must start an accrual period. Anchors roll with the accrual boundaries, so an
  event on a weekend roll date governs the rolled period. Market binding checks curves and fixings.
- A fixed step-up is wholly fixed but has no single strike, and a fixed-to-floating leg is neither
  fixed nor floating. Both fail the vanilla swaption pairing check. Equal fixed events define one strike.
- Accessors such as `leg.notional`, `leg.fixed_rate`, `leg.is_fixed`, `leg.is_floating` and
  `leg.has_floating` are read-only views. The dataclasses and event tuples are frozen; treat shared
  `Date` and `Term` objects as read-only.

```python
incomplete = floating.replace(effective=None, principal=Principal(-1))
report = incomplete.validate(None)
assert len(report.failures) == 2
assert any(error.path == "principal.notional" for error in report.failures)
```

## Principal and settlement

Amortization determines the balance that earns interest. Exchange instructions determine whether
changes in that balance move cash. An amortizing swap and a loan can both accrue on 100, 75, 50
and 25: the swap exchanges no principal, while the loan pays out 100 initially and receives four
repayments of 25 (signs from the lender's perspective).

`Unused` exchanges nothing, `Initial` exchanges the opening balance, `Final` settles each balance
change and the remaining balance, and `Both` combines the two. The name `Final` is misleading for
amortizers; revisit it when independently dated principal exchanges have a concrete use case.

| Amortization field | Meaning |
| --- | --- |
| `start` | First amortizing period starts here. Earlier periods are interest-only. Defaults to the effective date. |
| `end` | Extinguish the remaining balance here. Defaults to maturity and cannot exceed it. |
| `term` | Size scheduled payments over this horizon starting at `start`. Defaults to the window through `end`. |
| `frequency` | Principal payment cadence. Defaults to the coupon frequency. Principal dates must align with the coupon grid. |

For a ten-year loan with two years of interest only and a 30-year amortization term, payments are
sized over 30 years from year two and the remaining balance falls due at year ten. The
[amortization tests](../packages/finance/src/quant_toolkit/finance/tests/unit/instruments/test_amortization.py)
also cover an early balloon and slower principal payments.

## Fees and premiums

An upfront payment on an off-market swap, an unwind fee or an unconditional swaption premium
settles on its own date. Keep that cash separate from the coupon and outstanding balance. Pass the
product's `funding_id` to discount it on the same curve, or name a different one.

```python
from quant_toolkit.finance.instruments.payment import Payment
from quant_toolkit.finance.pricing.pricers.payments import payment_pvs

fee = Payment(payment_date=start, amount=-2_500, currency=swap.currency, funding_id=swap.funding_id)
assert fee.discount_curve == "USD.STDCSA"
# With a market bound, payment_pvs([fee], market)[0] gives the fee PV in USD.
```

The [payment calculator](../packages/finance/src/quant_toolkit/finance/pricing/pricers/payments.py)
returns one signed PV per payment in its original currency. Sum a fee with the product PV once,
when both are in the same currency and on the same quantity basis. A single-period leg with a 0%
coupon and a final exchange reproduces a fee's PV, but adds a coupon row that also reports an
annuity, so known cash belongs on the payment path. An exercise-contingent fee belongs in the
exercise decision until the obligation is known.

## Persistence

Save legs and products directly. Documents carry authored terms only: a curve key is stored as text
and restored as a `CurveKey`, and no derived classification or pricing grid is persisted. The
version 1 fixtures for legs and enclosing products were refreshed for `PaymentConvention`.
Older flat payment fields must be moved into `payment` before loading those documents. The
[shared serializer and versioning rules](../packages/common/src/quant_toolkit/common/object/README.md)
govern every later change.

## Construction cost

Microseconds per leg on Python 3.14.2, best of five samples of 2,000 calls. Plain construction
defers validation. The shared case reuses a principal. "Through compilation" adds validation,
lowering to `LegSpec` (payment and observation grids, coupon terms, balances, principal flows) and
assembling `KernelInputs`. Market binding and pricing are excluded. Timings are machine-specific.

| Contract | Leg | Shared principal | Leg + validation | Through compilation |
| --- | ---: | ---: | ---: | ---: |
| Fixed bullet | 1.5 | 1.2 | 4.9 | 69 |
| Compounded SOFR (daily fixings) | 2.4 | 2.2 | 6.9 | 150 |
| Straight-line amortization | 2.0 | 1.2 | 5.2 | 136 |
| Dated coupons and balances | 2.4 | 1.8 | 11.2 | 100 |

Grid generation is most of the compiled cost, and it is paid once per compiled program, not per
scenario.

```bash
python -m pytest --no-cov -s packages/finance/src/quant_toolkit/finance/tests/performance/test_leg_construction_perf.py
```

## Later work and open questions

- **Composite legs.** A composite layer can join legs end to end (piecewise-regular dating) and
  later carry one phase's closing balance into the next without a redemption and redraw. Define
  which phase owns settlement and how fixings cross the boundary.
- **Balance calculations.** A proposed `PrincipalProfile` reconciles each period using
  `closing = opening + advances + capitalized_interest - scheduled_principal - unscheduled_principal`.
  Capitalized interest grows the debt without a cash advance. For negative amortization, distinguish
  accrued, paid and capitalized interest before inferring cash from balance changes. Keep behavioural
  prepayments separate from contractual terms and specify whether to recast payments or shorten the term.
- **Scenario-dependent balances.** Sharing a `Principal` shares terms. Level-pay balances also
  depend on rates and dates. For floating level-pay, project rates before solving balances,
  then use opening balances for coupon amounts. Keep the recurrence in a batched kernel.
  The [finance DAG design](dags/DAG-Financial-Math-and-Domain-Graphs.md#2c-schedules-and-instrument-compilation--separate-geometry-from-balances)
  describes reuse across PV, interest income and risk. A bullet need not allocate a full profile.
- **FX resets.** Keep FX fixing date, FX value date and payment date distinct. Use realized fixings
  when available and the appropriate collateral-consistent forwards for future resets. Share the
  resolved notional across coupon and exchange calculations. See the [FX proposal](yield_curve_group_plan.md#4-fx-proposal).
- **Trade and position ownership.** Keep contractual settlement on the product. The
  [portfolio design](portfolio_and_scenarios.md#trades-and-lots) covers fees, executions and open lots.
