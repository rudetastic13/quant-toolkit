# Composed legs and the migration from CommonInstrument

**Contracts and direct compilation implemented. Product migration pending.** Replace `CommonInstrument` with `Leg` as the contract
used by product builders. Keep the familiar product constructors and the numerical interface
from `LegSpec` through `KernelInputs`. The [contract guide](leg_prototype.md) demonstrates construction,
editing, fees and timings. The [current pricing architecture](pricing_architecture.md) still uses
`CommonInstrument`. The [work plan](pricing_backlog.md) tracks the transition.

## Why change the contract?

A flat constructor is convenient for a standard swap. Problems arise when the resulting object
retains both a shorthand and the schedule that supersedes it. Two edits expose the ambiguity
in the current [leg implementation](../packages/finance/src/quant_toolkit/finance/instruments/common_instrument.py).

- On a flat 4% leg, `leg.replace(coupon_rate=0.05)` gives 5%. The standard `dataclasses.replace`
  carries the previous schedule into construction. The flat rate reads 5% while the pricer still uses 4%.
- On a leg with dated balances, setting `amortization=AmortizationType.Bullet` leaves the schedule
  in control. Clearing the schedule alone leaves `Custom` without a schedule and raises.

Give each decision one owner. Replacing a rule with a schedule, or a schedule with a rule,
is one edit. Product builders still accept simple terms such as a signed notional, fixed rate,
index and tenor. They resolve conventions and return validated contracts in one call. Direct
construction remains available for research and bespoke legs.

The cost is more types to learn and an extra allocation when building a fresh principal.
The [construction benchmark](leg_prototype.md#construction-cost) shows the impact of sharing
principal terms. The current adapter still makes the full path slower than constructing
`CommonInstrument` directly.

## Ownership

```mermaid
flowchart LR
    Factory[Product builder] --> Leg
    Coupon[Coupon rule or dated events] --> Leg
    Principal[Principal] --> Leg
    Terms[Amortization rule or dated balances] --> Principal
    Exchange[Exchange instructions] --> Principal
    Obs[Observation convention] --> Leg
    Leg -->|leg_spec| LegSpec --> KernelInputs --> Engines
    Payment[Known fee or premium] --> Discount[Discount by currency and funding ID]
```

| Owner | Contractual responsibility |
| --- | --- |
| Product | Pay or receive direction, leg pairing, product-specific checks and funding convention. A swaption takes its direction and constant strike from the underlying swap. |
| `Leg` | Effective and maturity dates, currency, payment frequency, day count, calendar, roll, stubs and delays. Checks that the components work together. |
| `Leg.coupon` | One `FixedCoupon`, `FloatingCoupon` or `CouponSchedule`. A single rule follows the effective date. Dated events retain their anchors when the leg moves. |
| `Leg.observation` | Reset frequency, fixing convention and calendar, lookback style, lookback and lockout across floating segments. |
| `Leg.principal` | Unsigned opening notional, an `Amortization` rule or `NotionalSchedule`, and `PrincipalExchange`. The opening amount applies until the first scheduled change. |
| `Payment` | One unconditional signed amount, currency, settlement date and funding identifier. Examples include an unwind fee, an upfront amount on an off-market swap and an option premium. |

Keep the contractual terms in `instruments`, the date and balance calculations in
`instruments/schedules`, and the mapping to `LegSpec` in pricing. A product with different
contractual checks or exercise rights merits a separate class. A different coupon or amortization
pattern can usually use a factory on an existing product.

### Coupon rules and validation

`CouponEvent(start_date, coupon)` holds the same `FixedCoupon` or `FloatingCoupon` used on
a flat leg. Each rule exposes the engine's `RateKind`. Floating rules take an explicit projection
`CurveKey`. The adapter preserves margin treatment, spread and bounds when creating legacy events.

- Assemble and edit terms freely, then call `leg.validate()` or let a product collect both legs
  through [`_validation_components()`](validation_design.md). The outer call sets the severity threshold.
  `validate(None)` returns the complete report with indexed child paths.
- The leg checks coverage, a common projection key, reset cadence, amortization dates and
  frequencies. Missing dates skip only checks that need those dates. Compilation checks grid
  alignment. Market binding checks curves and fixings.
- A fixed step-up is wholly fixed but has no single strike. A fixed-to-floating leg needs
  projection and fails the vanilla swaption pairing check. Equal fixed events can define one strike.
- Keep read-only accessors such as `leg.notional`, `leg.fixed_rate` and `leg.has_floating`.
  Standard dataclass replacement and `leg.replace` both defer validation. Events and schedules
  are frozen. Treat nested dates and terms as read-only.

### Principal and settlement

Amortization determines the balance that earns interest. Exchange instructions determine
whether changes in that balance move cash. For example, an amortizing swap and a loan can
both accrue on 100, 75, 50 and 25. The swap can exchange no principal. From the lender's
perspective the loan can pay out 100 initially and receive four repayments of 25.

Keep the current enum inside `Principal` for the first migration. `Unused` exchanges nothing,
`Initial` exchanges the opening balance, `Final` settles each balance change and the remaining
balance, and `Both` combines the two. The name `Final` is misleading for amortizers. Revisit
it when independently dated principal exchanges have a concrete use case.

| Amortization field | Meaning |
| --- | --- |
| `start` | First amortizing period starts here. Earlier periods are interest-only. Defaults to the effective date. |
| `end` | Extinguish the remaining balance here. Defaults to maturity and cannot exceed it. |
| `term` | Size scheduled payments over this horizon starting at `start`. Defaults to the window through `end`. |
| `frequency` | Principal payment cadence. Defaults to the coupon frequency. Principal dates must align with the coupon grid. |

For a ten-year loan with two years of interest only and a 30-year amortization term, size the
payments over 30 years from year two. The remaining balance falls due at year ten. The
[amortization tests](../packages/finance/src/quant_toolkit/finance/tests/unit/instruments/test_amortization.py)
also cover an early balloon and slower principal payments.

A known fee has no balance or accrual period. Discount its signed amount once using
`currency` and `funding_id`. A zero coupon with unused day count produces zero interest.
Adding a final exchange can reproduce the fee PV but creates an extra coupon row and labels
the cash as principal. Use the [payment calculator](leg_prototype.md#fees-and-premiums) for known
cash. An exercise-contingent fee belongs in the exercise decision until the obligation is known.

## Migration approach

1. **Define the contracts.** Separate reusable coupon, principal and observation terms from the
   `Leg` container. Unify dated and undated coupon definitions. Keep financial calculations
   independently testable. Set up native serialization for the new components.
2. **Compile directly (complete).** [leg_spec](../packages/finance/src/quant_toolkit/finance/pricing/pricers/legs.py)
   lowers a `Leg` without the adapter. It resolves payment and observation grids, the governing coupon
   per period as numeric `CouponTerms`, static balances through the shared
   [balance functions](../packages/finance/src/quant_toolkit/finance/instruments/schedules/amortization.py)
   and principal flows into `LegSpec`. `compile_portfolio` only assembles portfolio arrays. Dated
   coupon and balance events must start a generated accrual period, and anchors roll with the
   accrual boundaries. The engines are unchanged. Every existing leg shape compiles to identical
   columns on both paths, apart from the anchor roll under `Preceding` noted in the
   [work plan](pricing_backlog.md).
3. **Switch products and remove the old path.** Keep the existing product factory signatures.
   Update direct leg access, `join_legs`, examples and exports. Remove the flat constructor,
   `CouponType.Custom`, special replacement logic and `to_common_instrument()` when the last
   caller has moved. Direct callers of `CommonInstrument(...)` must switch to `Leg(...)`.

| Consumer | Change at cutover |
| --- | --- |
| Swap and FRA | Share principal terms where appropriate. Preserve receive/pay order and apply the notional sign once. |
| Deposit | Build one fixed coupon and a bullet principal with both exchanges. |
| SOFR future | Build a unit principal and preserve the averaged or compounded coupon and daily fixing convention. |
| Swaption and calibration helper | Read the fixed rate from the leg. Introduce `Swap.with_fixed_coupon(1.0)` for unit-coupon valuation and retain the original option strike. |
| Risk template | Build the hedge at the implied par coupon. Hold that rate fixed while measuring curve risk. |

The existing [product builders](../packages/finance/src/quant_toolkit/finance/instruments/resolution/builders.py)
can move into individual product modules as they grow. File layout is independent of numerical parity.

### Product serialization reset

The current finance product documents have no external consumers. Start the composed product
schemas at version 1. Replace the old product fixtures at cutover, including nested swap and
swaption examples. Remove the `CommonInstrument` registration and obsolete product upgrades.
No compatibility reader or migration chain is required for these old product documents.

Persist authored terms only. Regenerate fixtures from current builders and verify round trips,
including identical PV and risk on the same market. This one-time reset leaves the
[shared serializer and future versioning rules](../packages/common/src/quant_toolkit/common/object/README.md)
intact. Market snapshots are a separate project.

## Later work and open questions

The following proposals do not block direct compilation.

- **Linked balances.** Today's `join_legs` checks dates and currency. A future composite instrument
  could carry one phase's closing balance into the next phase without a redemption and redraw.
  Define which phase owns settlement and how fixings cross the boundary.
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
- **Trade and position ownership.** Keep contractual settlement on the product and execution-specific
  fees and premiums on the trade. Preserve lot history and unsettled cash even at zero net quantity.
  The [pricing backlog](pricing_backlog.md#deferred--settlement-trades-and-positions) tracks the remaining choices.
