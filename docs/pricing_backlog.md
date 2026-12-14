# Pricing improvements, easiest to hardest

## Completed — isolate cashflow reports

Before the fix, editing a returned report's notional changed the next PV from
27,963.15 to −12,529.02 on the same compiled swap and market in both NumPy and Numba.

- [x] Reproduce the issue in [the leg pricer tests](../packages/finance/src/quant_toolkit/finance/tests/unit/pricing/test_leg_pricer.py) by pricing twice with a report edit in between.
- [x] In [PricingProgram.price](../packages/finance/src/quant_toolkit/finance/pricing/pricers/base.py#L135), give the report its own copies of the compiled columns it exposes. Keep that work inside the cashflow request.
- [x] Verify that edits to dates, notionals, fractions, signs and principal flags leave the compiled inputs and subsequent PV unchanged on both backends.

PV-only requests still skip report allocation. Items 2 and 3 are the next two independent fixes.
Broader contract immutability belongs in item 12.

## Coupon classification decision for items 2 and 3

Retire `CouponType.Custom` when revisiting the leg API. It only signals that the caller supplied a
`coupon_schedule`. Accept the schedule directly and derive fixed, floating or mixed behaviour from its
events. Check for a constant strike separately when validating vanilla swaptions. There are no deployed
instrument documents to migrate. Review the repository's serialization fixtures when making that change.

## Backlog

Items 1–23 are ordered by estimated implementation and testing effort on `9517182`. Items 1–3 address
reproduced correctness issues and should ship first. Items 24–26 are deferred design work.

### Small, focused changes

1. **Isolate cashflow reports (done).** Editing a `CashflowReport` leaves the compiled program and subsequent valuations unchanged.
2. **Validate custom coupon events.** Reject inverted caps and floors, unsupported coupon types and explicit event indices that conflict with the leg's projection index before compilation.
3. **Fix vanilla swaption coupon handling.** Require one entirely fixed leg with a constant strike and one entirely floating leg, derive strike and unit annuity from the schedule, and verify identical PV and risk for flat and explicit single-event 4% coupons.
4. **Share Excel valuations.** Request PV and leg PVs together in [the book adapter](../apps/excel/src/quant_toolkit/xl/core/book.py), then restore column order and duplicates from one pricing result.
5. **Remove redundant numerical work.** Start by computing discounted cashflows once in NumPy and avoiding deep copies of Greek arrays in the swaption pricer.
6. **Establish performance baselines.** Record compilation, warm PV, PV plus DV01, scenario latency and peak memory for one trade and representative books before changing hot paths.

### Medium, bounded refactors

7. **Extract financial calculators.** Move signed fixed-coupon aggregation, annuity, PV01 and par coupon into directly testable functions that exclude principal exchanges.
8. **Extend `Validatable` across instruments and market inputs.** Cache class-local rules in reverse MRO order, preserve existing cooperative `super()` hooks during migration and test diamond inheritance and nested error paths.
9. **Streamline leg compilation.** Lower each distinct event once, allocate columns in batches and populate principal flows without a separate array per payment.
10. **Preserve reporting metadata.** Retain instrument, economic leg, accrual period and governing event identifiers so joined legs and principal flows can be reconciled.
11. **Define engine capabilities.** Make pricing and optional adjoint support explicit so a compatible provider can supply both PV and gradients while respecting the requested backend.

### Larger changes across modules

12. **Protect validated contracts and compiled inputs.** Prevent in-place changes to legs, nested schedules and arrays from leaving cached programs stale, and make replacement rebuild affected state.
13. **Separate market binding from execution.** Validate market geometry and required fixings once per binding, rebuilding when the origin, ownership, curve structure or fixing inputs change.
14. **Build the pricing graph.** Register public measures and their metadata around the common graph, starting with PV, leg PVs, annuity, PV01 and par coupon while preserving the existing pricing API.
15. **Share swaption pricing and risk.** Reuse the adjoint's valuation, implied volatility and option Greeks for compatible requests, and skip volatility parameter gradients for curve-only risk.
16. **Separate payment and observation schedules.** Build fixing windows only when required and keep payment, accrual and index conventions distinct.
17. **Extract reusable engine geometry.** Share curve query tables, parameter mappings and observation offsets across compatible backends while preserving fused execution.
18. **Compress eligible compounded observations.** Replace contiguous projected windows with an equivalent discount-factor ratio only when weights and coupon rules allow it, and retain historical fixings and full reporting detail.
19. **Persist market snapshots.** Version the market inputs, fixings, volatility data and shared curve references, then verify that reloading preserves aliases, PV and bumped risk.

### Most involved changes

20. **Reduce adjoint memory.** Accumulate sensitivities directly at the requested instrument, leg or cashflow level and verify parity for swaps, swaptions, futures and calibration.
21. **Build the calibration graph.** Infer dependencies from quote helpers and funding aliases, keep joint solves inside solver nodes and compare selectively recalibrated scenarios with fresh solves.
22. **Support dynamic balance paths.** Compile payment slots and reset rules once, then calculate floating level-pay balances at valuation time for reuse across PV, interest income and risk.
23. **Allow behavioural prepayments.** Keep assumptions separate from contractual amortization, preserve realized history and track scheduled and unscheduled principal independently in the balance calculation.

### Deferred — settlement, trades and positions

24. **Specify swaption settlement.** Keep physical settlement as the default, require a method and payment date for cash settlement, and include exercise-contingent fees in the exercise decision.
25. **Record trades and payments.** Preserve standalone instrument pricing and record executions, counterparties, premiums and unconditional fees on trades, with one explicit convention for signed quantity to avoid double-counting exposure.
26. **Derive positions and lots from trade history.** Group trades by instrument and book using an explicit lot-matching rule, and retain counterparty and netting-set detail for settlement and exposure reporting.

**Regression case for item 26.** Buy 100 and 50 contracts, then sell 75 twice in the same book and contract.
The position should show zero net quantity, zero open lots and 300 contracts traded. All four executions,
realized P&L, fees and any unsettled cash must remain available. Offsetting OTC trades with different
counterparties must remain separately identifiable even when aggregate market risk is zero.

## Design references

- [Portfolio and scenario design](portfolio_and_scenarios.md)
- [Pricing architecture and amortization](pricing_architecture.md#7-extension-points)
- [Pricing graph pilot, calibration and dynamic balances](dags/DAG-Financial-Math-and-Domain-Graphs.md#item-2--construct-graphs-for-each-finance-domain)
- [Scenario reuse and provider selection](dags/DAG%20Implementation%20V2.md#8-applying-the-engine-to-quant-toolkit)
- [Observation compression and schedule conventions](../packages/finance/src/quant_toolkit/finance/instruments/schedules/README.md#planned-changes)
- [Versioned documents and frozen fixtures](../packages/common/src/quant_toolkit/common/object/README.md)
