# Pricing work plan

## Next up — compile composed legs directly

The [leg design decision](leg_design.md) records the reasons, ownership and migration sequence.
The [contract guide](leg_prototype.md) has runnable examples and construction timings. Current product
builders still use `CommonInstrument`.

| Stage | Work | Completion check |
| --- | --- | --- |
| 1. Contracts (complete) | Unify flat and dated coupon definitions. Separate `Leg`, `Principal`, amortization and observation terms. | Both replacement APIs work for flat and dated terms. Test validation, explicit date anchors and native serialization. |
| 2. Compilation (complete) | Compile `Leg` directly to `LegSpec`. `LegSpec` carries resolved coupon columns and principal flows. The compiler only assembles portfolio arrays. | Compare all compiled columns, principal signs, cashflows, PV and risk for existing leg shapes. Benchmark construction through compilation against the current path. |
| 3. Products | Switch swaps, deposits, FRAs, SOFR futures, swaptions and their consumers. | Preserve factory signatures, pass product and risk regressions, replace product fixtures and remove the adapter and `CommonInstrument`. |

### Product serialization reset

[Replace the old product documents](leg_design.md#product-serialization-reset) at stage 3.
The new fixtures must round-trip and reproduce PV and risk. Keep the common serializer unchanged.

### Evidence and outstanding checks

- [x] [Composed leg tests](../packages/finance/src/quant_toolkit/finance/tests/unit/instruments/test_leg.py)
  cover coupon edits, date changes, switching scheduled balances to a bullet, a delayed balloon
  and the same amortization with and without principal exchanges.
- [x] [Payment tests](../packages/finance/src/quant_toolkit/finance/tests/unit/pricing/test_payments.py)
  cover signed fees, funding curve choice, expired payments and equivalence to a single principal exchange.
- [x] The adapter reproduces compiled columns and NumPy and Numba PV for fixed level-pay and compounded SOFR legs.
- [x] [Direct lowering tests](../packages/finance/src/quant_toolkit/finance/tests/unit/pricing/test_leg_lowering.py)
  repeat the batch, PV and pillar-gradient checks without the adapter. Fourteen leg shapes compile to
  identical columns and dtypes, and NumPy and Numba PV and Numba pillar gradients match exactly.
- [x] Direct compilation preserves the cashflow report isolation regression through `LegPricer`.
- [x] Compilation checks dated coupon and balance events against the generated accrual starts.
  Anchors roll with the accrual boundaries. Under `Preceding` the legacy path started a step on a
  weekend roll date one period late; the direct path starts it on the rolled boundary.
- [x] [Construction through compilation](../packages/finance/src/quant_toolkit/finance/tests/performance/test_leg_compilation_perf.py)
  is 0.9–1.0× the `CommonInstrument` path for flat legs and a 50-swap book, and 1.2× for dated coupons
  and balances, which pay for leg validation and the grid checks. The adapter path is 1.1–1.3×.

The pricing graph pilot can proceed against the existing compiled arrays. Establish baselines
(6), extract financial calculators (7), then implement the first combined request (14). Check that
PV, leg PVs, annuity, PV01 and par coupon together run the kernel once and retain output order.

## Merged work and pending correctness checks

The common DAG, graph execution and scenario forks merged in #49. The finance graph remains
[proposed](dags/DAG-Financial-Math-and-Domain-Graphs.md#delivery-sequence).

1. **Cashflow report isolation (merged in #50).** Editing a returned report leaves compiled arrays and subsequent valuations unchanged. PV-only requests skip report allocation.
2. **Coupon validation (composed legs).** Explicit validation checks event order, bounds, projection keys and reset cadence. Retire `CouponType.Custom` with the flat leg API.
3. **Vanilla swaption strike handling (pending).** Require one constant fixed strike opposite an entirely floating leg. Replace the full fixed schedule for unit-coupon valuation. Verify equal forward, annuity, PV and risk for flat and scheduled 4% coupons in both directions.

## Remaining pricing work by estimated effort

### Small, focused changes

4. **Share Excel valuations.** Request PV and leg PVs together in [the book adapter](../apps/excel/src/quant_toolkit/xl/core/book.py), then restore column order and duplicates from one pricing result.
5. **Remove redundant numerical work.** Start by computing discounted cashflows once in NumPy and avoiding deep copies of Greek arrays in the swaption pricer.
6. **Establish performance baselines.** Record compilation, warm PV, PV plus DV01, scenario latency and peak memory for one trade and representative books before changing hot paths.

### Medium, bounded refactors

7. **Extract financial calculators.** Move signed fixed-coupon aggregation, annuity, PV01 and par coupon into directly testable functions that exclude principal exchanges.
8. **[Extend structured validation to market inputs](validation_design.md).** The shared MRO walk, component traversal and severity thresholds are implemented. Composed legs use them today.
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
25. **Record trades and payments.** Attach the existing standalone `Payment` prototype to trade executions for fees and premiums. Record counterparties and apply quantity and direction once.
26. **Derive positions and lots from trade history.** Group trades by instrument and book using an explicit lot-matching rule, and retain counterparty and netting-set detail for settlement and exposure reporting.

**Regression case for item 26.** Buy 100 and 50 contracts, then sell 75 twice in the same book and contract.
The position should show zero net quantity, zero open lots and 300 contracts traded. All four executions,
realized P&L, fees and any unsettled cash must remain available. Offsetting OTC trades with different
counterparties must remain separately identifiable even when aggregate market risk is zero.

### Deferred — linked balances and settlement dates

27. **Link composite phases.** Carry the closing balance through a leg boundary without creating a repayment and new advance. Reconcile cash interest and capitalized interest during negative amortization.
28. **Support independently dated principal payments.** Reference the same resolved balance for coupons and exchanges. For MTM cross-currency swaps, separate FX fixing, value and settlement dates and test historical and projected resets.

See [balance calculations and open questions](leg_design.md#later-work-and-open-questions)
for the proposed accounting identity and the relationship to items 22–23.

## Design references

- [Portfolio and scenario design](portfolio_and_scenarios.md)
- [Pricing architecture and amortization](pricing_architecture.md#7-extension-points)
- [Pricing graph pilot, calibration and dynamic balances](dags/DAG-Financial-Math-and-Domain-Graphs.md#item-2--construct-graphs-for-each-finance-domain)
- [Scenario reuse and provider selection](dags/DAG%20Implementation%20V2.md#8-applying-the-engine-to-quant-toolkit)
- [Observation compression and schedule conventions](../packages/finance/src/quant_toolkit/finance/instruments/schedules/README.md#planned-changes)
- [Shared serializer and future versioning rules](../packages/common/src/quant_toolkit/common/object/README.md)
