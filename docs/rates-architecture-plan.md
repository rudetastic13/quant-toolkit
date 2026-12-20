# Rates analytics library — architecture plan

**Draft for review · 18 December 2026**

USD rates come first. The scope includes swaps, deposits, FRAs, SOFR futures, European swaptions, Treasuries and Treasury futures. Section 16 lists deferred work.

[Current state](#2-where-we-are) · [Layers](#4-layers) · [Leg](#5-the-composed-leg) · [Market](#6-market) · [Compilation](#7-compile-and-engines) · [Graph engine](#8-graph-engine) · [Pricing graph](#9-pricing-graph) · [Vol](#10-vol) · [Bonds and futures](#11-bonds-the-universe-and-treasury-futures) · [Calibration](#12-calibration-graph-for-market-data) · [Risk](#13-risk-and-scenarios) · [Testing](#14-testing-and-performance-gates) · [Delivery](#16-delivery-plan) · [Decisions](#17-risks-and-open-decisions) · [Evidence](#appendix-a-evidence-from-the-reference-implementation)

## 1. Summary

The library separates what was traded, what the market is and how the two are combined.

- A **contract** holds validated terms and keys. It never holds a curve.
- A **market** is an immutable snapshot of named curves, vol cubes, fixings and quotes. Scenarios share unchanged objects.
- A **program** compiles a batch of contracts into arrays. One program can price many compatible markets. A change of curve grid requires new engine preparation, while a change of coupon dates requires new contract compilation.

A dependency graph orders ordinary financial calculations. Each pricing request runs just the calculations needed for its measures. A scenario can reuse completed work from its parent. The same graph engine can order curve and vol calibration from quotes.

**First delivery.** Take one fixed versus compounded SOFR swap through construction, serialization, compilation, PV and a curve shock. Reconcile the cashflows as well as PV. Section 15 defines that comparison. The first graph request then adds leg PVs, annuity, coupon PV01 and par coupon to the same kernel pass.

**Decisions for review.** Agree on the boundaries in section 4, the delivery gates in section 16 and the outstanding choices in section 17. The proposed defaults allow a prototype while those choices remain open.

## 2. Where we are

This plan distinguishes the **target library** described in the draft from the **reference checkout** of [quant-toolkit at `b166131`](https://github.com/rudetastic13/quant-toolkit/tree/b166131). Target status below comes from the project description. Local links point to reference code and designs. Python examples are implementation sketches unless marked as runnable. Appendix A records the supplied experiment results separately from the delivery gates.

| Area | Target starting point | Reference and gap to close |
|---|---|---|
| Dates | Calendars, day counts, terms and schedules available | Verify day counts and settlement independently before bonds (section 11) |
| Contracts | Enums, coupon, Leg, serialization and validation available | Every product is built from [composed legs](leg_design.md), compiled directly to `LegSpec` |
| Market | Yield curve group and components available | [MarketContext](../packages/finance/src/quant_toolkit/finance/markets/context.py) already supports aliases and scenario copies. Protect the whole snapshot, including vols |
| Vol | Existing surface work | [Vol surfaces and cubes](../packages/finance/src/quant_toolkit/finance/markets/vols/) supply a model for units, queries and node sensitivities |
| Compilation and pricing | Leg compilation available | [PricingProgram](pricing_architecture.md), NumPy and Numba price the composed products through the unchanged `LegSpec` to `KernelInputs` boundary |
| Graphs | Domain integration pending | [Dag](../packages/common/src/quant_toolkit/common/dag.py), [Graph and Run](../packages/common/src/quant_toolkit/common/graph.py) exist. The [finance graphs](dags/DAG-Financial-Math-and-Domain-Graphs.md) are proposed clients |
| Calibration and risk | Hand-ordered solves and stored bump sets in the current workflow | [Calibration](../packages/finance/src/quant_toolkit/finance/pricing/calibration/) and [risk](../packages/finance/src/quant_toolkit/finance/pricing/risk/) provide per-curve solves and Jacobians. Compose them across dependencies |
| Bonds and Treasury futures | Shared universe and cheapest-to-deliver (CTD) selection pending | Appendix A.4 tests scenario reuse on synthetic data. Bond conventions and delivery rules still need independent checks |

The main costs to remove are trade reconstruction on shocks, stored bumped curves, repeated vol lookups and per-instrument copies of reference tables. Each has a measurable check in section 14.

## 3. Design rules

Every later section applies these.

1. **A contract holds no market data.** Terms are frozen and serializable. Validate the assembled product before compilation. They name curves and vol cubes by key.
2. **One owner per decision.** No field can disagree with another. A shorthand is a constructor argument, never a stored field beside the thing it implies.
3. **A market never changes.** `with_curve`, `bump` and the rest return a new frozen market. Unchanged objects keep their identity. Declared graph edges determine which calculations depend on a change.
4. **Compile once, reprice many.** Schedules, grids and array layouts are built at compile time. Repricing takes numbers in and gives numbers out.
5. **Reference data is shared, never copied.** Bond terms, baskets and calendars exist once per process. Instruments hold keys, and compile turns keys into index arrays.
6. **A step reads only what it declares.** This is what lets the graph answer "what has to recompute".
7. **A step works on a compatible batch.** Graph nodes are array operations over a batch. Per-trade and per-cashflow arithmetic stays inside kernels.
8. **Use one model and backend for a request.** When the provider offers an adjoint, its first-order risk pass supplies PV too. A bump fallback reprices with the same model and backend.
9. **Persist what was authored.** Documents carry contract terms and configuration. Anything derived is rebuilt on load.

## 4. Layers

Arrows mean “is used by” and show allowed dependencies. Keep contracts and market independent. Shared conventions define curve keys and index families. Product conventions belong with instruments. Keep pricing measures and calibration helpers out of the common graph engine.

```mermaid
flowchart TB
    subgraph FOUND["Foundations"]
        COMMON["common<br/>serialization, validation, registries, graph engine"]
        DATES["dates<br/>calendars, day counts, terms, schedules"]
        CONV["conventions<br/>curve keys, index families"]
    end
    subgraph DATA["Data, no analytics"]
        CONTRACT["contracts<br/>product conventions, Leg, products"]
        REF["reference data<br/>bond universe, contract tables, baskets"]
        MARKET["market<br/>curves, curve groups, vols, fixings, quotes"]
    end
    subgraph NUM["Numerics"]
        COMPILE["compile<br/>legs to per-flow columns"]
        ENGINE["engines<br/>kernels and adjoints"]
    end
    subgraph ORCH["Graph clients"]
        PRICING["pricing graph<br/>measures per product"]
        CALIB["calibration graph<br/>quotes to market"]
        RISK["risk and scenarios"]
    end
    APPS["apps<br/>Excel, batch, services"]
    COMMON --> DATES --> CONV
    CONV --> CONTRACT
    CONV --> REF
    CONV --> MARKET
    CONTRACT --> COMPILE
    REF --> COMPILE
    COMPILE --> ENGINE
    MARKET --> ENGINE
    COMMON --> PRICING
    COMMON --> CALIB
    ENGINE --> PRICING
    ENGINE --> CALIB
    PRICING --> RISK
    CALIB --> RISK
    RISK --> APPS
```

| Layer | Owns | Must not know about |
|---|---|---|
| common | Serialization, validation, registries, the graph engine | Finance |
| dates | Dates, terms, calendars, day counts, schedule generation | Curves, instruments |
| conventions | Curve keys, index families | Market values |
| contracts | Product conventions, Coupon, Principal, Leg, products, payments | Curves, vols, engines |
| reference data | Bond universe, contract tables, baskets | Prices |
| market | Curve math, yield curves, curve groups, vol cubes, fixings, quotes, the market context | Instruments |
| compile | Lowering legs to per-flow columns and programs | Market values |
| engines | Kernels and adjoints over arrays | Contracts, schedule generation |
| pricing graph | Measures per product, provider choice | How a curve was calibrated |
| calibration graph | Quotes to curves and vol cubes | Books |
| risk and scenarios | Quote risk, scenario definitions, result grids | Kernel internals |
| apps | Excel, batch, services | Anything below the public API |

Keep the public product constructors small. Put financial formulas in testable functions beside their domain, array kernels under pricing and graph registration in separate pricing and calibration modules. The graph builder chooses a provider and wires its inputs. A calculator can be called directly in a unit test without constructing a graph.

## 5. The composed Leg

### 5.1 Who owns what

| Owner | Decides |
|---|---|
| Product (swap, bond, future, swaption) | Pay or receive direction, how legs pair, product checks, funding key |
| `Leg` | Effective and maturity dates, currency, payment frequency, day count, calendar, roll, stubs, payment delay |
| `Leg.coupon` | What a period pays through one `FixedCoupon`, one `FloatingCoupon`, or a `CouponSchedule` of dated events that each wrap one of those |
| `Leg.principal` | Opening notional, the balance rule (`Amortization`) or dated balances (`NotionalSchedule`), and which balance changes settle in cash (`PrincipalExchange`) |
| `Leg.observation` | Reset frequency, fixing convention and calendar, lookback, lockout |
| `Payment` | One signed unconditional amount, payment date, currency and funding identifier |

```python
fixed = Leg(
    effective=Date(2026, 1, 15), maturity=Date(2031, 1, 15), currency="USD",
    principal=Principal(1_000_000),
    coupon=FixedCoupon(0.04),
    payment_frequency=Frequency.Quarterly, day_count_method=DayCountMethod.Actual360,
)
floating = fixed.replace(
    coupon=FloatingCoupon(CurveKey.projection("USD", "SOFR"), rate_kind=RateKind.Compounded),
    observation=ObservationConvention(reset_frequency=Frequency.Daily),
)
step_up = fixed.replace(coupon=CouponSchedule((
    CouponEvent(fixed.effective, FixedCoupon(0.04)),
    CouponEvent(Date(2028, 1, 15), FixedCoupon(0.05)),
)))
loan = fixed.replace(principal=Principal(
    1_000_000,
    amortization=Amortization(AmortizationType.StraightLine),
    exchange=PrincipalExchange.Both,
))
swap = FixedFloatSwap(fixed_leg=fixed, floating_leg=floating, funding_id="STDCSA")
```

[`FixedFloatSwap`](../packages/finance/src/quant_toolkit/finance/products/vir.py) accepts the two legs directly. Given trader terms instead, the constructor resolves the calendar, fixing and payment conventions and builds both legs. See the [worked examples](leg_design.md#build-and-edit-a-leg).

### 5.2 Rules

1. **One stored shape.** Trader-style constructors (`FixedFloatSwap(...)`) and inbound adapters resolve conventions. What is stored is always coupon, principal and observation. In the reference implementation's older flat contract, a standard dataclass replace of the rate left the flat field at 5% and the schedule the pricer read at 4%. The composed Leg cannot get into that state.
2. **One coupon definition.** The same `FixedCoupon` or `FloatingCoupon` is used flat or inside a dated event, so there is one validation, one document and one lowering. How fixings combine (simple, averaged, compounded) and how margin is treated belong to `FloatingCoupon`. A schedule is a sequence of dated rules. It needs no `Custom` coupon type.
3. **Frozen to the bottom.** Protect nested schedules, dates and terms before relying on a leg as a cache key. Events and schedules are frozen. Treat shared dates and terms as read-only. Validate after the final edit.
4. **Legs are unsigned.** The product applies pay or receive once.
5. **Balance and settlement are separate.** An amortizing swap and a loan accrue on the same balances and differ only in `PrincipalExchange`.
6. **Check compounding and reset frequency together.** A daily compounded coupon needs an observation for each applicable business day. For nonstandard swaps, model the tenor of the projected rate separately from the interval between resets.
7. **A day count is required.** Reject a missing or unused day count on an accruing leg.
8. **Known cash is a `Payment`.** Discount it once on its own funding curve. Keep it out of coupon and principal totals.

#### Example — the same balances with two settlement rules

For a receiving leg with four periods, accrue coupons on 100, 75, 50 and 25. Every reduction here is a scheduled repayment. The signs below are from the lender’s perspective.

| `PrincipalExchange` | Effective date | Pay dates 1, 2, 3, 4 |
|---|---:|---|
| `Unused` (amortizing swap) | 0 | 0, 0, 0, 0 |
| `Initial` | −100 | 0, 0, 0, 0 |
| `Final` | 0 | +25, +25, +25, +25 |
| `Both` (loan) | −100 | +25, +25, +25, +25 |

`Final` settles each reduction and any residual at the last payment. A bullet produces just one redemption. For generated schedules, `start` ends the interest-only period, `end` sets the payoff boundary at or before maturity and `term` sizes payments from `start`. A ten-year loan with two interest-only years and a 30-year sizing term leaves a balloon after eight years of repayments. A dated `NotionalSchedule` replaces that rule. The opening amount applies until its first event.

### 5.3 Where validation happens

| Where | Checks |
|---|---|
| Component validation | Finite rates, ordered bounds, projection `CurveKey`, positive terms |
| Leg validation | Ordered events cover the leg, one projection index, valid reset cadence, amortization window within the leg, principal no faster than coupons |
| Product validation | Valid leg pairing, currency, direction, funding convention and exercise terms |
| Compile | Applicable event dates and principal changes align with generated accrual boundaries. An earlier event can already govern the first period |
| Market binding | Curves exist, past resets have fixings, the vol cube's units match the option model |

Defer checks during component construction and replacement. A product declares its legs through [`_validation_components()`](validation_design.md). The shared validator collects child findings with field paths and calls each class-local rule once in reverse MRO order. `validate()` raises once on failures. `validate(None)` returns every finding without raising. Guard only comparisons that require unavailable fields. Keep checks that require a generated schedule or a market at their respective boundaries.

### 5.4 Serialization

- A document carries a stable type name and a per-type version. The name never changes and never depends on a module path.
- A version moves only when an old document can no longer be read. Each bump ships an upgrade function, and upgrades chain.
- Every version of every type has a frozen fixture in the test suite.
- Enums are written by name. Renaming a member is a schema change.
- Require `load(dump(x)) == x` and identical PV and risk for reloaded products on a fixed market.

See the [shared versioning rules](../packages/common/src/quant_toolkit/common/object/README.md) and [product fixtures](../packages/finance/src/quant_toolkit/finance/tests/unit/instruments/expects/serialized/).

### 5.5 Products

| Product | Holds |
|---|---|
| Fixed/float or OIS swap | Fixed leg, floating leg, direction and funding key |
| FRA or deposit | Rate, notional, dates, day count, currency, index and funding key. The constructor derives the legs |
| SOFR future | Ticker, contract count, optional entry price, convexity adjustment and funding key. The ticker determines the reference leg |
| Swaption | Underlying swap, expiry, position and optional vol cube name. The cube’s quoting units determine the pricing model |
| Bond | One leg (fixed coupon, final exchange), security id, settlement conventions |
| Treasury future | Contract code, delivery month, quantity, entry price, a basket key (section 11) |

**Vanilla swaption.** Require a single fixed strike opposite a wholly floating leg. Equal dated fixed rates qualify. A step-up has no single strike and a mixed leg fails the pairing check. Construct the unit-coupon underlying by replacing the entire fixed rule, including any dated events. Compare flat and equal-event strikes for both payer and receiver. Start with physical exercise. Cash settlement needs an explicit method and payment date. An exercise-dependent fee enters the exercise decision. An unconditional premium is a separate `Payment`.

**SOFR futures.** Resolve the contract month into the appropriate averaging or compounding window. Keep the convexity adjustment explicit. Distinguish model rate, quoted price and signed variation-margin P&L. A missing entry price still permits a quote. Check the [SOFR futures conventions](sofr_futures.md) and test a partially realized month.

## 6. Market

### 6.1 Objects

| Object | Role |
|---|---|
| Curve atom | Pillars, an interpolation scheme and one parameter per pillar. Works on day offsets and knows no dates |
| Composite curve | A weighted sum of component log discount factors, such as a spread over a base |
| Yield curve | An origin date, a curve, a key and, for an index, its conventions and fixings |
| Curve key | `CCY.INDEX.TENOR` projects (`USD.SOFR.1D`). `CCY.NAME` discounts (`USD.STDCSA`) |
| Yield curve group | One currency's curves by key. A curve is registered under its own key and under the funding names it discounts for |
| Vol cube | Section 10 |
| Market context | As-of date, the groups, vol cubes, fixings, bond quotes and financing rates |

### 6.2 Guarantees the rest of the design relies on

1. **Frozen after assembly.** `with_curve`, `with_params`, `bump`, `with_fixings` and the proposed `with_vol` return new snapshots. Protect arrays and nested registries as well as the outer mapping. Appendix A.6 describes how a mutable vol store leaked through a frozen copy.
2. **Sharing is by identity.** Writing `term_sofr = sofr + basis` says the term curve is built on the SOFR object. Replacing the SOFR object in a scenario rebuilds everything built on it and nothing else.
3. **Every parameter has one owner.** Each atom's parameters belong to exactly one key. "Bump SOFR" moves the SOFR atom wherever it appears. "Bump the basis" moves only the spread. Resolve aliases and reject ambiguous ownership before publishing the snapshot.
4. **One flat parameter vector.** For a compiled book, the curve parameters it reads are laid out as one vector `z` with a block per owning key. Engines differentiate with respect to `z`, and risk ladders are labelled by block and pillar. Vol parameters get the same treatment.
5. **Bind specific market inputs.** The inputs are the parameter blocks a book reads, the fixings, the cubes and the as-of date. A bump to a curve the book never reads then changes none of its inputs, and nothing reruns (Appendix A.2).

### 6.3 Replaying a market

Give a valuation a contract version, market snapshot ID, reference-data revision and pricing settings. Store the valuation date and fixing availability cutoff, curve origins, pillar coordinates, schemes, parameter units, values, fixing histories and vol grids with units and shifts. A calibration replay additionally needs source quotes, quote conventions, helper definitions and solver settings.

Write each curve atom once under a stable ID. Write composites as weighted references and funding aliases as references to the owning curve. On load, reconstruct shared objects in dependency order, reject dangling references or cycles, validate ownership and freeze. Rebuild layouts, caches, graphs and compiled programs. Check that SOFR and its funding alias still share one parameter block and that a single SOFR bump reproduces the same PV and risk on both snapshots.

## 7. Compile and engines

### 7.1 What gets built when

```mermaid
flowchart LR
    L["Validated products"] --> S["LegSpec per signed leg"]
    D["Calendar revision"] --> S
    S --> K["KernelInputs per batch"]
    K --> P["PricingProgram"]
    P --> E["Prepared engine"]
    G["Origin, curve geometry and ownership"] --> E
    H["Fixing history and cutoff"] --> F["Known values and masks"]
    K --> F
    G --> F
    E --> X["Batch kernel"]
    F --> X
    Z["Curve parameters"] --> X
    X --> M["Measures"]
    X --> R["Optional cashflow report"]
```

1. **Compile contracts.** Resolve the payment grid, applicable coupon per period, observation windows and static balances. Lower each signed leg to [`LegSpec`](../packages/finance/src/quant_toolkit/finance/pricing/kernels/compiler.py). Call `compile_portfolio` once for the batch.
2. **Prepare the engine.** Bind [`KernelInputs`](../packages/finance/src/quant_toolkit/finance/pricing/kernels/inputs.py) to the chosen backend, curve geometry and [parameter layout](../packages/finance/src/quant_toolkit/finance/pricing/engines/layout.py). Where log discounts are affine in the parameters, precompute query indices and coefficients. A provider must declare which interpolation schemes it supports.
3. **Bind values.** Gather the parameter blocks in layout order. For outstanding payments, build fixed-value masks using the index publication convention and valuation cutoff. Reject a missing required fixing with the index and date. Project only the unresolved observations. Include payments due today under the initial policy and exclude earlier ones.
4. **Execute.** Return arrays in original instrument order. Build detailed reports only on request. Copy report columns that a caller can edit so mutations cannot affect later prices.

The row count is **coupon periods plus principal flows**. Each coupon row carries payment date, accrual fraction, sign, opening balance, rate kind, rate or spread, bounds, curve IDs and reset window. Principal rows have a separate flag even when represented using a fixed rate internally. Keep leg offsets, the leg-to-instrument map, observation offsets and a curve name table. For reconciliation retain the economic leg, period and governing event identifiers. Known fees take the separate [payment path](../packages/finance/src/quant_toolkit/finance/pricing/pricers/payments.py).

### 7.2 What can be reused

| Change | Keep | Refresh |
|---|---|---|
| Values on the same pillars | Contract arrays, prepared geometry, fixing masks | Changed parameter blocks and dependent measures |
| Historical fixing correction | Contract arrays, compatible curve queries | Affected fixing values and dependent calculations |
| New origin, pillars, interpolation, composite weights or ownership | Contract arrays | Validate layout and rebuild affected preparation. Reassess live flows and fixings on a date roll |
| Coupon, calendar or contractual date change | Unaffected batches | Recompile affected legs and prepare their batch again |
| Vol-only shock | Rates pass and option terms | Vol lookup and dependent option measures |

A prepared engine belongs to one compiled batch. Bind it and that batch’s metadata together. The graph must never pair an engine for one book with the term arrays of another.

```python
# Proposed binding interface for a compatible scenario set
program = PricingProgram(compile_portfolio(specs))
engine = program.prepare(base_market, backend=backend)
for market in scenarios:
    if not engine.compatible(market):
        engine = program.prepare(market, backend=backend)
    z, fixings = bind_inputs(engine, market)
    result = engine.value_and_grad(z, fixings) if need_risk else engine.reprice(z, fixings)
```

In the reference, [`PricingProgram.reprice(market)`](../packages/finance/src/quant_toolkit/finance/pricing/pricers/base.py) handles preparation. The [Numba implementation](../packages/finance/src/quant_toolkit/finance/pricing/engines/numba/program.py) needs the market for historical fixings on seasoned trades. Its bare `reprice_params(z)` rejects those trades. The proposed binding makes that dependency explicit and lets rate shocks reuse the same read-only masks.

### 7.3 Balances that depend on the scenario

A bullet, a dated schedule and a fixed-rate amortizer can resolve at compile time. Floating level-pay depends on projected resets. Reject it until the kernel supports the recurrence. Later, compile dates and reset slots, then project rates, calculate balances in period order and use each opening balance for interest. Differentiate through that recurrence for risk.

```text
closing = opening + advances + capitalized_interest
          - scheduled_principal - unscheduled_principal
next_opening = closing
```

Use one profile for coupons, settlements and reports. Capitalized interest increases debt without paying cash. Keep realized prepayments in history and future behavioural assumptions in scenario inputs. Specify whether a prepayment recasts payments or shortens the term. Linked phases need one owner for cash at the boundary to avoid a fictitious redemption and redraw.

### 7.4 Providers and costs

Follow the [product and model selection policy](engine_selection.md). Choose a provider before building the request plan. Check support for the model, interpolation, fixings, requested outputs and derivative order. Reject unsupported explicit choices. Where permitted, label a bump fallback in the result diagnostics.

| Provider | Role |
|---|---|
| NumPy | Reference valuation. Use same-backend bumps for a numerical check |
| Compiled kernel | Fused primal and adjoint where supported. Numba is available in the reference. C++ is a target deployment option |
| Autodiff | Optional independent gradient check for supported formulas. Evaluate for exotics later |

Accumulate at the coarsest level the request needs. Instrument risk should avoid a dense flows-by-parameters array. Swaption risk needs separate fixed and floating leg derivatives. Allocate finer detail only when needed. Benchmark memory before and after changing the reduction. Enable threaded scenario chunks only after verifying GIL release and isolating mutable scratch buffers and caches per worker.

Benchmark each change independently against the [performance gates](#14-testing-and-performance-gates).

- In the [NumPy program](../packages/finance/src/quant_toolkit/finance/pricing/engines/numpy/program.py), compute signed discounted cashflows once and reuse them for leg totals and flow PVs.
- In the [swaption pricer](../packages/finance/src/quant_toolkit/finance/pricing/pricers/swaption.py), read Greek arrays directly to avoid the deep copies made by `dataclasses.astuple`.

## 8. Graph engine

The [common graph design](dags/DAG%20Implementation%20V2.md) separates four responsibilities. The following example runs against the reference checkout.

| Object | Owns |
|---|---|
| `Dag` | Keys and edges, ordering, upstream and downstream queries |
| `Graph` | Declared inputs and the function for each node. Frozen before first use |
| `Run` | Bound inputs and computed values for one evaluation |
| `View` | What one node is allowed to read |

```python
from quant_toolkit.common.graph import Graph, Run

graph = Graph()
graph.input("rate")
graph.input("notional")

@graph.compute                       # parameter names are the dependencies
def coupon(rate, notional):
    return rate * notional

graph.freeze()
base = Run(graph, {"rate": 0.04, "notional": 100.0})
assert base["coupon"] == 4.0
bumped = base.fork({"rate": 0.05})   # shares everything the change does not reach
assert bumped["coupon"] == 5.0 and base["coupon"] == 4.0
```

`graph.compute(fn)` inspects required named parameters once during registration. Use `graph.node(key, *needs)` for generated keys or restricted access through a `View`. Freeze after registration. `graph.plan(*targets)` caches the dependency order per target set. `Run.get` checks that the inputs needed by this request are bound before executing any step.

- **Validated before anything runs.** A duplicate key fails when it is registered. Unknown keys and cycles fail at `freeze`. Inputs are declared, so a typo cannot create one.
- **Each successful node runs at most once per run.** A failure can be retried. A fork inherits only work completed before the fork.
- **A fork invalidates only what a changed input reaches.** Inputs are compared by identity, or by a declared equivalence test such as exact array equality for a parameter vector. Comparisons never use a numerical tolerance, which would swallow a deliberate risk bump.
- **A node reads only its declared needs,** including inside forks it creates. A gamma node that reads gradients from two bumped forks therefore still recomputes when vol changes.
- **Shared values are immutable.**
- **Profiling is opt-in. A run is single-threaded.** Parallelism is across runs.

Node granularity follows rule 7. Appendix A.5 reports about half a microsecond per node on a short chain. Measure the actual batch before splitting a calculation into more nodes.

The graph schedules whole calculations. Numerical differentiation and solver iteration stay inside the providers.

## 9. Pricing graph

### 9.1 First request — five measures from one pass

Build a finance-specific `PricingGraph` around `Graph`. Keep a registry of public names, units and axes alongside the internal nodes. Reuse the existing [request protocol](../packages/finance/src/quant_toolkit/finance/pricing/pricers/protocol.py). The first pilot can use the current program and a single market input. Split market inputs before testing selective scenario reuse.

```python
# Calculator module. The kernel returns arrays for the whole batch.
def kernel(program, market):
    return program.reprice(market)

def fixed_coupons(program, kernel):
    return fixed_coupon_aggregates(program.inputs, kernel)

def pv(kernel):
    return kernel.instrument_pv

def leg_pvs(kernel):
    return kernel.leg_pv

def annuity(fixed_coupons):
    return abs(fixed_coupons.signed_annuity)

def pv01(fixed_coupons):
    return 1e-4 * fixed_coupons.signed_annuity

def par_coupon(pv, fixed_coupons):
    return divide_or_nan(fixed_coupons.coupon_pv - pv, fixed_coupons.signed_annuity)

# Graph builder. Register ordinary functions once, outside the request path.
graph = Graph()
graph.input("program")
graph.input("market")
for fn in (kernel, fixed_coupons, pv, leg_pvs, annuity, pv01, par_coupon):
    graph.compute(fn)
graph.freeze()

run = Run(graph, {"program": program, "market": market})
values = run.get("pv", "leg_pvs", "annuity", "pv01", "par_coupon")
```

Extract the [existing aggregate](../packages/finance/src/quant_toolkit/finance/pricing/pricers/base.py) into `fixed_coupon_aggregates`. Select fixed coupon rows, excluding principal. Sum signed notional × year fraction × discount factor by instrument for `signed_annuity`. Sum the PV of those same rows for `coupon_pv`. Keep principal in total instrument PV when solving the par rate. A zero denominator gives an undefined par coupon (`NaN`). These formulas hold balances fixed. A coupon change that resizes payments requires a separate solve.

**PV01** shifts the fixed coupon up one basis point. **DV01** moves the selected zero-rate pillars up one basis point. Both are signed currency amounts. The [coupon measure tests](../packages/finance/src/quant_toolkit/finance/tests/unit/pricing/test_coupon_measures.py) check the coupon bump and zero PV at par.

### 9.2 Swaptions and selective scenario reuse

Build once per product, provider capability and dependency pattern. Bind a prepared batch, its fixing inputs, the curve parameters it reads and the selected cube. Never close over a particular book or market.

```mermaid
flowchart LR
    B(["Prepared batch"]) --> UND["Underlying pass"]
    B --> TERMS["Strike, expiry, tenor and position"]
    DATE(["As-of date"]) --> TERMS
    FIX(["Observed rates and masks"]) --> UND
    Z(["Curve vector z"]) --> UND
    UND --> FA["Forward and annuity"]
    CUBE(["Cube"]) --> VOL["Vol lookup"]
    TERMS --> VOL
    FA -.-> VOL
    VOL --> OPT["Option value and Greeks"]
    TERMS --> OPT
    FA --> OPT
    OPT --> PV["PV"]
    FA --> CG["Curve gradient"]
    UND --> CG
    OPT --> CG
    CG --> DV["DV01"]
    DIR(["Bump direction"]) --> DV
    DV --> GAMMA["Parallel gamma"]
    DIR --> GAMMA
    Z --> GAMMA
    STEP(["Step size"]) --> GAMMA
```

The dotted edge applies when the **lookup itself** depends on the scenario forward. A fixed absolute strike on an expiry × tenor × strike grid does not require that edge. Choose the graph variant from the explicit sticky policy and cube model (section 10). For a forward-dependent lookup, include the volatility derivative in the smile-adjusted gradient.

```python
# Excerpt from the adjoint variant. Other nodes supply dv01 and pv.
graph = Graph()
graph.input("batch")
graph.input("fixings")
graph.input("z", same=np.array_equal)
graph.input("direction")
graph.input("step")

@graph.node("underlying", "batch", "z", "fixings")
def underlying(v):
    return v["batch"].engine.value_and_grad(v["z"], v["fixings"])

@graph.node("gamma_1bp", "dv01", "z", "direction", "step")
def gamma_1bp(v):
    h = v["step"]                       # positive, in decimal rate units
    move = h * v["direction"]           # unit parallel move on one owner block
    up = v.fork({"z": v["z"] + move})["dv01"]
    down = v.fork({"z": v["z"] - move})["dv01"]
    return (up - down) * (1e-4 / (2 * h))
```

Reject non-positive steps at binding. The gamma node declares both the input it changes and the result it reads in each fork. Changing the cube invalidates DV01 and therefore gamma. With a fixed 2D surface the two curve forks share the warm vol lookup. For a unit fixed leg with signed PV `A` and floating PV `L`, the forward is `−L/A` and the option annuity is `abs(A)`. Apply position once. Guard expired options and zero annuities before division.

### 9.3 Request and result rules

- **Public measures** carry a unit and axis. Validate names against the registry before partitioning a mixed book. Return an empty result where a known measure does not apply. An unknown name or missing required market input is an error.
- **Batching** groups compatible contracts by product, model and provider. Deduplicate graph targets, then restore caller row order and requested column order, including duplicates. Keep a caller’s row ID distinct from the internal batch offset.
- **Provider selection** uses the primal for PV alone and the adjoint for PV plus curve risk when supported. Reuse the primal values returned by the adjoint. Only request vol parameter derivatives for measures that need them.
- **Settings** that affect results are bound inputs or part of the graph variant key. Include the gamma step, risk template, sticky policy and any frozen base coordinates. Separate contract terms from date-dependent expiry calculations.

The supplied experiment on 300 swaptions used the earlier graph in Appendix A.2. It still repeated vol lookups for gamma. The split above targets that remaining work.

| Request | Direct path | Through the graph |
|---|---|---|
| PV + DV01 | 2 reprices, 1 adjoint, 3 vol lookups, 59 ms | 1 adjoint, 1 vol lookup, 23 ms |
| PV + DV01 + parallel gamma | 4 reprices, 3 adjoints, 7 vol lookups, 131 ms | 3 adjoints, 3 vol lookups, 72 ms |
| Vol-only scenario | Full reprice | 1 vol lookup, no rates pass |
| Bump of a curve the book does not read | Full reprice | Nothing reruns |

PV and DV01 matched the direct path bit for bit.

## 10. Vol

### 10.1 Structure

| Object | Holds | Notes |
|---|---|---|
| Surface | Numbers on an expiry by tenor grid and, for a query, the nodes it reads and their weights | The existing grid with 2D linear interpolation is the first implementation. Its numbers do not change |
| Cube | A surface, its quoting units (normal or lognormal, with any shift) and optionally a smile model | The pricer picks Bachelier or Black from the units and refuses a mismatch |
| Smile model | Turns interpolated parameters into a vol at a strike, with its parameter derivative | Not needed for the first cut |

### 10.2 Rules

1. **Immutable and keyed, like curves.** `market.with_vol(name, cube)` returns a new market. There is no in-place rebind.
2. **Surface parameters are the risk factors.** Node vega is monetary vega times the interpolation weights and, with a smile model, times the model's parameter derivative. It is exact and needs no bump.
3. **State the curve-to-vol policy.** The proposed default holds the base vol at each contractual strike for curve-only risk. A 2D surface or an absolute-strike grid can reuse the lookup directly. If the smile uses moneyness, bind the base forward separately to freeze the coordinates. A cube shock still changes the lookup. For a moving smile use the scenario forward and report the additional vega × vol change contribution separately.
4. **Record units and time.** Use decimal rates internally. Record the expiry basis, shift, quote units and vega bump units. Validate the shifted inputs for Black. Cover zero time, zero vol and the expiry boundary with deterministic tests. Keep a physical exercise outcome separate from an expired, unexercised option.
5. **Fork on the cube.** A vol-only scenario reuses rates and reruns vol and dependent option calculations.

### 10.3 Smile, later

- SABR per expiry and tenor node as the first `SmileModel`, with beta fixed by convention.
- The fit runs in the calibration graph downstream of the curves, because it needs forwards (section 12).
- Check fitted smiles for negative density on a strike grid and test extrapolation in both wings.
- Moving expiry interpolation from vol to total variance is a separate decision. It changes numbers, so it ships as a versioned change with a parity report.

## 11. Bonds, the universe and Treasury futures

### 11.1 Where things live

| Thing | Kind | Lives in | Shape |
|---|---|---|---|
| Bond terms | Static reference | `BondUniverse`, one per process | Arrays with one row per bond, plus id to row |
| Contract rules and delivery dates | Static reference | Versioned contract table tested against the exchange rulebook | Small table |
| Basket for a contract month | Derived, static | Cache keyed by contract, month, delivery date, rule and universe revisions | Row indices into the universe and conversion factors |
| Bond prices or yields, financing rates | Market | Market context | Arrays aligned to universe rows |
| A futures position | Contract | The instrument | Code, month, quantity, entry price, basket key |

An instrument never holds the universe or a table cut from it. A worker process or thread receives keys and row indices. Validate quote IDs and universe revision before converting to row indices. Reject duplicate IDs, missing eligible quotes, empty baskets and non-positive conversion factors. Pin the reference revision for a run.

### 11.2 CTD selection and valuation

Start with one specified delivery date and a common price unit per 100 of face. Use the same settlement and entitlement conventions for dirty price, coupons retained by the holder and accrued interest at delivery. Let `D_i(t)` be the financing discount factor for bond `i` from settlement to `t` and `CF_i` its conversion factor.

```text
carry_i     = sum(coupon_ij * D_i(t_j) for coupons retained by the holder)
dirty_fwd_i = (dirty_i(settle) - carry_i) / D_i(delivery)
clean_fwd_i = dirty_fwd_i - accrued_i(delivery)
converted_i = clean_fwd_i / CF_i
selected    = argmin(converted_i, tie_break=bond_id)
F           = converted_selected - contract_adjustment
```

Define `contract_adjustment` in futures price points, common to all candidates. Keep it separate from each bond’s reported net basis. A bond-specific adjustment would change the ranking criterion. Choosing the delivery date optimally is outside this first model.

```mermaid
flowchart LR
    UNI(["universe"]) --> BASKET["basket<br/>rows and conversion factors"]
    SPEC(["contract table"]) --> BASKET
    DEL(["Delivery date"]) --> BASKET
    ADJ(["Contract adjustment"]) --> PRICE
    SEL(["selection market"]) --> RANK["converted forward<br/>per basket bond"]
    BASKET --> RANK
    RANK --> CTD["CTD<br/>ranking, switch margin"]
    VAL(["valuation market"]) --> PRICE["futures price<br/>through the CTD"]
    CTD --> PRICE
    BASKET --> PRICE
    PRICE --> OUT["Price, P&L and risk"]
    POS(["Quantity, multiplier and entry price"]) --> OUT
    RANK --> REPORT["Selection ranking and basis reports"]
    BASKET --> REPORT
    SEL --> REPORT
    QUOTE(["Observed futures quote"]) --> REPORT
```

The selection market drives which bond is cheapest. The valuation market drives prices. A frozen-CTD scenario forks only the valuation input, and a re-solved one forks both.

| Use | Selection | Why |
|---|---|---|
| DV01, key-rate ladders, small bumps | Frozen at the base market | Re-solving makes a ladder jump at a switch and gives the same answer everywhere else |
| Stress and large shocks | Re-solved per scenario | The switch is the risk being measured |
| Horizon rolls | Re-solved at each horizon date | Carry and accrued move the ranking with no market move |
| Reporting | Both, and the gap | The gap is the switch effect until a delivery-option model exists |

For a scenario-by-bond matrix, select a column per row. Keep the base index only while the same bond is eligible. The price comparison applies to the same basket, valuation inputs, delivery date and common adjustment. It does not imply an ordering for signed position P&L.

```python
# Columns sorted by stable bond ID give deterministic ties.
base_index = base_converted.argmin()
live_index = scenario_converted.argmin(axis=1)
frozen = scenario_converted[:, base_index] - adjustment
resolved = scenario_converted[np.arange(len(live_index)), live_index] - adjustment
switch_effect = resolved - frozen
```

- Publish both the selection and valuation snapshot IDs, selected bond, runner-up and gap in futures points. Flag ties and near switches. Report net basis and implied repo when an observed futures quote and financing conventions are available.
- The re-solved price is never above the frozen price, and the two are equal wherever the CTD does not switch. That is a test (Appendix A.4).
- Curve risk with fixed selection and adjustment follows `dF/dz = (d clean_fwd_ctd / dz) / CF_ctd`. Report the runner-up’s risk beside it. At a tie the minimum can have different one-sided derivatives.
- Past the last delivery date the contract no longer exists. It expires or is replaced by the next contract under an explicit roll rule. A CTD is never carried from one contract's basket into another's.
- Record the adjustment and its source, including any explicit zero assumption. A delivery-option model can supply it later.

### 11.3 Prerequisites

- Day counts checked against an independent oracle, Act/Act ICMA and both 30/360 rules in particular. The reference implementation's own review found its `Thirty360` applying the 30E/360 rule and Act/Act declared but not implemented.
- Settlement and delivery calendars.
- Price, yield and accrued functions tested against published worked examples and an independent library.
- Conversion factors tested against the exchange's published values. Version contract data against the applicable rulebook.

## 12. Calibration graph for market data

The graph replaces a hand-written solve order. Build dependencies from the helpers and resolved aliases, then publish one coherent snapshot. A quote fork reuses unaffected solves.

```mermaid
flowchart LR
    Q1(["base curve quotes"]) --> S1["solve base curve"]
    Q2(["spread quotes"]) --> S2["solve spread curve"]
    Q3(["second spread quotes"]) --> S3["solve second spread"]
    QV(["vol quotes"]) --> SV["build vol cube"]
    S1 --> S2
    S2 --> S3
    S1 --> SV
    S1 --> MKT["Validated market"]
    S2 --> MKT
    S3 --> MKT
    SV --> MKT
```

```python
specs = [
    CurveSpec("USD.SOFR.1D", discount_keys=("USD.STDCSA",)),
    CurveSpec("USD.UST-OTR.1D", over="USD.SOFR.1D"),
    CurveSpec("USD.XXX-FTP.1D", over="USD.UST-OTR.1D"),
]
# Resolve all producers first so declaration order is irrelevant.
owners = index_keys_and_funding_aliases(specs)
graph = Graph()
for spec in specs:
    helpers = compile_helpers(instruments, spec.key, as_of)
    reads = set(helpers.curve_keys)
    if spec.over is not None:
        reads.add(spec.over)
    parents = sorted({owners[key] for key in reads} - {spec.key})
    quote_key = ("quotes", spec.key)
    graph.input(quote_key, same=np.array_equal)
    needs = [("solve", key) for key in parents]
    graph.node(("solve", spec.key), quote_key, *needs)(
        make_solver(spec, helpers, quote_key, needs)
    )

register_market_assembly(graph, specs)
graph.freeze()
quotes = bind_quote_vectors(specs, quote_snapshot)
base = Run(graph, quotes)
market = base["market"]                         # warm all three solves
ftp = ("quotes", "USD.XXX-FTP.1D")
shocked = base.fork({ftp: quotes[ftp] + 2e-4})   # decimal-rate quotes only
shocked_market = shocked["market"]              # only FTP solves again
```

- **Inputs.** Each spec declares its key, base curves, funding aliases, interpolation and solver. The helper compiler records both sides of spread quotes. Reject unknown keys, duplicate producers and conflicting aliases. Make the helper set, valuation date and conventions part of the build key. Declare any changing fixing histories and external curves as additional inputs to the solves that read them.
- **Solves.** A solver factory binds immutable spec and helper metadata. The returned function reads its quotes and parent solutions through `View`. Its own calibration curve is an internal unknown. Return fitted parameters, residuals, convergence status, iterations and derivatives of model quotes against local **and upstream** parameters in named layout order.
- **Cycles.** A self-funded curve needs no edge to itself. Report genuine cycles by name at graph freeze, before any solve runs. When joint calibration is supported, collapse each mutually dependent group into one solve before freezing the DAG. Keep iteration inside that node.
- **Publication.** Gate assembly on convergence, finite outputs and residual limits per quote type. On failure identify the solve, helper and residual. Never publish a partially shocked market. Keep successful base results available. Downstream premium-to-vol fits need forwards and annuities. Bond spread fits need their discount curves.
- **Pricing handoff.** Extract the compatible batch inputs from the new snapshot and fork the pricing run separately. No pricing node reads the calibration graph. Preserve exact values or shared references for untouched inputs so a quote change outside the book causes no reprice.

In Appendix A.3, 15 shuffled quote instruments and curves declared in reverse order solved as SOFR, UST, FTP. An FTP quote move re-solved FTP only, and every fork equalled a fresh solve.

## 13. Risk and scenarios

### 13.1 From pillar to quote risk

For `N` instruments, `P` independent parameters and `Q` quotes, align every derivative by owning key and pillar before doing matrix algebra. Include upstream blocks read through composites. A funding alias adds no column.

| Array | Shape | Meaning |
|---|---|---|
| `G` | N × P | Derivative of instrument values with respect to `z` |
| `J` | Q × P | Derivative of model quotes with respect to `z`, including cross-curve terms |
| `A` | P × Q | Parameter move per unit quote move under the chosen calibration or hedge convention |
| `R = G A` | N × Q | Currency sensitivity per unit of each quote |

For an exact square calibration with nonsingular `J`, solve `R J = G`. In dependency order `J` is block lower triangular, so the transposed solve runs in reverse curve order. Avoid materializing an inverse. Use the [full helper Jacobian](../packages/finance/src/quant_toolkit/finance/pricing/risk/jacobian.py) for the cross-curve blocks. A collection of local Jacobians alone misses downstream recalibration.

```python
# Square, full-rank system with matched layouts
R = solve(J.T, G.T).T
currency_moves = R * quote_shocks[None, :]   # one requested bump per column
residual = G - R @ J
```

A decimal rate bump of one basis point is `1e-4`. A futures price tick or a vol quote requires its own signed unit conversion. For an overdetermined fit, differentiate the actual weighted or constrained solve. For a hedge strip, state the basis or projection rule, report rank and conditioning, and retain `G − R J` and uncovered blocks. Fail or flag an unstable mapping. Never silently use a pseudoinverse. Check quote sensitivities against bumping the inputs and recalibrating the affected curves.

### 13.2 Scenario lifecycle

```mermaid
flowchart LR
    Q["Quote shock"] --> C["Fork calibration run"]
    C --> S["Validated snapshot"]
    M["Parameter or fixing shock"] --> S
    S --> B["Bind book inputs"]
    P["Warm pricing run"] --> F["Fork pricing run"]
    B --> F
    F --> A["Requested measures"]
    A --> T["Restore original rows and scenario IDs"]
```

A scenario records the base snapshot, named targets, units, shock ordering and policies for vol, CTD and template rebinding. Reject conflicting moves through two aliases of one owner. Fork siblings from the same warmed base unless a path is explicitly sequential. Compute parallel gamma by differencing DV01 as in section 9.2. Report discontinuities such as CTD switches separately.

A horizon roll needs an as-of market, fixing availability and explicit treatment of intervening payments and exercises. Preserve contractual schedules where possible. Refresh curve preparation, live flows, observation masks, expiry and delivery eligibility. Never read observations published after the simulated cutoff. Keep results keyed by scenario, input row, measure and any pillar or leg axis.

## 14. Testing and performance gates

| Kind | What it proves |
|---|---|
| Unit | Every validation rule and boundary case |
| Round trip | Each document version loads, and reloaded contracts price the same |
| Parity | Compare new and current PV and risk on an agreed trade set and market snapshot, with a tolerance per measure |
| Oracle | Analytic results, an independent library for day counts, bonds and conversion factors, autodiff against hand-written adjoints, bumps against gradients |
| Graph | Validation errors, one computation per node, fork isolation, and every fork equal to a fresh run |
| Performance | Compile, warm reprice, PV with DV01, scenario latency and peak memory on representative books, against stored baselines |

Use [the benchmark helpers](../packages/common/src/quant_toolkit/common/testing/benchmark.py) for single trades and representative books. Record backend, versions, thread count, dimensions, warm-up and sample distribution. Separate construction, compilation, cold preparation and warm execution. Benchmark with coverage disabled.

| Warm request or change | Observable acceptance check |
|---|---|
| Five measures in section 9.1 | One primal pass, one fixed aggregate, no report allocation. Editing a separately requested report leaves the next PV unchanged |
| PV plus curve DV01 | One adjoint pass per supported batch. The PV agrees with the primal provider |
| Unrelated curve | No kernel call. A real bump to a shared owner invalidates all affected reads |
| Cube-only fork | One refreshed lookup per affected group, no rates pass |
| Fixing correction | Seasoned flows update. Unaffected scenarios and the parent keep their values |
| Parallel gamma under a 2D surface | One base and two bumped adjoints for PV, DV01 and gamma together. One shared vol lookup per group |
| Last spread quote changes | Only the last solve runs again. The market and prices agree with a cold rebuild |
| Larger book on the same universe | Reference tables stay constant in size. Track batch and scenario working memory separately |

Use `Run.pending` and opt-in `Run.events` together with provider call counters. Compare each fork with a fresh run and verify that the base is unchanged. Set a numeric overhead budget on the smallest production book before cutover. Aim for a few percent of a direct pass. Appendix A timings are machine-specific.

## 15. Coexistence and cutover

1. **Freeze a comparison set.** Save input records, calendars, conventions, as-of date, market data and expected results. Start with a receive-fixed SOFR swap, its reversed direction and a seasoned variant with realized and projected observations. Include a coupon step, a stub, an amortizer with and without exchanges and a separate fee.
2. **Compare from the bottom up.** Check dates, signs, rate kinds, principal flags, curve keys and observation windows exactly. Compare balances, accrual fractions, rates, discount factors, signed cash, leg totals, PV and risk with documented absolute and relative tolerances per unit. Identify the first divergent row by instrument, leg, period and event.
3. **Switch one product at a time.** Keep the existing route callable until parity and performance gates pass. Record each intentional convention change with an independent expected result. Route the product back if a release fails those gates. Remove the old path once its last caller has moved.

## 16. Delivery plan

| Phase | Deliverable | Exit gate |
|---|---|---|
| 0. Foundations | Parity harness, validated components, native contract documents, calendar and day-count checks | Round-trip fixtures, section 5 rules, independent day-count cases and a frozen swap baseline |
| 1. First swap | Direct Leg compilation, market binding and NumPy pricing. Extend to deposit and FRA | Reconcile compiled rows, leg PVs and cashflows. A parameter shock reuses schedules. A fixing correction updates a seasoned swap |
| 2. Engine and risk | Compiled adjoint, parameter ownership, per-curve calibration and quote risk. Add SOFR futures | Bumps agree with gradients. Recovered quotes meet tolerance. Monthly and quarterly futures reconcile rate, price and P&L including a partially fixed period |
| 3. Pricing graph | Connect the shared graph engine to leg measures and scenario forks. Add replayable market snapshots | One pass for the five measures. Direct and graph results agree. Replay preserves aliases and risk. Unrelated shocks do no work |
| 4. Vol and swaptions | Immutable cube, physical European swaptions, node vega and explicit sticky policy | Flat and constant scheduled strikes agree for both directions. Reject step-ups. Cube-only and gamma counts pass section 14 |
| 5. Bonds and Treasury futures | Bond analytics, shared universe, delivery rules, CTD selection and basis reports | Published conversion factors and independent price/yield cases match. Test ties, forced switches, basket changes and reference memory |
| 6. Calibration graph | Infer dependencies, fork quote scenarios and build vols downstream | Shuffled order and fresh solves agree. Isolate failed solves. Reject named cycles until the joint solve passes a coupled recovery test |

The [pricing graph pilot](dags/DAG-Financial-Math-and-Domain-Graphs.md#delivery-sequence) can use the existing compiled arrays. For calibration, decide how to pair product instances with market quotes before inferring dependencies. Keep joint solves inside a solver node.

**Later work** includes [linked balances and prepayments](leg_design.md#later-work-and-open-questions), [cash-settled swaptions](swaptions.md#5-what-is-not-here-yet), SABR, smile-adjusted risk, delivery options, exotics and cross-currency products with per-leg funding. The [portfolio design](portfolio_and_scenarios.md#trades-and-lots) covers executions and positions.

## 17. Risks and open decisions

| Risk | Mitigation |
|---|---|
| Graph and contract prototypes progress without product integration | Each phase ends with a production caller. No phase starts on a design alone |
| Breadth against team size | The phase gates, and the "Later" list stays closed |
| Convention errors stay hidden until bonds | Oracle tests in phase 0 |
| Nodes drift too fine and Python overhead takes over, or too coarse and nothing is reused | Rule 7, and profile before splitting a node |
| Mutable state inside a frozen market | Reject in-place edits and check that a new cube leaves the base and sibling scenarios unchanged |
| Intentional convention changes affect parity | A published difference log per product |
| The design lives in one head | This document, phase gates written as tests, and a second person on each phase's first caller |

### Decisions to close

| Before | Decision | Proposed starting point |
|---|---|---|
| Phase 0 | Python floor and use of the reference code | Target Python 3.12+ for the reference syntax. Confirm the firm’s open-source policy before choosing design reference, pinned dependency or vendoring |
| Phase 1 | Same-day cash and fixing publication | Include today’s cash and define a cutoff per index. Freeze both policies in the parity inputs |
| Phase 2 | Compiled backend | Confirm Numba and llvmlite availability for supported interpreters on the internal index. Evaluate C++ if unavailable |
| Phase 3 | Snapshot boundaries and performance budget | Agree the replay inputs and numerical tolerances, then set a measured budget for the smallest supported batch |
| Phase 4 | Vol units, expiry basis and sticky policy | Start with a quoted 2D grid and fixed-vol curve risk. Confirm units and basis before comparing vega |
| Phase 5 | Delivery date, adjustment and CTD defaults | Confirm a deterministic delivery convention and the report policies in section 11.2 with the desk |
| Apps integration | Trade identity and positions | Carry a caller-supplied row ID. Leave lot accounting with the trade system |
| Excel integration | Product construction and worksheet inputs | Replace the retired swap factory with product constructors. Map coupon inputs to `RateKind` and request PV and leg PVs together, preserving column order and duplicates |

## Appendix A. Evidence from the reference implementation

The original experiment notes report runs on 18 December 2026 against `b166131` on a two-core x86-64 Linux VM with Python 3.13.18, NumPy 2.3.5 and Numba 0.68.1. Sections A.2–A.5 describe experiments. To reproduce the measurements, retain the graph builders, generated inputs, seeds, call counters and benchmark commands alongside the revision. The checkout alone does not establish these timings or parity results.

### A.1 Test status

966 unit tests passed in about 20 seconds, with 2,036 subtests and 91% coverage with branch coverage on. 12 tests were skipped because the optional JAX oracle and the optional C++ date kernels were not installed.

The review also ran `python -m pytest -m unit --no-cov` on Python 3.12.16 at the same revision. It reproduced the pass, skip and subtest counts. That run excluded eight non-unit tests and did not measure coverage.

### A.2 Pricing graph on a swaption book

300 European swaptions (payers and receivers, expiries 1Y to 5Y, tenors 2Y to 10Y), a four-pillar SOFR curve, normal vols on a 3 by 3 grid, compiled engine. Passes were counted by wrapping the engine and cube methods. The graph has 5 nodes for PV only and 9 with risk, over 6 inputs.

| Request | Direct path | Through the graph | Agreement |
|---|---|---|---|
| PV + DV01 | 2 reprices, 1 adjoint, 3 vol lookups, 1 vol-parameter gradient (59 ms) | 1 adjoint, 1 vol lookup (23 ms) | Bit-identical |
| PV + DV01 + parallel gamma | 4 reprices, 3 adjoints, 7 vol lookups, 3 vol-parameter gradients (131 ms) | 3 adjoints, 3 vol lookups (72 ms) | PV and DV01 bit-identical. Gamma within 2e-11 relative |
| Vol-only scenario, PV | 1 reprice, 1 vol lookup | 1 vol lookup | Bit-identical |
| Bump of a curve the book does not read, PV | 1 reprice, 1 vol lookup | Nothing reruns | Bit-identical |
| SOFR +1bp, PV + DV01 | As the first row | 1 adjoint, 1 vol lookup | Bit-identical |

- The gamma difference is rounding in the bump. The direct path bumps through the market, which stores log discount factors and returns the bumped rates changed by about 4e-17. Given those same round-tripped numbers, the graph's gamma is bit-identical.
- In the graph path the adjoint pass took 68% of the time and the step that builds option terms and reads the vol took 29%. Most of that second step is static terms rebuilt on every call, which is why section 9 makes them a node of their own.
- Timings are the best of 7 samples of 20 warm calls.

### A.3 Calibration ordered by the graph

The three solves used 5 par swaps for SOFR, 5 par-spread quotes for UST-OTR over SOFR and 5 more for FTP over UST. The 15 quote instruments were shuffled and the curves declared in reverse order. The existing per-curve calibrator ran inside each node, unchanged.

| Check | Result |
|---|---|
| Solve order | SOFR, UST, FTP, inferred from what each quote instrument reads |
| Recovery | Zero rates within 2e-14 of the generating market. FTP shared the UST object. UST and the funding alias shared SOFR |
| FTP quotes +2bp | FTP re-solved. SOFR and UST objects reused. Equal to a fresh solve |
| UST quotes +1bp | UST and FTP re-solved. SOFR reused. Equal to a fresh solve |
| SOFR quotes +1bp | All three re-solved. Equal to a fresh solve |
| Mutual dependency | Reported as a named cycle before anything ran |

### A.4 CTD pattern

A synthetic four-bond basket with flat yields tested fork behaviour over six scenarios evaluated as one scenarios-by-basket array. This checks selection and reuse only. Bond pricing still needs independent verification.

- The frozen fork reran the valuation node only. The re-solved fork reran ranking, selection and valuation.
- The re-solved price was at or below the frozen price in every scenario and identical in the five where the CTD did not switch. The one scenario with a switch differed.
- The base run was unchanged afterwards.

### A.5 Graph engine overhead

The two engine files contain 509 lines of standard-library Python. These timings use a 20-node chain.

| Operation | Cost |
|---|---|
| Build a run and evaluate all 20 nodes | 9.5 µs, about 0.5 µs per node |
| Repeat request on a warm run | 1.2 µs |
| Fork that invalidates all 20 nodes | 4.8 µs |
| Fork with an unchanged input | 1.8 µs |
| Fork comparing a 100-float vector by value | 3.5 µs |

### A.6 Regression cases

1. **Two sources of truth.** On the older flat leg contract, `dataclasses.replace(leg, coupon_rate=0.05)` left the flat field at 5% and the schedule the pricer reads at 4%.
2. **Split decision.** A compounded coupon with the default observation convention compiled to 4 fixings over a one-year quarterly leg. With a daily reset frequency it compiled to 261.
3. **Day counts.** `Thirty360` returned 75 days for 15 January to 31 March, which is the 30E/360 answer. The US rule gives 76. `ActualActual`, `ThirtyE360` and `ThirtyE360ISDA` were enum members with no implementation.
4. **Mutable vols in a frozen market.** A frozen scenario copy shared its base market's vol store, so rebinding a cube on the base changed what the scenario saw.
5. **NumPy version drift.** The reference pins `numpy<2.4`. On NumPy 2.5.5 one serializer test failed because `NDArray` is a type alias object there and the check for an `NDArray[...]` field hint no longer matched.
