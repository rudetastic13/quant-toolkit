# Pricing Architecture

Product constructors resolve trader terms into [composed legs](leg_design.md).
`leg_spec` lowers each signed leg to `LegSpec`. A compiled `PricingProgram` can then reprice
the same cashflows against compatible markets. The [architecture plan](rates-architecture-plan.md#16-delivery-plan)
tracks the next steps.

> **Backends & risk:** [engine_selection.md](engine_selection.md) — how a pricer's numeric
> backend is determined by the product's model (and why greeks must come from that same engine).
> [numba_engine.md](numba_engine.md) — the Numba engine implementation: analytic
> first-order risk for linear rates and European options, and a finite-difference-of-gradient
> approximation for second order.
> [sofr_futures.md](sofr_futures.md) — adding SOFR futures: instrument layer, contract-month
> dating, and convexity-adjusted calibration.
> [portfolio_and_scenarios.md](portfolio_and_scenarios.md) — DESIGN: the book-level layer
> (Portfolio, Scenario, measures, `portfolio @ scenario`) that sits on top of everything here.

---

## 1. Design philosophy

Three separations drive every decision here. They are best understood against the
anti-pattern they replace: a single stateful object that took the **curve in its
constructor** and carried `PV`/`KRD`/`accrued` methods plus cached DataFrames. That fusion
forced a full instrument **rebuild per shocked curve** (catastrophic for scenario
analytics) and made every concern entangled.

1. **Contract vs Market vs Analytics.**
   An *instrument* is a contract — what was traded. It holds **no curve**. A `MarketContext`
   holds the market data. A *pricer* combines the two. Because they are separate, the same
   trade reprices against any number of curves with zero rebuilds.

2. **Pure / impure split = a language-agnostic ABI.**
   The *pricer* is impure (resolves curves, looks up conventions, packs arrays). The
   *engine kernels* are pure: contiguous numpy arrays in, arrays out. The boundary
   (`KernelInputs`) is just arrays + offset maps, so a numpy kernel and a Numba
   kernel are interchangeable behind one registry key.

3. **Compile once, reprice many.**
   Instruments are *compiled* into a `PricingProgram` (columnar `KernelInputs`) one time.
   A scenario or curve bump is a single `reprice(market)` over the same arrays — never a
   rebuild. Sensitivities (DV01 / key-rate) are a separate layer that bump-and-reprices this
   program.

---

## 2. End-to-end flow

For a single instrument use `instrument(market, requests)`. For a homogeneous book,
`compile_instruments` in [priceable.py](../packages/finance/src/quant_toolkit/finance/instruments/priceable.py)
selects the registered pricer. Leg, futures, and swaption programs share the
[Program protocol](../packages/finance/src/quant_toolkit/finance/pricing/pricers/protocol.py).
Call `program.price(market, requests)` for product results and `result.get(name)` for a
measure. `PricingProgram.reprice` below is the lower-level leg kernel call.

`PricingProgram` keeps one prepared engine per backend. Separate valuations and
parameter bumps can reuse it while the curve geometry stays compatible. A geometry
change replaces the engine and its native gradient capability together.
[Engine selection](../packages/finance/src/quant_toolkit/finance/pricing/engines/selection.py)
honors explicit gradient backend choices.

The [leg graphs](../packages/finance/src/quant_toolkit/finance/pricing/graphs/legs.py)
and [futures and swaption graphs](../packages/finance/src/quant_toolkit/finance/pricing/graphs/products.py)
declare the public measures and their dependencies. A forward request uses the
pricing kernel. A risk request uses the adjoint graph and shares the gradient's
primal when the backends match. Each call creates one graph run. Cashflows,
coupon aggregates and labelled risk reports are assembled only when requested.

The [curve measures](../packages/finance/src/quant_toolkit/finance/pricing/pricers/curve_measures.py)
share the default curve selection for DV01 and parallel gamma. The compiled leg program
groups positions on the first request that needs a default curve. A single projection
curve takes precedence over discounting. Fixed-only positions use their discount curve.
Ambiguous positions return NaN unless the caller supplies `curve=`. Each pricing call
resolves the groups against the current market and computes fresh sensitivities.
The [risk graph](../packages/finance/src/quant_toolkit/finance/pricing/graphs/curves.py)
shares template binding and quote conversion. Without a template, DV01 sums raw
gradient columns directly. Both gamma outputs use the same pair of market forks
per reporting curve.

For successive requests, keep a `Valuation` from a leg product or compiled leg program.
The first request prices the batch. Later requests share intermediate results.

```python
base = swap.valuation(market)
pv = base["pv"]
coupons = base.get("annuity", "pv01", "par_coupon")
up = base.with_market(market.bump("USD.SOFR.1D", 0.0001))
change = up["pv"] - pv
```

`program.valuation(market)` works the same way for a batch. `base.requests()` lists
the five available measures. Each returns a read-only array, including for a single
instrument. Use `base["pv", "leg_pvs"]` or `base.get("pv", "leg_pvs")` for an ordered
dictionary. Use the one-shot API for cashflows, basis spreads and risk.

Treat the supplied market as immutable. A different market reuses the compiled
program and static geometry, then refreshes market-dependent results on demand.
The market is currently one graph input, so even an unrelated curve change
triggers a new kernel pass.


Product constructors resolve conventions and validate the resulting legs.
Compilation builds reusable arrays. Each market supplies curves and fixings for repricing.

```mermaid
flowchart LR
    Terms[Trader terms] --> Product[FixedFloatSwap]
    Legs[Explicit legs] --> Product
    Product --> Compile[LegPricer.compile]
    Compile --> Program[PricingProgram]
    Market[MarketContext] --> Reprice
    Program --> Reprice --> Result[PricingResult]
```

---

## 3. Layered architecture

```mermaid
flowchart TB
    subgraph CONTRACT["Contract layer — no market data"]
        CONV["ConventionRegistry<br/>(ccy, index) -> IndexFamily (curve layer)<br/>+ MarketConventions beside it (instrument layer)"]
        CI["Leg<br/>(coupon, principal, observation)"]
        RS2["FixedFloatSwap"]
    end
    subgraph MARKET["Market layer"]
        MC["MarketContext"]
        CN["key -> YieldCurve<br/>(origin + index family + fixings over a DiscountCurve)"]
        RG["RateGenerator"]
        VN["VolNamespace -> ModelVolCube"]
    end
    subgraph COMPILE["Compile / IR"]
        CMP["compile_portfolio<br/>(lowering)"]
        KI["KernelInputs<br/>(columnar struct-of-arrays)"]
        PP2["PricingProgram"]
    end
    subgraph ENGINE["Engine — pure kernels"]
        REG["program_registry<br/>Backend -> engine program"]
        RK["NumpyProgram / NumbaProgram<br/>(rate kernels, dcf, shaping)"]
        OK["option kernels<br/>kernel_registry (kernel_id, Backend)"]
    end

    CONV --> RS2
    CI --> RS2
    RS2 --> CMP --> KI --> PP2
    MC --> RG --> PP2
    PP2 -- "reprice" --> RK
    RK -. "registered under" .-> REG
    PP2 -. "option greeks" .-> OK
```

Dependencies point downward only: the contract layer knows nothing about markets or engines.

---

## 4. Inside `reprice` — kind-grouping and `reduceat`

The compiled form is **per-flow columns** (one row per accrual period across every leg of
every instrument). The hot path groups flows by `rate_kind` so the work is a handful of
vectorized kernel calls regardless of population size (1 instrument or 10,000 take the same
path).

```mermaid
flowchart TB
    KI3["KernelInputs columns (per flow)"]
    KG{"group by rate_kind"}
    FX["Fixed: fill fixed_rate<br/>(step-ups = varying column)"]
    FL["Float: project + shape"]
    OB["Compounded / Averaged:<br/>obs grid -> reduceat kernels"]
    RATE["rate per flow (F,)"]
    DF["DF per flow<br/>(one curve call per discount curve)"]
    CASH["cash = notional * rate * period_frac"]
    FPV["flow_pv = cash * df * sign"]
    LEG["leg PV = reduceat(flow_pv, leg_offsets)"]
    INST["instrument PV = bincount(leg_pv by instrument)"]

    KI3 --> KG
    KG --> FX --> RATE
    KG --> FL --> RATE
    KG --> OB --> RATE
    KI3 --> DF
    RATE --> CASH --> FPV
    DF --> FPV
    FPV --> LEG --> INST
```

### The three-tier grid (why ragged coupons don't loop in Python)

Compounded/averaged coupons are *ragged*: N accrual periods, each holding a different number
of daily fixings. Instead of a Python loop per period, the fixings are flattened into one
array with an offset map, and the per-period reduction is `np.add.reduceat`.

```mermaid
flowchart LR
    T0["Tier 0: instrument / leg<br/>row_offsets, leg_instrument"]
    T1["Tier 1: period grid (N)<br/>pay_dates, period_frac, notional"]
    T2["Tier 2: observation grid (M)<br/>daily fixings: fixing window + weight"]
    T2 -- "reduceat(offsets)" --> T1
    T1 -- "reduceat(row_offsets) + bincount" --> T0
```

Across a portfolio, every SOFR instrument shares the same daily fixing dates, so the rate
lookup is **deduped** (`np.unique(..., return_inverse=True)`): the curve is evaluated once
per unique calendar date, then scattered back via the inverse indices.

### Single-fixing reset windows (pay vs reset mismatch)

The observation grid handles coupons with *many* fixings per period. The complementary case —
one governing fixing per period, possibly on a different cadence than payment — is the
**reset window** machinery in `instruments/schedules/payment_schedule.py`:

- `ObservationConvention.reset_frequency` decouples the reset cadence from the payment
  frequency, and `fixing_type` (`FixingType.Advance` / `Arrears`) says whether the fixing is
  set at the start or the end of its window (in-advance IBOR-style vs in-arrears).
- The schedule carries per-period `reset_starts` / `reset_ends` columns — the projection
  window each accrual period reads. Aligned frequencies read the accrual window itself
  (Arrears) or the previous one (Advance); a **slower** reset (e.g. pay Monthly / reset
  Annually) builds its own reset-frequency grid and `searchsorted`-maps each accrual period
  to its governing window, so consecutive periods repeat the same window (downstream
  projection dedups the repeated dates).
- A synthetic **pre-effective window** (one reset term back, BDC-adjusted on the reset
  calendar) is prepended so an in-advance first period has something to read.
- A **faster** reset has no single fixing — that is exactly the compounded/averaged case,
  which routes to the Tier-2 observation grid above.

`pricing/kernels/compiler.py` carries these windows into `KernelInputs` for projection.

**Open term-index work.** Separate the index tenor and fixing lag from the reset cadence.
For example, an annual reset on a one-month index should take a one-month fixing and
hold it across coupons. Preserve aligned swap results and test both the projection and
basis ladders when a term curve shares a SOFR base.

### Adding a coupon column

In `instruments/leg/coupon.py`, add the scalar field to `CouponRow` and populate it
in the relevant coupon's `to_row()` method. Keep absent bounds as `None` and explicit
zero bounds as `0.0`. The leg pricer requests one row per event.

Add the matching array to `CouponTerms` in `pricing/kernels/specs.py` and to
`KernelInputs` in `pricing/kernels/inputs.py`. For a new optional bound, define its
numeric sentinel in `_UNBOUNDED`. This also supplies the default for principal payments.
The compiler allocates and copies rate columns by name as `float64`. Implement the
pricing and sensitivity rules in the relevant engines and test backend parity.

---

## 5. Patterns in use

| Pattern | Where | Why |
|---|---|---|
| **Registry + Factory** | `common/registry.py`; `program_registry` keyed `Backend` (whole-portfolio engines); `kernel_registry` keyed `(kernel_id, Backend)` (narrow option kernels); `ConventionRegistry` keyed `(ccy, index)` | Pluggable dispatch; add an engine (a primal-only Rust program, say) or a convention without touching call sites. |
| **Resolved contracts** | `FixedFloatSwap`, `OISSwap`, `Deposit`, `Fra`, `SofrFuture` over composed `Leg` terms | Swaps, deposits and FRAs use `LegPricer`. The futures program lowers the reference period as a unit-notional leg and computes the quoted price and P&L. Products validate their legs. |
| **One coupon definition** | `Leg.coupon`: a `FixedCoupon`, a `FloatingCoupon` or a dated `CouponSchedule` of them | The same rule is used flat or inside a dated event, so a step-up or fixed→float switch is a schedule, not a separate coupon type. Replacing the coupon replaces the whole rule, dated events included. Balances follow the same pattern: `Principal.amortization` is an `Amortization` rule or a dated `NotionalSchedule`. |
| **Functor instruments (`Priceable`)** | `instruments/priceable.py`; `swap(market, requests=None)`, `deposit(market)`, `fra(market)`, `future(market)`, `swaption(market)` | An instrument is a standalone calculator routed through the same compile→reprice machinery — compiled once on first call, cached, then repriced per market. Each instrument class resolves its pricer through `pricer_registry` (`compile_instruments`); requests are lenient, so a measure a product does not answer reads `None`. |
| **Lowering (source → IR → kernel)** | `leg_spec` resolves a leg to `LegSpec`; `compile_portfolio` assembles columns | One authored source of truth (the schedule); `leg_spec` lowers each distinct event once into per-period `CouponTerms` and resolves balances and principal flows, so the columnar form is *derived*, never hand-authored. Principal flows are fixed rows with `rate = period_frac = 1`, so no kernel knows about them. |
| **Struct-of-arrays (columnar)** | `KernelInputs` | Cache-friendly, vectorizable, and exactly what a numba/rust kernel consumes. Makes piecewise coupons free (a switch is just a varying column). |
| **Compile-once / reprice-many** | `PricingProgram.reprice` | A scenario/bump is one array pass, not a rebuild. |
| **Flatten-and-reduce** | rate kernels + dcf reducer | Ragged per-fixing work becomes segmented `reduceat`; no per-flow Python. |
| **Sentinel encoding** | `cap=+inf`, `floor/index_floor=-inf`, `proj_curve=-1` | Branchless shaping; a genuine `0.0` bound is distinct from "no bound" (`None`). |
| **Shared shaping algebra** | `pricing/kernels/shaping.py` — `shape_float`, `prep_obs`, `shape_period` | One implementation of the index_floor→spread→floor→cap algebra, `xp`-parameterized (numpy or `jnp`) and jit-safe, consumed by the numpy compiler and the JAX program (the Numba kernel mirrors it scalar-wise and is held to parity in CI) — they can't drift. |
| **Convention resolution** | `FixedFloatSwap(...)` + `ConventionRegistry` | Trader fills ~4 fields; the `(currency, index)` `MarketConventions` bundle (`quant_toolkit.finance.instruments.conventions`: per-leg / per-product tiers) does the rest. The bundle is registered beside the `IndexFamily` the curve layer reads (`quant_toolkit.finance.conventions`), so curves never import instruments. |
| **Market as a Mapping** | `MarketContext` | `market[key] = curve` assembles; `with_curve` / `bump` return frozen copies that propagate through composites by object identity; `VolNamespace` keeps the versioned-store pattern for surfaces. |

---

## 6. Key design decisions

- **The instrument owns no curve.** This single decision is what enables compile-once and
  kills the per-scenario rebuild. Market data flows in at `reprice`, not construction.
- **Request only the measures you need.** `PricingResult` exposes instrument PVs, leg PVs,
  optional cashflows and requested extras. Use `CashflowReport.is_principal` to separate
  principal exchanges from coupon flows. `result.get("dv01")` reads a requested DV01.
- **Compiled programs** operate on positions in input order. Book identity, netting and
  portfolio aggregation belong to the client.
- **Enums over strings.** `BDC`, `DayCountMethod`, `Frequency`, `Roll`, `CouponType`
  (with `.is_floating` / `.needs_observation_grid`) — typos are import-time, not runtime.
- **Piecewise coupons are first-class.** Fixed → float → fixed, arbitrary step-ups: pass a
  `CouponSchedule` on the leg and the per-flow `rate_kind`/`fixed_rate` columns express any
  switching with no special machinery. The flat coupon fields are the one-event shortcut.
- **One lowering for every product.** `LegPricer` compiles anything with `legs`; `SwapPricer`
  is its swap-shaped name. Money-market instruments are not a second pricing path.
- **Cap/floor on the final period coupon** (documented convention), with `index_floor` as the
  separate per-fixing floor that changes the compounding.
- **Lookback styles are explicit.** ISDA `Lookback` (default; rate at shifted date, real
  weight) vs `ObservationShift` (rate and weight from the shifted window); `lockout` and
  `payment_delay` stay orthogonal.
- **Reset cadence is decoupled from payment.** `reset_frequency` + `fixing_type`
  (Advance/Arrears) generalize the reset grid: aligned, slower (repeated window), or faster
  (observation grid) all fall out of one `searchsorted` mapping — see §4.

---

## 7. Extension points

- **Backends.** Register a program class under a new `Backend` in `program_registry` (contract in
  `finance/pricing/engines/registry.py`: `__init__(inputs, market)`, `compatible`, `reprice`; `value_and_grad`
  optional). It consumes the same `KernelInputs` /
  `KernelResult` contract — no pricer changes; the registry readmits a backend when one exists.
- **Options / vols.** Implemented for European swaptions: Black-76 / Bachelier kernels with
  full analytic greeks (value/delta/gamma/vega/vanna/volga) registered in `kernel_registry` under
  `(KERNEL_BLACK|KERNEL_BACHELIER, Numpy|Numba)`, and `SwaptionPricer` pricing off the
  compiled unit-coupon swap program (forward and annuity read from leg PVs; option greeks
  chained through the curve adjoint in `risk()`). Pricers resolve a `ModelVolCube` by name:
  a `VolSurface` (`FlatVolSurface`, or `GridVolSurface` — bilinear over expiry x tenor, flat
  beyond the edges) paired with its **units** — `VolUnits.Normal` (Bachelier) vs
  `VolUnits.Lognormal` (Black), which pick the option kernel (the model is not a contract field) — and an
  optional `SmileModel`. With no model the surface holds quoted vols and the cube is plain 2D
  interpolation; with one it holds the model's parameters, interpolated and then turned into a
  vol at the strike (`vol(expiry, tenor, strike, forward)`). The surface parameters are the vol
  risk factors: `cube.vol_gradient` is `d vol / d params`, and `SwaptionProgram.risk` returns
  monetary vega spread onto them as `vol_gradient[name]`. No smile model is implemented yet,
  and vol is held fixed under curve moves (sticky strike).
- **Sensitivities.** Implemented as three layers: `Sensitivities` (universal
  bump-and-reprice), `NumbaRisk` (exact adjoint ladders + FD-of-gradient gamma), and the
  `RiskEngine` front door that dispatches between them per
  [engine_selection.md](engine_selection.md) §7 — the clean replacement for the legacy
  rebuild-per-pillar KRD.
- **Amortization.** The [principal terms](leg_design.md#principal-and-settlement) determine
  each period's opening balance and which balance changes settle in cash. Compilation stores
  balances in `LegSpec.notional` and emits separate principal flows. Fixed level payments are
  recalculated when the coupon changes. Floating level payments require a
  [scenario-dependent balance calculation](rates-architecture-plan.md#73-balances-that-depend-on-the-scenario)
  and are currently unsupported.
- **Portfolio / book.** A real aggregation layer (positions, netting, book-level risk) sits
  on top of `PricingProgram` — designed in
  [portfolio_and_scenarios.md](portfolio_and_scenarios.md).

---

## 8. Calibration layer

`quant_toolkit.finance.calibration` builds market curves from quotes. It wires three things — a
list of **calibration instruments**, a **solver**, and a **target curve definition** — into
one residual closure and hands it to the solver. The returned `CalibrationResult` contains
the solved `zero_curve` and a frozen `market` with the curve registered under its target
and discount keys. The caller's market stays unchanged.

- **Instruments are single-quote pricers.** A `CalibrationInstrument` exposes one `quote`
  and `implied(market)` — the model value of *that same measure*. The **residual measure
  lives on the instrument**, not the calibrator: `SwapHelper` → par rate, `DepositHelper` /
  `FraHelper` → simple money-market rate, `FuturesHelper` → convexity-adjusted rate,
  `SpreadHelper` → the `par_spread` of one `BasisSwap`. Deposits and FRAs use
  `RateGenerator.simple_rate`. A basis swap solves for the additive annual spread
  on the quoted leg using its signed discounted accruals. For two tenors of one
  family the shorter tenor carries the spread by default. Other pairs default
  to the pay index. Set `spread_on="receive"` or `"pay"` to specify the quoted leg
  before applying the notional sign.
- **Residuals are quote-space, not PV.** `PV = 0` is the underlying concept (a par swap is
  worth zero), but the number handed to the solver is in **rate units** (`implied − quote`).
  This is the production norm (QuantLib `RateHelper::impliedQuote`, Strata par quotes): PV
  residuals scale with annuity × tenor and over-weight the long end, whereas rate residuals
  are ~O(1bp) across the curve → a well-conditioned Jacobian. The reprice still computes PVs
  internally; they are just the intermediate. *Which* PV is zero depends on the discount
  (funding) measure — see `funding_id` below.
- **Two solvers behind one `Solver` protocol.** `GlobalSolver` solves all nodes at once
  with SciPy's `least_squares` and works for any interpolation. Both calibrators supply
  the analytical Jacobian for built-in quotes. `Bootstrapper` solves pillar-by-pillar
  (`brentq`) and is valid only for
  *local* interpolators (`Linear` or `Flat` in either space); the calibrator rejects a global
  interpolator up front. Parameterisation is continuously-compounded zero rates at the
  pillars (`DF = exp(-x·t)`), with the origin node pinned at `DF = 1`.
- **Proj/disc split via `funding_id`.** A trade carries a **rate index** (projection curve,
  key `USD.SOFR.1D`) and a **funding id** (discount curve, key `USD.STDCSA` by default); the
  pricer resolves both keys at compile time and the market must register both. There is no
  alias from a funding id to an index: discounting at SOFR is the SOFR curve bound under
  `USD.STDCSA` as well, one object under two keys, and the engines give it one parameter
  block. A basis curve (Fed Funds projected, SOFR discounted) is then just different keys
  rather than a structural change.
- **Bond / treasury-yield seam.** `QuoteKind.Yield` is reserved for a future bond helper.

---

## 9. Worked example: quotes → curve → market → pricer → metrics

End to end: build instruments, calibrate a curve from a quote strip, bind it into a market,
price against it, and pull metrics. (Outputs shown are from a `2026-06-01` run.)

### 9.1 Constructing products

Product constructors accept trader terms and fill in the market conventions.

```python
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.products import Deposit, FixedFloatSwap, Fra, OISSwap

as_of = Date(2026, 6, 1)

swap = OISSwap(notional=100e6, fixed_rate=0.041, tenor="5Y", as_of=as_of)
term_swap = FixedFloatSwap(
    notional=-50e6, fixed_rate=0.042, tenor="5Y", as_of=as_of,
    currency="USD", rate_index="CME-TERM-SOFR", index_tenor="3M",
)
depo = Deposit(rate=0.0432, tenor="3M", as_of=as_of)      # spot-start cash deposit
fra  = Fra(rate=0.0440, start="6M", end="12M", as_of=as_of)  # 6x12 FRA

```

Positive swap notional receives fixed and negative pays fixed. Both legs store
unsigned balances. A full projection key such as `USD.CME-TERM-SOFR.3M` also works.
The index tenor selects the published rate. Reset frequency controls how often it
is observed. For term swaps the current pricer requires these intervals to agree.
The payment frequency can differ.

```python
assert swap.receive_leg is swap.fixed_leg
assert term_swap.pay_leg is term_swap.fixed_leg
recv, pay = swap
```

Use `fixed_frequency` and `float_frequency` to override the payment conventions.
`funding_id` defaults to `STDCSA`. For custom terms supply the two legs directly
with `FixedFloatSwap(fixed_leg=fixed, floating_leg=floating, receive_fixed=False)`.

A coupon is one rule for the whole leg or a dated schedule of rules. Editing replaces the whole
rule, so nothing can be left behind for the pricer to read:

```python
from quant_toolkit.finance.instruments.leg import CouponEvent, CouponSchedule, FixedCoupon, FloatingCoupon, RateKind

switch = recv.replace(
    coupon=CouponSchedule((
        CouponEvent(recv.effective, FixedCoupon(0.03)),
        CouponEvent(Date(2029, 6, 3), FloatingCoupon(pay.rate_index, rate_kind=RateKind.Compounded, spread=0.001)),
    )),
    observation=pay.observation,       # compounding needs the daily reset grid
)
switch.validate()                     # fixed 3% then SOFR+10bp
switch.is_mixed                        # True: fixed and index-linked periods
recv.replace(coupon=FixedCoupon(1.0))  # a unit annuity replaces the rule outright
```

A dated event must start a generated accrual period. The 2029-06-03 anchor is a Sunday and rolls
with the accrual boundary to Monday; an anchor inside a period is rejected at compilation.

A deposit has one fixed leg with initial and final principal exchanges. An FRA
pairs a single fixed coupon with a single floating coupon.

### 9.2 Calibrating a curve

A `CurveCalibrator` takes single-quote helpers, a solver, and a target definition, and
solves for the curve that reprices every quote. Helpers construct the same products
as the trading API. They keep the target quote, pillar date and residual calculation
in calibration. For example, a par swap helper prices a unit fixed coupon and
compares the implied par rate with the quote.

```python
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import CurveInterpolator
from quant_toolkit.finance.calibration import (
    CurveCalibrator, CurveDefinition, GlobalSolver,
    deposit_helper, fra_helper, swap_helper,
)

helpers = [
    deposit_helper(rate=0.0430, tenor="1M", as_of=as_of),
    deposit_helper(rate=0.0432, tenor="3M", as_of=as_of),
    deposit_helper(rate=0.0435, tenor="6M", as_of=as_of),
    fra_helper(rate=0.0440, start="6M", end="12M", as_of=as_of),
    swap_helper(rate=0.0420, tenor="2Y", as_of=as_of),
    swap_helper(rate=0.0410, tenor="3Y", as_of=as_of),
    swap_helper(rate=0.0405, tenor="5Y", as_of=as_of),
    swap_helper(rate=0.0415, tenor="10Y", as_of=as_of),
]

base   = MarketContext(as_of)                                       # empty starting market
target = CurveDefinition("USD.SOFR.1D", CurveInterpolator.LogLinearDF, discount_keys=("USD.STDCSA",))  # the swaps discount at SOFR

result = CurveCalibrator(helpers, GlobalSolver(), target).calibrate(base, jacobian=True)
result.solver_result.converged          # True
abs(result.residuals).max()             # ~1.9e-15  (every quote repriced)
print(result.report())                  # target, curve reads, solver and fit by pillar
result.rows[0].residual_bp              # implied minus market, in basis points
```

Swap `GlobalSolver()` for `Bootstrapper()` to bootstrap pillar-by-pillar with this local scheme;
both agree to ~1e-9.

Each solver trial prices the swap and basis rows together, runs one futures strip
and groups simple rates by curve and day count. Rows return in pillar order, matching
`result.residuals` and the Jacobian. The report uses decimal rates for quotes and
basis points for errors. Use `result.rows` to consume the same data in an application.

The target selects the parameter block to fit. For example, a spread helper receiving
SOFR against Fed Funds plus spread can set `target="USD.FEDFUND.1D"` to fit the paying
index while preserving the quote sign. The helper’s `projection_keys` and `discount_keys`
identify curve reads. `result.dependencies` lists the other parameter owners behind
those reads. A self-funded SOFR solve therefore has no external dependency even when
the program reads both `USD.SOFR.1D` and its funding alias `USD.STDCSA`.

For a registered target, the calibrator moves the atom owned by that key and holds
the other components fixed. This lets a term curve share a SOFR base while fitting
its own spread. The [FTP chain test](../packages/finance/src/quant_toolkit/finance/tests/unit/calibration/test_ftp_chain.py)
shows a sequential solve with shared curves.

#### Letting the graph choose the solve order

Pass the helpers in any order. Each helper names the target it fits, and its
projection and discount reads determine which other curves it needs.

```python
from quant_toolkit.finance.calibration import calibrate, compile_calibration

fit = calibrate(helpers, as_of=as_of)
sofr = fit.market["USD.SOFR.1D"]

# Both sets of fixed-float swaps project SOFR. Only the clearing regime changes.
cme = [
    swap_helper(rate=rate, tenor=tenor, as_of=as_of, rate_index="USD.SOFR.1D",
                funding_id="CME", target="USD.CME")
    for tenor, rate in [("3Y", 0.04101), ("5Y", 0.04051)]
]
plan = compile_calibration([*cme, *helpers], as_of=as_of)
print(plan.explain())
fit = plan.calibrate(jacobian=True)
print(fit.results["USD.CME"].report())
```

The plan solves SOFR first and then fits the CME discount curve. To fit a
spread over SOFR instead, pass a `market` containing the SOFR curve and a
`USD.CME` composite built from that curve plus a spread on the CME pillars.
The market supplies the valuation date and any external curves, fixings and aliases.
The input market stays unchanged.

Use `targets=[CurveDefinition(...)]` to override interpolation on new curves
or declare funding aliases. When a helper reads `USD.STDCSA` and no provider is
configured, the planner uses `USD.SOFR.1D` if available. Other missing curve reads
fail during planning. For custom helpers, declare `projection_keys` and
`discount_keys`. Helpers without curve reads and callable futures convexity
adjustments conservatively depend on all other targets.

Each mutually dependent group runs one joint solve. Its targets share the same
entry in `fit.results` and the same diagnostics in `fit.diagnostics`. Jacobians
cover the parameters fitted by that group, holding upstream fits fixed.
Each call to `plan.calibrate()` starts a fresh run with the quotes captured at
compilation.

#### Moving quotes without recompiling

Bind the plan once, then fork it for each quote scenario. A fork solves only the
curves that the moved quotes can affect and shares the other fits.

```python
bp = 1e-4
sofr = "USD.SOFR.1D"
base = plan.bind()
base_market = base.market                                # solve the base before forking

up = base.fork({sofr: base.quotes[sofr] + bp})           # every SOFR quote
q = base.quotes[sofr].copy()
q[2] += bp
third = base.fork({sofr: q})                             # one quote
print(third.pending())                                   # groups still to solve
shocked_market = third.market
```

- **Layout.** `plan.quotes` and `run.quotes` hold one read-only vector per target in
  ascending pillar order, whatever the order of the helpers. `plan.pillar_dates` gives the
  matching dates.
- **Units.** Use decimal rates and spreads. A futures quote is `(100 - price) / 100`.
- **Sharing.** A fork reuses only the fits completed before it was created, so read
  `base.market` first. Affected curves start from the parent's solution. This saves
  iterations, and the result matches a fresh solve within the solver tolerance.
- **Live quotes.** Pass a full snapshot with `run = run.fork(snapshot)`. Targets whose
  quotes did not change trigger no work.
- **One curve.** `run["USD.SOFR.1D"]` solves only what that curve needs. `run.market` and
  `run.result` solve everything.
- **Failures.** A scenario that does not converge raises an error that names its group. It
  publishes no market and leaves the base and other forks usable.

`plan.bind({key: values})` starts from different quotes, and `plan.bind(jacobian=True)`
captures Jacobians for the run and all its forks. Compile a new plan to change the
instruments, valuation date, fixings or external curves.

#### Fitting coupled curves

Use `JointCalibrator` when the quotes for each curve depend on the other curve.
Here the Fed Funds swaps discount on SOFR, and the SOFR basis quotes read Fed Funds.

```python
from quant_toolkit.finance.calibration import JointCalibrator, spread_helper

sofr, fed = "USD.SOFR.1D", "USD.FEDFUND.1D"
joint = JointCalibrator(
    instruments=[
        swap_helper(rate_index=fed, rate=0.041, tenor="1Y", as_of=as_of),
        swap_helper(rate_index=fed, rate=0.039, tenor="5Y", as_of=as_of),
        spread_helper(rate_index=fed, over=sofr, target=sofr, spread=0.001, tenor="1Y", as_of=as_of),
        spread_helper(rate_index=fed, over=sofr, target=sofr, spread=0.002, tenor="5Y", as_of=as_of),
    ],
    targets=[CurveDefinition(sofr, discount_keys=("USD.STDCSA",)), CurveDefinition(fed)],
    solver=GlobalSolver(),
).calibrate(base, jacobian=True)

print(joint.report())
fed_quotes_by_sofr_rates = joint.jacobian[joint.slices[fed], joint.slices[sofr]]
```

Each target contributes one owned zero curve. Other market parameters stay fixed.
The slices follow target order, then pillar date, for both quote rows and parameter
columns. Each trial returns implied quotes and derivatives together. For basis swaps,
the derivative includes both the swap PV and the signed annuity of the quoted leg.
`jacobian=True` exposes the final solver matrix without extra repricing. It describes the
fit. For risk to quotes, use a [risk template](#97-risk-to-the-template-quotes) on the fitted market.

Deposits and FRAs use the curve's log-discount derivatives. Swaps and futures use
the engine adjoint. If a futures convexity adjustment is a callable, only the
adjustment is bumped. A custom helper can define its own residual, so a batch
with such a helper keeps SciPy's numerical solve.

#### Checking whether the fit identifies the curves

A small repricing error can coexist with poorly determined curve parameters.
Both calibrators include the numerical rank and 2-norm condition number in
`report()` and expose them through `result.diagnostics`.

```python
diagnostics = joint.diagnostics
print(diagnostics.rank, diagnostics.n_params, diagnostics.condition)
for warning in diagnostics.warnings:
    print(warning)
```

The check uses the full solver residual Jacobian, including cross-curve effects
and any custom residual scaling. `GlobalSolver` supplies it even when
`jacobian=False`. With `Bootstrapper`, diagnostics are `None` unless you request
`jacobian=True`, in which case the check uses the quote Jacobian.

A condition number above `warn_condition` (default `1e4` on either calibrator)
records a warning. A rank-deficient joint fit still raises an error. A single-curve
fit reports rank deficiency as a warning.

### 9.3 Tying into a market

`calibrate` returns the solved curve and the market holding it under its key (and under every
`discount_keys` entry); the input market is untouched. The key brings SOFR's conventions, and
the market's `as_of` is the origin.

```python
from quant_toolkit.finance.markets import RateGenerator

market = result.market                       # USD.SOFR.1D and USD.STDCSA: one underlying curve, two keys
CN = "USD.SOFR.1D"
sofr_curve = market[CN]

# zero rates (continuously-compounded) at each pillar
sofr_curve.zero_rate(result.pillar_dates) * 100
# [4.300, 4.320, 4.350, 4.390, 4.197, 4.097, 4.017, 4.103]  (%, 1M … 10Y)

# discount factors at the same pillars
market[CN].discount_factor(result.pillar_dates)
# [0.99643, 0.98919, 0.97832, 0.95654, 0.91894, 0.88424, 0.81672, 0.66487]

# rate generation is separate from curve storage and market lookup
rates = RateGenerator(market)
t_6m = result.pillar_dates[[2]]   # index 2 = ~6M pillar
t_5y = result.pillar_dates[[6]]   # index 6 = ~5Y pillar
rates.continuous_forward_rate(CN, t_6m, t_5y)   # 6M→5Y cc forward

# simple (money-market) projection rate over the same window — Act/360
# this is exactly what the rate kernels project per observation period
rates.simple_rate(CN, t_6m, t_5y)     # 6M→5Y simple, SOFR's Act/360 convention
```

### 9.4 Tying to a pricer

The market plugs straight into the compile-once / reprice-many pricer. The pricer resolves
the swap's projection curve from `rate_index` (`USD.SOFR.1D`) and its discount curve from
`funding_id` (`USD.STDCSA`) — the same SOFR object under both keys here.

```python
from quant_toolkit.finance.pricing.pricers import SwapPricer

program = SwapPricer().compile([swap])   # compile once
priced  = program.price(market)          # reprice against any market
priced.pv          # 224,696.22   (receive-fixed at 4.1% vs ~4.05% par -> small positive PV)
priced.leg_pv      # [ 18,425,090.39, -18,200,394.17 ]   (fixed leg, float leg)
```

### 9.5 Metrics for sample instruments

The same `PricingProgram` yields a palette of metrics. **Single swap** — PV, per-leg PV, and
the per-flow cashflow table:

```python
cf = priced.cashflows           # CashflowReport: pay_dates, leg, notional, rate, df, flow_pv, ...
cf.flow_pv[:3]                  # [3,977,564.21, 3,853,881.73, 3,667,857.12]
```

**A book of instruments** compiles together; PV and DV01 come back per instrument:

```python
book = [
    FixedFloatSwap(notional=100e6, rate_index="USD.SOFR.1D", fixed_rate=0.041, tenor="5Y",  as_of=as_of),
    FixedFloatSwap(notional=-25e6, rate_index="USD.SOFR.1D", fixed_rate=0.040, tenor="10Y", as_of=as_of),
]
program = SwapPricer().compile(book)
program.price(market).instrument_pv      # [224,696.22, 305,787.36]  (first matches the swap above)
```

**Sensitivities** are a separate bump-and-reprice layer over the same program — parallel
DV01 and a key-rate ladder across the curve's pillars:

```python
from quant_toolkit.finance.pricing.risk import Sensitivities

sens = Sensitivities(program, market)
CN = "USD.SOFR.1D"

sens.dv01(CN)                       # [-46,296.63, 20,760.53]  (recv-fixed / pay-fixed signs)
krd = sens.key_rate_durations(CN)
krd.krd.shape                       # (2 instruments, 8 pillars)
krd.pillar_years                    # [0.09, 0.26, 0.51, 1.01, 2.01, 3.01, 5.01, 10.01]
krd.total                           # [-46,296.63, 20,760.53]  == DV01 (key-rate additivity)
```

### 9.6 Par swap rates from a calibrated curve

`SwapHelper.implied` returns `-floating_pv / fixed_pv` using signed leg PVs and a
unit fixed coupon. The helper sets `fixed_indices` and `floating_indices` from
`receive_fixed` at construction. It caches its pricing program for repeated calls.
Calibration and risk use `compile_swap_quotes` to price a strip in one program.

```python
from quant_toolkit.finance.calibration import swap_helper

# rate=0.0 is a placeholder quote — implied() ignores it and reads off the curve
par_2y  = swap_helper(rate=0.0, tenor="2Y",  as_of=as_of).implied(market)  # ~0.04200
par_5y  = swap_helper(rate=0.0, tenor="5Y",  as_of=as_of).implied(market)  # ~0.04050
par_10y = swap_helper(rate=0.0, tenor="10Y", as_of=as_of).implied(market)  # ~0.04150

# these match the calibration inputs to ~1e-9 — the solver drove residuals to zero

# sweep a tenor grid — each helper compiles its own PricingProgram once
tenors = ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y"]
par_curve = {t: swap_helper(rate=0.0, tenor=t, as_of=as_of).implied(market) for t in tenors}
```

### 9.7 Risk to the template quotes

Pillar risk is what the engines produce; a desk reports risk to the quotes of instruments it
trades. A `RiskTemplate` is that view: a strip of calibration instruments (par swaps, deposits,
futures) and a rule for how the base curve moves between their nodes. It changes no PV and
triggers no recalibration; it re-expresses `G = ∂PV/∂z` as `R = G B (J_T B)⁻¹` and reports the
remainder `U = G − R J_T` alongside.

```python
from quant_toolkit.finance.pricing.risk import RiskEngine, RiskTemplate

template = RiskTemplate.identity(helpers, name="calibration set")   # square: R = G J⁻¹ exactly
risk = RiskEngine(program, market, template=template).quote_risk()
risk.to_pandas()           # dv01 per quote with the reconciliation lines as columns
```

See [engine_selection.md](engine_selection.md) §7.4 for a par-swap template on a swap
book, and [risk_and_engine_design.md](risk_and_engine_design.md) §2 for the maths and the
safety checklist `bind` enforces.
