# Pricing Architecture

How a raw trade record becomes a price — from a row of data, through an instrument, into a
compiled `PricingProgram`, repriced against market data. This document lays out the flow,
the design decisions, and the patterns in play.

Products still build `CommonInstrument` legs. `leg_spec` also lowers a composed `Leg` directly, so
products can switch without changing `LegSpec` or `KernelInputs`. The [composed leg design](leg_design.md)
describes that migration.
See the [pricing work plan](pricing_backlog.md) for migration checks.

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


From a table of trades to a price. The `Factory` is illustrative — any mapping from a raw
record to an instrument; in practice `Swap.fixed_float_swap(...)` *is* a convention-resolving
factory.

```mermaid
flowchart LR
    T["Trade table<br/>(rows of raw fields)"]
    ROW["row -> dict"]
    FACT["InstrumentFactory<br/>(illustrative; registry-dispatched)"]
    SWAP["Swap.fixed_float_swap(...)<br/>resolve conventions"]
    RS["Swap<br/>receive_leg / pay_leg<br/>(pure contract, no curve)"]
    BOX["container<br/>(list of instruments)"]
    COMP["SwapPricer.compile(...)"]
    PP["PricingProgram<br/>(columnar KernelInputs)"]
    MKT["MarketContext<br/>(yield curves / vols)"]
    RES["PricingResult<br/>(PV, leg PVs, cashflows)"]

    T --> ROW --> FACT --> SWAP --> RS
    FACT -. "already fully specified" .-> BOX
    RS --> BOX --> COMP --> PP
    MKT -- "reprice(market)" --> PP
    PP --> RES
```

Reading it:
- **Row -> dict -> Factory -> Instrument.** A trade record is just data. A factory turns one
  record into an instrument. For a swap, `Swap.fixed_float_swap(...)` resolves market conventions
  from `(currency, index)` so the trader supplies ~4 fields, not ~25.
- **Resolve, or push to a container.** A `Swap` is a pure-data contract. Many of
  them collect into a plain container (a list — *not* a "Portfolio"; that word is reserved
  for the book layer designed in [portfolio_and_scenarios.md](portfolio_and_scenarios.md)).
- **Compile -> PricingProgram.** `SwapPricer.compile` lowers the instruments into one
  columnar `KernelInputs` and wraps it as a `PricingProgram`.
- **Reprice with market.** `PricingProgram.reprice(market)` is the cheap, repeatable step.

---

## 3. Layered architecture

```mermaid
flowchart TB
    subgraph CONTRACT["Contract layer — no market data"]
        CONV["ConventionRegistry<br/>(ccy, index) -> IndexFamily (curve layer)<br/>+ MarketConventions beside it (instrument layer)"]
        CI["CommonInstrument"]
        RS2["Swap"]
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

- `CommonInstrument.reset_frequency` decouples the reset cadence from the payment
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

---

## 5. Patterns in use

| Pattern | Where | Why |
|---|---|---|
| **Registry + Factory** | `common/registry.py`; `program_registry` keyed `Backend` (whole-portfolio engines); `kernel_registry` keyed `(kernel_id, Backend)` (narrow option kernels); `ConventionRegistry` keyed `(ccy, index)` | Pluggable dispatch; add an engine (a primal-only Rust program, say) or a convention without touching call sites. |
| **Resolved contracts** | `Swap`, `Deposit`, `Fra`, `SofrFuture` and `CommonInstrument` | Swaps, deposits and FRAs use `LegPricer`. The futures program lowers the reference period as a unit-notional leg and computes the quoted price and P&L. |
| **Flat leg, schedule truth** | `CommonInstrument.coupon_schedule` | The leg is flat to write (`coupon_type`, `coupon_rate`, `spread`, `cap` ...) and a schedule to price: a supplied `CouponSchedule` tags the leg `coupon_type = Custom` and is used as is, otherwise the flat fields build a one-event schedule at construction. The compiler lowers only the schedule, so the schedule governs step-ups and fixed→float switches. `leg.replace(coupon_rate=...)` rebuilds a derived schedule and keeps a `Custom` one. Amortisation follows the same shape: `amortization` names a generator (`Bullet`, `StraightLine`, `LevelPay`) driven by the window fields, or a supplied `notional_schedule` tags the leg `Custom`; `notional_profile(leg, schedule)` is the one per-period array the compiler reads. |
| **Functor instruments (`Priceable`)** | `instruments/priceable.py`; `swap(market, requests=None)`, `deposit(market)`, `fra(market)`, `future(market)`, `swaption(market)` | An instrument is a standalone calculator routed through the same compile→reprice machinery — compiled once on first call, cached, then repriced per market. Each instrument class resolves its pricer through `pricer_registry` (`compile_instruments`); requests are lenient, so a measure a product does not answer reads `None`. |
| **Lowering (source → IR → kernel)** | `leg_spec` resolves a leg to `LegSpec`; `compile_portfolio` assembles columns | One authored source of truth (the schedule); `leg_spec` lowers each distinct event once into per-period `CouponTerms` and resolves balances and principal flows, so the columnar form is *derived*, never hand-authored. Principal flows are fixed rows with `rate = period_frac = 1`, so no kernel knows about them. |
| **Struct-of-arrays (columnar)** | `KernelInputs` | Cache-friendly, vectorizable, and exactly what a numba/rust kernel consumes. Makes piecewise coupons free (a switch is just a varying column). |
| **Compile-once / reprice-many** | `PricingProgram.reprice` | A scenario/bump is one array pass, not a rebuild. |
| **Flatten-and-reduce** | rate kernels + dcf reducer | Ragged per-fixing work becomes segmented `reduceat`; no per-flow Python. |
| **Sentinel encoding** | `cap=+inf`, `floor/index_floor=-inf`, `proj_curve=-1` | Branchless shaping; a genuine `0.0` bound is distinct from "no bound" (`None`). |
| **Shared shaping algebra** | `pricing/kernels/shaping.py` — `shape_float`, `prep_obs`, `shape_period` | One implementation of the index_floor→spread→floor→cap algebra, `xp`-parameterized (numpy or `jnp`) and jit-safe, consumed by the numpy compiler and the JAX program (the Numba kernel mirrors it scalar-wise and is held to parity in CI) — they can't drift. |
| **Convention resolution** | `Swap.fixed_float_swap(...)` + `ConventionRegistry` | Trader fills ~4 fields; the `(currency, index)` `MarketConventions` bundle (`quant_toolkit.finance.instruments.conventions`: per-leg / per-product tiers) does the rest. The bundle is registered beside the `IndexFamily` the curve layer reads (`quant_toolkit.finance.conventions`), so curves never import instruments. |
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
- **Amortisation.** Built Oct 2026. `LegSpec.notional` is a per-period array and `principal_flows`
  derives the principal cash from it: under `PrincipalExchange.Final` each drop in outstanding
  notional is paid on its payment date, so a bullet repays once, an amortiser as it goes, and a
  balance left on the balloon date is repaid there. The leg says what is outstanding through
  `quant_toolkit.finance.instruments.schedules.amortization`:
  - `amortization = Bullet | StraightLine | LevelPay`, or `Custom` with a `NotionalSchedule` of
    `(start_date, notional)` events ("from this period the outstanding is X": known
    curtailments, a seasoned loan's history).
  - Window: `amort_start` (interest-only before it, default effective), `amort_end` (the
    balloon date, default maturity, may precede it), `amortization_term` (the solve horizon from
    `amort_start`; longer than the window leaves a balloon), `principal_frequency` (the coupon
    frequency or a slower multiple; principal dates must fall on coupon payment dates).
  - `LevelPay` solves the annuity payment on the principal grid for the schedule's own accrual
    fractions and re-solves it only when the coupon rate changes (a fixed step-up), holding it
    between changes. On a floating leg (an ARM) the payment depends on each reset's rate, so the
    balance path is a function of the projected rates: not a compile-time column but a
    reprice-time kernel stage (a per-leg recursion between the rate and cash stages, with the
    paydown flow slots fixed at compile and their amounts filled per reprice). Rejected until
    that stage exists rather than approximated with today's forwards, which would give right PVs
    and wrong delta.
  - A seasoned loan is today's outstanding as the face with `amort_start` today and the
    remaining term; the payment is recomputed from what is actually owed.
  - Not built: the rate-dependent notional stage (level pay on a floater, behavioural
    prepayment as a function of rates): a `notional_rule` per leg evaluated at reprice from the
    per-flow rates, numpy loop / Numba scan / `lax.scan`, pinned to the compile-time `LevelPay`
    profile on a fixed leg by test.
- **Portfolio / book.** A real aggregation layer (positions, netting, book-level risk) sits
  on top of `PricingProgram` — designed in
  [portfolio_and_scenarios.md](portfolio_and_scenarios.md).

---

## 8. Calibration layer

`quant_toolkit.finance.pricing.calibration` builds market curves from quotes. It wires three things — a
list of **calibration instruments**, a **solver**, and a **target curve definition** — into
one residual closure and hands it to the solver. The returned `CalibrationResult` contains
the solved `zero_curve` and a frozen `market` with the curve registered under its target
and discount keys. The caller's market stays unchanged.

- **Instruments are single-quote pricers.** A `CalibrationInstrument` exposes one `quote`
  and `implied(market)` — the model value of *that same measure*. The **residual measure
  lives on the instrument**, not the calibrator: `SwapHelper` → par rate, `DepositHelper` /
  `FraHelper` → simple money-market rate, `FuturesHelper` → convexity-adjusted rate,
  `SpreadHelper` → par-rate difference. Deposits/FRAs use `RateGenerator.simple_rate`;
  swaps compile once and reprice, reading par off the leg PVs by **iterating** the
  instrument's legs (fixed vs floating), never by positional index.
- **Residuals are quote-space, not PV.** `PV = 0` is the underlying concept (a par swap is
  worth zero), but the number handed to the solver is in **rate units** (`implied − quote`).
  This is the production norm (QuantLib `RateHelper::impliedQuote`, Strata par quotes): PV
  residuals scale with annuity × tenor and over-weight the long end, whereas rate residuals
  are ~O(1bp) across the curve → a well-conditioned Jacobian. The reprice still computes PVs
  internally; they are just the intermediate. *Which* PV is zero depends on the discount
  (funding) measure — see `funding_id` below.
- **Two solvers behind one `Solver` protocol.** `GlobalSolver` solves all nodes at once
  (scipy `least_squares`, finite-difference Jacobian = bump-and-reprice) and works for any
  interpolation. `Bootstrapper` solves pillar-by-pillar (`brentq`) and is valid only for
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

### 9.1 Instruments — soft and hard layer

The **soft layer** is the trader-facing builder: minimal input, conventions resolve the
rest. The same three builders cover the swap and both money-market instruments.

```python
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.instruments.resolution import Swap, Deposit, Fra

as_of = Date(2026, 6, 1)

swap = Swap.fixed_float_swap(notional=100e6, rate_index="USD.SOFR.1D", fixed_rate=0.041, tenor="5Y", as_of=as_of)
depo = Deposit.spot_deposit(rate=0.0432, tenor="3M", as_of=as_of)      # spot-start cash deposit
fra  = Fra.forward_starting(rate=0.0440, start="6M", end="12M", as_of=as_of)  # 6x12 FRA

# sign rides on the notional — positive = receive fixed, negative = pay fixed
# swap legs -> ['Fixed', 'GeometricAveraged']  (fixed vs compounded-SOFR);  funding_id 'STDCSA'
```

The **hard layer** is the resolved contract underneath: pure, fully-specified data with no
curve attached. A `Swap` is *iterable over its legs*, and each leg is a
`CommonInstrument` you can inspect:

```python
recv, pay = list(swap)                 # Swap iterates (receive_leg, pay_leg)
recv.coupon_type.name                  # 'Fixed'
recv.payment_frequency.name            # 'Annually'
recv.day_count_method.name             # 'Actual360'

# negative notional flips orientation: receive leg becomes the floating leg
recv_of_pay_fixed = list(Swap.fixed_float_swap(notional=-50e6, rate_index="USD.SOFR.1D", fixed_rate=0.041,
                              tenor="5Y", as_of=as_of))[0]
recv_of_pay_fixed.coupon_type.name     # 'GeometricAveraged'
```

Every overridable field is an explicit keyword on `fixed_float_swap` (`None` = take the
convention), routed to the leg it belongs to: `fixed_frequency` / `float_frequency` /
`fixed_day_count` / `float_day_count`, plus the float-shaping fields (`spread`, `cap`,
`floor`, `index_floor`, `rate_lookback`, `rate_lockout`). For a leg structure the
conventions can't express, build the `CommonInstrument` legs directly and construct
`Swap(...)` — the fully-general escape hatch. `funding_id` (default `STDCSA`) selects the discount curve independently of
the `rate_index` projection curve.

A leg has two faces. The flat coupon fields above are the simple one; the general one is a
`CouponSchedule`, which is what the pricer actually reads (the flat fields build a one-event
schedule when none is given):

```python
from quant_toolkit.finance.dates import Frequency
from quant_toolkit.finance.instruments.schedules import CouponSchedule, FixedCouponEvent, CompoundedCouponEvent

step_up = recv.replace(coupon_schedule=CouponSchedule(events=[
    FixedCouponEvent(start_date=recv.effective, coupon_rate=0.03),
    CompoundedCouponEvent(start_date=Date(2029, 6, 3), rate_index="USD.SOFR.1D", spread=0.001),
]), rate_index="USD.SOFR.1D", reset_frequency=Frequency.Daily, rate_calendar=pay.rate_calendar)
Swap(receive_leg=step_up, pay_leg=pay, currency="USD", index_name="USD.SOFR.1D")   # fixed 3% then SOFR+10bp

step_up.coupon_type                # CouponType.Custom — the flat type says a schedule was supplied
recv.replace(coupon_rate=1.0)      # a derived schedule follows the flat field (unit annuity)
step_up.replace(coupon_rate=0.09)  # a Custom leg's schedule is the coupon; the flat field is ignored
```

The [composed leg prototype](leg_prototype.md) handles these edits by replacing the entire
coupon definition. The [product serialization reset](leg_design.md#product-serialization-reset)
is planned for the switch to those builders.

Deposits and FRAs are the same kind of thing — legs, not a second instrument family:
`Deposit.spot_deposit(...)` is one fixed leg with `PrincipalExchange.Both`, `Fra.forward_starting(...)`
a one-period fixed vs single-fixing float pair, and both are `Priceable`
(`depo(market).pv` is zero exactly at the curve's simple rate).

### 9.2 Calibrating a curve

A `CurveCalibrator` takes single-quote helpers, a solver, and a target definition, and
solves for the curve that reprices every quote.

```python
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import CurveInterpolator
from quant_toolkit.finance.pricing.calibration import (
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
```

Swap `GlobalSolver()` for `Bootstrapper()` to bootstrap pillar-by-pillar with this local scheme;
both agree to ~1e-9.

For a registered target, the calibrator moves the atom owned by that key and holds
the other components fixed. This lets a term curve share a SOFR base while fitting
its own spread. The [FTP chain test](../packages/finance/src/quant_toolkit/finance/tests/unit/pricing/calibration/test_ftp_chain.py)
shows a sequential solve with shared curves.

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
    Swap.fixed_float_swap(notional=100e6, rate_index="USD.SOFR.1D", fixed_rate=0.041, tenor="5Y",  as_of=as_of),
    Swap.fixed_float_swap(notional=-25e6, rate_index="USD.SOFR.1D", fixed_rate=0.040, tenor="10Y", as_of=as_of),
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

Par rates come straight out of `SwapHelper.implied` — the same path the calibrator uses
internally. It compiles the swap once, reprices against the market, then **iterates the
swap's legs** (`for leg in swap`) to classify fixed vs floating by `coupon_type`, and
returns `-(Σ float_pv) / (Σ fixed_pv)`.  No positional assumption; a non-standard leg
structure (step-up fixed, multi-index basis) is handled by the same iterator.

```python
from quant_toolkit.finance.pricing.calibration import swap_helper

# rate=0.0 is a placeholder quote — implied() ignores it and reads off the curve
par_2y  = swap_helper(rate=0.0, tenor="2Y",  as_of=as_of).implied(market)  # ~0.04200
par_5y  = swap_helper(rate=0.0, tenor="5Y",  as_of=as_of).implied(market)  # ~0.04050
par_10y = swap_helper(rate=0.0, tenor="10Y", as_of=as_of).implied(market)  # ~0.04150

# these match the calibration inputs to ~1e-9 — the solver drove residuals to zero

# sweep a tenor grid — each helper compiles its own PricingProgram once
tenors = ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y"]
par_curve = {t: swap_helper(rate=0.0, tenor=t, as_of=as_of).implied(market) for t in tenors}
```

The leg iterator is what the calibration section (§8) calls out: *"read par off the leg
PVs by iterating the instrument's legs (fixed vs floating), never by positional index."*
`SwapHelper.__post_init__` builds `_fixed_idx` / `_float_idx` by walking the iterator
once; `implied` sums `leg_pv` through those index tuples on every reprice.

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
