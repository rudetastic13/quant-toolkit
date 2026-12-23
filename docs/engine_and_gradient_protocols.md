# Engine and gradient protocols

> **December 2026.** The engine protocols and gradient selection are implemented for cashflow
> programs. Numba is a required finance dependency. The PyTorch and forward-mode authoring
> experiments remain proposals. See [engine selection](engine_selection.md).

**Recommendation.** Make one tested pricing formula the normal way for a product author to add
a payoff. Pilot PyTorch for new formulas. Keep the fast implementations for existing
products while we measure the trade-off. A new trade type should not require its author to learn
adjoints, sparse curve layouts or backend registration.

Two decisions are independent. We can standardize gradient dispatch for existing cashflows now.
The authoring benefit depends on differentiating the **whole product** (§3.2). Swapping the engine
under a leg pricer alone still leaves the author responsible for each product's chain rule.

Three questions come up whenever we price and risk a book:

| Question | Examples | Decision |
|---|---|---|
| **Engine**: how is the calculation executed? | NumPy, Numba, later C++ or PyTorch | Write the existing contract down as a protocol |
| **Differentiation**: where do sensitivities come from? | the engine's own gradient, finite differences | Add one `gradient` entry point |
| **Model**: how is the instrument valued? | discounted cashflows, Black, Bachelier, Hull-White, LMM | No new abstraction yet |

---

## 1. Why centralize gradient selection

Previously, product and template risk called Numba directly. Registering a new pricing engine
changed PV while sensitivities still came from Numba. The same prepared engine can now supply
both outputs. An explicit gradient backend lets callers validate a second implementation on
the same book. Numba remains the default source of native gradients for NumPy pricing.

---

## 2. Design

### 2.1 Engine protocols

The [protocols](../packages/finance/src/quant_toolkit/finance/pricing/engines/protocol.py) describe a prepared engine.

```python
class PricingEngine(Protocol):
    def compatible(self, market: MarketContext) -> bool: ...
    def reprice(self, market: MarketContext) -> KernelResult: ...


class DifferentiableEngine(PricingEngine, Protocol):
    def value_and_grad(self, market: MarketContext) -> GradientResult: ...
```

Keep the existing [program registry](../packages/finance/src/quant_toolkit/finance/pricing/engines/registry.py).
Type its values as factories accepting `(KernelInputs, MarketContext)` and returning a `PricingEngine`.
Resolve native gradient support once when preparing the engine. Keep reflection, registry searches
and optional imports out of the per-scenario kernel. Recheck `compatible(market)` before reuse.

Move `NumbaAdjointResult` into the shared protocol module as `GradientResult`. Preserve
the existing curve-slice helpers and expose the following data.

| Field | Contract |
|---|---|
| `primal` | Unbumped `KernelResult` from the engine used for differentiation, including leg PVs, rates and payment DFs |
| `layout` | [ParamLayout](../packages/finance/src/quant_toolkit/finance/pricing/engines/layout.py) for the same market and inputs |
| `cashflow_index_gradient`, `cashflow_funding_gradient` | Two float64 arrays of shape `(F, P)`, one row per cashflow |
| `instrument_index_gradient`, `instrument_funding_gradient` | The same contributions summed by instrument, shape `(I, P)` |
| `method`, `backend` | Actual differentiation method and backend, including any fallback |

Columns are derivatives with respect to the layout's **owned parameters** before basis-point scaling.
An alias or composite can reach the same column through both roles. Preserve both contributions.
Futures recover the forward-rate derivative from the index component and the live flow's discount
factor. Swaptions aggregate by leg before differentiating the forward and annuity.

### 2.2 Two ways to differentiate

Analytic adjoints and AAD are the same thing to a caller: the engine has its own gradient. That
leaves two strategies, and neither holds state, so plain functions are enough.

- **Native:** call `engine.value_and_grad(market)`.
- **Finite differences:** bump each curve parameter and reprice, for any engine that returns `rate`
  and `df`.

Finite differences can fill the whole result, including the index/funding split, because
`KernelResult` reports the coupon rate and the discount factor separately:

```text
index gradient    =  notional · accrual · sign · df   · d(rate)/dz
funding gradient  =  notional · accrual · sign · rate · d(df)/dz
```

For the current cashflow model, build the layout once. For each owned column, use
`market.bump(owner, ±shift)` with one nonzero entry in the owner block. This propagates the
shock to every alias and composite containing that atom. Use the same prepared engine for both
sides when compatible. Compute central differences of `rate` and `df` with a positive finite
step in parameter units. Multiply by the **base** values above. Stream the two bumped results
into one column at a time. A full gradient costs `2P` reprices plus the base if unavailable.

[KernelResult](../packages/finance/src/quant_toolkit/finance/pricing/kernels/inputs.py) permits
missing arrays. Check the required outputs before the bump loop. A PV-only result cannot supply
the split. Dividing PV by cash fails on zero coupons. Expired rows have zero gradients, and
fixed or fully realized coupons can still have funding risk. Keep historical fixings fixed.

### 2.3 One entry point

```python
class PricingProgram:
    def gradient(
        self,
        market: MarketContext,
        *,
        method: Literal["auto", "native", "finite_difference"] = "auto",
        backend: Backend | None = None,
        step: float = 1e-5,
        pricing_backend: Backend | None = None,
    ) -> GradientResult: ...
```

On `gradient`, `backend` selects the differentiation engine. On `price`, `backend` still selects
the pricing engine. Add a keyword-only `gradient_backend` to compilation and carry it through
product wrappers. An explicit gradient call overrides that setting. Resolve automatic choices
against the **effective** pricing backend, including any per-call override.

| Request | Selection |
|---|---|
| `auto`, no gradient backend named | Native gradient on the pricing engine, then a registered compatible Numba adjoint for the same model, then finite differences on the pricing engine |
| `auto`, gradient backend named | Native on that backend if supported, otherwise finite differences on that backend |
| `native` | Require a native gradient. Respect an explicit backend, otherwise try the native candidates above |
| `finite_difference` | Always bump the named engine or, if omitted, the pricing engine |

Explicit backend choices are binding. Raise for an unavailable backend or unsupported explicit
method. Only capability absence permits automatic fallback. Never catch a pricing exception, missing
fixing, invalid market or numerical failure and retry with another engine. A new payoff must establish
model equivalence before it can delegate risk to another implementation.

Record the resolved source on the gradient and expose it to high-level risk callers. An automatic
switch to finite differences should warn once per program, outside the bump loop. Latency-sensitive
callers can require `native`. Explicit finite differences need no warning.

### 2.4 Execution and reuse

- Preserve the PV-only path. Resolve a gradient only when a requested measure requires it.
- When pricing and risk share a native engine, use one `value_and_grad` pass and its primal.
  When engines differ, preserve the requested engine's price. Reuse the differentiation engine's
  own primal for its chain rules. A finite-difference run can reuse a matching base result.
- Share one gradient across measures in a valuation run. Key reuse by market/scenario, effective
  backend and method. Never reuse a base gradient on a shocked market solely because geometry matches.
- Carry the same choice through product gradients, the pricing DAG, bumped evaluations for gamma,
  template binding and calibration. Read the layout from the result. The
  [template Jacobian](../packages/finance/src/quant_toolkit/finance/pricing/risk/jacobian.py)
  uses the compiled program for both swap and futures helpers.
- Keep `RiskEngine(method="bump")` as an independent whole-product check for PV programs. Futures
  expose rate, price and P&L, so test them by bumping `FuturesProgram.price` directly.
- Keep model selection in the pricer. A different model can require different state, calibration
  and inputs. No model registry is needed for this change.

---

## 3. Could PyTorch supply the sensitivities?

Yes. A throwaway PyTorch engine was put in Numba's slot with the product code untouched. It contains
ordinary pricing code and no hand-written adjoint.

### 3.1 One backward pass is enough

Reverse mode normally needs one pass per output, which would be far too slow per cashflow. We can
avoid that because of two properties of our setup:

- each discount-factor lookup can be given its own copy per cashflow, so it affects only that cashflow
- `ln DF` at a lookup is linear in the curve parameters (`DiscountCurve.log_df_affine`)

So autograd differentiates with respect to the lookups, and a matrix product takes it to the pillars:

```python
log_df = const + coef @ z                                  # every lookup, linear in the pillars
pay, start, end = (leaf(log_df[use]) for use in lookups)   # one copy per cashflow
flow_pv = price(pay, start, end)                           # ordinary pricing code

g_pay, g_start, g_end = torch.autograd.grad(flow_pv.sum(), (pay, start, end))
funding = g_pay[:, None] * coef[pay_use]
index = g_start[:, None] * coef[start_use] + g_end[:, None] * coef[end_use]
```

For compounded and averaged coupons, sum the observation contributions into their cashflow.
The sum trick requires **independent per-use inputs**. A shared curve tensor differentiated after
aggregation gives a book gradient and loses the cashflow rows. Do not apply it across coupled
payoffs without proving the same independence. A detached lookup also breaks higher derivatives
back to the original curve. For gamma, retain the differentiable path or explicitly propagate
the second derivative through the affine map.

### 3.2 Who writes the derivative?

| Level | Autograd replaces | We still write | Flex point |
|---|---|---|---|
| **1. Engine** | the adjoint in `NumbaProgram` | swaption, futures and par-rate chain rules | `DifferentiableEngine` |
| **2. Whole product** | those chain rules too | pricing formulas only | `Program.pillar_gradient`, which a product can implement itself |

Level 1 fits the design in §2. Level 2 needs a pure product formula that accepts tensor inputs,
including any leg PVs, forwards and volatilities. `kernels/shaping.py` already works this way: its `xp=` argument
accepts `torch` unmodified.

### 3.3 What has to be in place

| Need | Status | When |
|---|---|---|
| Choose the gradient engine separately from the pricing engine | `gradient_backend`, §2.3 | protocol PR |
| A result type not named after Numba | `GradientResult`, §2.1 | protocol PR |
| `Backend.Torch`, registered only on request | New. `import torch` takes about 1.3 s (4 s the very first time), so it must not run on a normal import, and `auto` only considers it when enabled for the product. | with the experiment |
| Lookup tables and historical fixings outside `NumbaProgram` | The prototype borrowed a `NumbaProgram` for these. They are plain NumPy and should move to a shared module. | with the experiment |
| Product formulas as pure functions | Needed for level 2 only | later, one product at a time |

### 3.4 Measurements

The measurements here and in §6 come from prototypes. Before changing defaults, check in
the benchmark driver, input book, environment, thread settings, warmup and comparison tolerances. Report import, preparation and warm execution
separately, including peak memory and latency percentiles.

Reported setup for this section was PyTorch 2.16 (CPU, 4 threads), Numba 0.68, one SOFR curve with 9 pillars.

**Accuracy**, as the largest relative difference from today's results:

| Check | Difference |
|---|---|
| Per-cashflow gradients: 24 capped, floored and spread swaps, all 5 curve schemes | 7e-14 |
| `dv01` and `zero_ladder` for swaps, swaptions and futures, through existing product code | 2e-13 |
| Level 2: whole swaption, curve gradient and vega | 2e-13 |
| Level 2: exact parallel gamma vs today's `gamma_1bp`, which differences the gradient | 2e-7 |

**Speed**, as warm median milliseconds for per-instrument gradients:

| Swaps | Numba adjoint | PyTorch | Finite differences on NumPy* |
|---:|---:|---:|---:|
| 1 | 0.09 | 0.68 | 3.1 |
| 50 | 1.6 | 2.8 | 53 |
| 250 | 8.7 | 14.5 | 441 |

\* Estimated as 18 reprices (two per pillar). It grows with the number of pillars.

On books of 50 or more swaps, PyTorch took about twice as long as the Numba adjoint and was roughly 19–30
times faster than the finite-difference estimate. A single swap is dominated by fixed overhead. Two choices matter:

- **The lookup-to-pillar step in §3.1 should be a compiled sparse product.** Written with dense NumPy
  arrays, it took most of the run time and made PyTorch look 8–11 times slower than Numba. It is a
  linear map with no payoff logic, so every autodiff engine can share it.
- **Limit the thread count.** The table uses 4 threads, which beat PyTorch's default of 14 here.

### 3.5 What it would and would not buy

**Gains**

- New payoffs need only pricing code, not a matching adjoint.
- A second differentiation can compute directional gamma on a smooth, connected graph. A full Hessian needs more work.
- The prototype covers more curve schemes than the current log-linear JAX oracle.
- Eager execution has no recompile per book shape, which is the reason
  [engine_selection.md](engine_selection.md) gives for keeping JAX out of production.

**Costs**

- Dropping the hand-written adjoint costs about a factor of two on curve risk. After the speedup in §6.3
  the gap depends on the workload. See the measured cases in §6.4.
- Autograd can only differentiate PyTorch operations, so it cannot reuse `NumbaProgram`. The PV
  calculation (project rates, apply floors, spreads and caps, compound, discount) already exists in
  `NumpyProgram`, `NumbaProgram` and `JaxProgram`. To avoid a fourth copy, write it once against an `xp`
  array module, as `kernels/shaping.py` does. A test version for compounded swaps ran unmodified on
  PyTorch, JAX, HIPS autograd and PyTensor; only the segment sum needed a line or two per library.
- At an exact cap or floor tie, `torch.maximum` returns a derivative of 0.5, while Numba returns 1.
  Keep smooth-point parity tests separate from explicit tie tests. Decide the convention for each
  payoff and implement it consistently before enabling interchangeable engines. Central differences
  at a kink do not establish a unique derivative.
- It is a large optional dependency.

**Suggested use.** Validate the engine against existing products, then test product authoring
on a new payoff. The second experiment is the reason to consider a production dependency.

---

## 4. Protocol PR

1. Introduce the protocols, typed factories and neutral result in §2. Keep the old Numba result
   name as an alias for existing imports. Preserve the separate option-kernel registry.
2. Implement selection, finite differences and result reuse. Replace backend-name checks in
   [PricingProgram](../packages/finance/src/quant_toolkit/finance/pricing/pricers/base.py) and
   [the leg graphs](../packages/finance/src/quant_toolkit/finance/pricing/graphs/legs.py).
3. Route product risk, pillar risk and template Jacobians through that selection. Update
   `RiskEngine._resolve`, `RiskTemplate.bind` and calibration defaults. Preserve explicit JAX
   oracle requests and keep `NumbaRisk` available to callers who select it directly.
4. Run the following checks before introducing PyTorch.

| Case | Required result |
|---|---|
| Required Numba dependency | Register Numba unconditionally and test NumPy gradients through an explicit backend selection |
| Spy engines, explicit overrides, unavailable engine | Correct engine selected, one native call for fused requests, no derivative work for PV alone, clear errors for invalid pins |
| Shared SOFR funding alias and composite spread curve | Correct owner columns, index plus funding matches whole-PV bumps, no double counting |
| Fixed, mixed, seasoned and expired flows | Per-flow and per-instrument parity, including zeros, historical fixings and principal exchanges |
| Swaptions and futures | Compare the full product with independent price bumps under matching volatility and convexity assumptions |
| Repeated scenarios and changed pillar geometry | Reuse compatible preparation, invalidate stale results and rebuild incompatible preparation |

A finite-difference prototype reported first-order agreement to 1e-9 and `gamma_1bp` agreement
between 3e-7 (swaptions) and 5e-5 (futures). Specify units, absolute and relative tolerances,
and a step-size sweep before using those numbers as test limits.

## 5. Gamma and scope

Keep the two gamma APIs distinct. `gamma_1bp` measures the change in a position's DV01 under
a parallel move. `RiskEngine.gamma` returns the book's pillar matrix scaled by `0.5 * bp**2`.
Preserve the existing native path for the latter in this PR. A portable implementation can
difference native gradients at bumped markets and must preserve scaling, symmetry, cross-block
columns and historical fixings. Do not silently nest finite differences for second-order requests.
That can cost quadratic work in the pillar count and amplify cancellation.

Defer a model protocol, strategy registry and general operation graph. Production PyTorch would
revisit the runtime tape decision in [risk_and_engine_design.md](risk_and_engine_design.md) §4.

---

## 6. PyTorch as a product-authoring path

**Proposed direction.** Give the team one way to write a product. Use PyTorch for the first
implementation of new differentiable payoffs. Keep the current NumPy and Numba paths for supported
books until a measured replacement meets their requirements. A single unsupported trade should
not silently move a large homogeneous book onto a slower engine. Select by compatible product
batch and restore original position order. Preserve explicit backend requests.
Before choosing defaults, compare the same authoring exercise with decorated Numba formulas (§6.6).

### 6.1 What a product author writes

For a simple caplet paid at accrual end with normal volatility, the proposed interface looks like
this. The library supplies the market operations and the tested Bachelier formula. Inputs can be
batched. The product author can read the payoff without learning PyTorch.

```python
def caplet(m, t):
    forward = m.forward_rate(t.index, t.start, t.end)
    vol = m.normal_vol(t.index, t.expiry, t.strike, forward)
    unit = bachelier_call(forward, t.strike, t.expiry, vol)
    return t.notional * t.accrual * m.df(t.discount_key, t.end) * unit
```

This is illustrative API design. The original caplet prototype reported curve-risk agreement
with a whole-product bump to 3e-9. The example assumes a live option, a decimal strike, an
expiry in years, annualized normal volatility and a precomputed accrual fraction.

| Responsibility | Owner |
|---|---|
| Payoff, sign, contractual dates, units, applicable model, fixing and settlement rules | Product author, with a domain reviewer |
| Schedule resolution, market queries, batched shapes, float64 tensors, gradient tracking, curve ownership and result packaging | Toolkit |
| Known-value examples, limiting cases, independent risk checks and performance budgets | Author and reviewer using a shared test harness |

**The pilot succeeds when a second team member can add a related payoff**, such as a floorlet,
using the documented functions and tests without modifying engine code, implementing a backward
pass or writing a product-specific chain rule. Record the files touched, custom derivative code,
review time and mistakes the harness caught. Compare with implementing the same payoff through
the existing pricer path.

For a new payoff, keep tensor-valued market queries connected to the curve and volatility
parameters. A standard NumPy market lookup converted to a tensor afterwards loses the derivative.
The library should provide a working reference product, a copyable test fixture and one command
to run the checks. Reserve custom differentiation and specialized kernels for library maintainers.

Use test cases the reviewer can reason about. A caplet minus a floorlet with matching terms
equals the discounted forward payoff. At zero volatility the value reduces to discounted
intrinsic value. Check a scalar and a heterogeneous batch, compare curve and volatility
sensitivities against independent bumps, then vary one position to detect cross-position leakage.
A gradient that matches the same wrong pricing formula is insufficient.

The authoring layer should catch these mistakes early.

| Hazard | Library behavior |
|---|---|
| Scalar branching on a vector or conversion to a Python float | Test batched execution and detect accidental loss of gradient connectivity |
| Invalid arithmetic in an inactive branch | Supply safe primitives and test values and gradients at boundaries |
| A hard digital, cap or floor at a discontinuity or kink | Require explicit pricing and sensitivity conventions. Smoothing changes the payoff and needs review |
| A book sum hides offsetting errors | Compare per-position risk with independent bumps and sum back to the portfolio |

A single product formula removes hand-written chain rules for that path. Retaining a separate
fast implementation still requires parity tests. The prototype's estimated line-count savings
(270 lines with Numba retained, 800 without it) depend on which implementations can actually
be retired.

### 6.2 Delivery and decision points

| Step | Deliverable | Evidence needed to proceed |
|---|---|---|
| 1 | Engine and gradient protocols (§4) | Existing prices and risk reconcile, including explicit NumPy gradients |
| 2 | Daily compounding optimization (§6.3) in a separate PR | Compressed and full grids agree across dates and fixings. Benchmark curve-key caching independently |
| 3 | Share lookup preparation and fixing overlays across engines | Keep shared preparation independent of engine classes. No regression in the existing fast path |
| 4 | Opt-in PyTorch engine and one end-to-end caplet | Verify cashflow gradients and put the formula, market operations and author tests in the same pilot |
| 5 | Independent floorlet implementation and one existing product | Demonstrate the authoring benefit and compare cold start, warm latency, memory and calibration cost |
| 6 | Decide defaults per product family | Publish budgets and results for interactive, Excel and repeated-book workloads. Update both engine design documents before changing defaults |

Keep PyTorch optional during the pilot. Removing JAX or Numba requires a separate decision
about validation coverage, distribution and measured performance. The prototype reported
238 of 239 pricing tests passing with PyTorch substituted in the Numba registry slot. One
test checked class identity, and direct `NumbaProgram` tests still ran on Numba. Run the
pilot under its own backend key before claiming parity.

### 6.3 Merging daily compounding

The first implementation covers daily compounded coupons with zero lookback and zero
lockout. [Observation preparation](../packages/finance/src/quant_toolkit/finance/pricing/engines/observations.py)
runs when preparing a NumPy or Numba engine. The compiler keeps the daily grid and marks
plain daily schedules explicitly. A shifted schedule stays daily even if all its weights
line up. The JAX validation path continues to use the full grid.

A daily rate accrued over its own fixing window is a ratio of discount factors, so a run of ordinary days
cancels down to its two ends:

```text
(1 + r₁w₁)(1 + r₂w₂)…(1 + rₙwₙ)  =  DF(start) / DF(end)
```

A merge is valid only within a single compounded cashflow. Require **all** of the following.

1. Every row is projected on the same curve. The fixing end of each row equals the next
   fixing start. Adjacent interest windows alone are insufficient.
2. Each weight equals the year fraction used to project that fixing, and the merged window's
   projection year fraction equals the sum of the weights. Preserve the original total weight
   in the coupon denominator. Check the actual projection convention for each enabled engine.
3. No per-fixing index floor or nonzero inclusive spread changes a factor. Apply exclusive
   spread and period-level cap and floor after reduction as before. Never telescope averages.
4. Keep realized rows separate and preserve missing-fixing errors. Build the compressed view
   during market preparation, leaving the contractual grid intact. Rebuild when the projection
   origin, fixing eligibility or relevant geometry changes. Reuse across same-geometry bumps.

Both prepared engines check the market origin before reuse. NumPy also uses the full grid
when a merged curve projects on a basis other than ACT/360. Constructing NumpyProgram
without a market provides the full-grid reference for [parity tests](../packages/finance/src/quant_toolkit/finance/tests/unit/pricing/test_telescoping.py).

In a prototype, a $1m 5Y swap was merged on its trade date and repriced 30 days later on NumPy:

| Grid | PV |
|---|---:|
| Full daily grid | -14,391.26 |
| Merged grid, reused | -18,133.94 |
| Merged grid, rebuilt | -14,391.26 |

The reused grid raised no error. Add this case as a regression test for every engine.

**Counterexample.** On the weekday calendar, 8–11 June 2026 with a two-business-day lockout
produces fixing windows `8→9`, `9→10`, `9→10`. All three weights are `1/360`. The last
factor repeats, so replacing the three by `DF(8) / DF(10)` drops one factor. Rule 1 prevents
this, because the second window ends on the 10th and the third starts on the 9th.

**Potential extension for lookbacks and lockouts.** The following prototype goes beyond the current implementation. Rows that do not qualify stay
daily. For one 5Y swap on Numba, merged and full grids agreed to 1e-13 or better on coupon rates
and on index and funding gradients:

| Coupon | Daily rows | Rows after merging |
|---|---:|---:|
| Plain | 1,246 | 5 |
| Lockout, 2 days | 1,246 | 10 |
| Lockout, 5 days | 1,246 | 25 |
| Lookback, 2 days | 1,246 | 1,043 |
| Lookback, 5 days | 1,246 | 306 |
| Lookback, 2 days with observation shift | 1,246 | 5 |
| Lookback, 2 days and lockout, 2 days | 1,246 | 1,043 |

A lookback without observation shift gains less, because around weekends and holidays the weight
no longer matches the fixing window (rule 2). These were new trades. Trades in progress with a
lookback or lockout still need the same check.

The regression tests compare PV, realized coupon rate, index and funding gradients, and scenario rolls across a fixing
date. They cover weekends, holidays, stubs, delayed payments, lookback with both weighting styles,
lockout, mixed coupons and expired flows.

Reported prototype timings in milliseconds for 1,000 swaps on Numba, full grid → merged grid:

| | PV | Gradient |
|---|---:|---:|
| New trades | 20.6 → 0.21 ms | 33 → 0.50 ms |
| Trades in progress | 21.4 → 1.65 ms | 36 → 2.2 ms |

The prototype reported 239 passing pricing tests.

**Gamma.** Once merged, a plain coupon is two exponentials, so its gamma has a closed form. Timings
in milliseconds for 1,000 new swaps on one curve with 9 pillars:

| Method | `gamma_1bp`, one number per swap | `RiskEngine.gamma`, 9 × 9 matrix for the book |
|---|---:|---:|
| Today, bumping the gradient | 115 | 638 |
| Today's method, merged grid | 13.9 | 7.3 |
| PyTorch second pass, merged grid | 4.0 | 19.1 |
| Closed form in NumPy, merged grid | 0.28 | 0.77 |

Most of the saving comes from merging. The closed form covers only coupons that merge to a single
row, so it is an optional follow-up. §5 describes how the two gammas differ.

### 6.4 Where the performance change would be felt

Milliseconds, with daily compounding merged in both columns:

| Task | Today's engines | PyTorch |
|---|---:|---:|
| `dv01`, 1 swap | 0.37 | 1.1 |
| `dv01`, 200 swaptions | 2.9 | 4.3 |
| `dv01`, 12 SOFR futures | 0.7 | 1.6 |
| Calibrate a curve to 13 swaps | 22 | 36 |
| PV, 1,000 swaps in progress | 1.7 | 4.0 |
| Gradient, 1,000 swaps in progress | 2.2 | 7.7 |
| `dv01`, 250 averaged swaps (cannot be merged) | 36 | 25 |

The two 1,000-swap rows compare the engines directly, with Numba as today's. The rest use today's defaults:
NumPy for pricing and Numba for the gradient. Pricing twice that way is why averaged swaps are slower today.
Results agreed to 1e-13 or better wherever `dv01` or calibration was compared.

The reported merged-grid Numba gradient for 1,000 seasoned trades is about 3.5 times faster
than PyTorch. The averaged-swap row favors PyTorch, but the baseline runs two passes. Repeat
that comparison against fused Numba before drawing a conclusion about the engine itself.

Measure single trades, batched books, repeated calibration and Excel separately. The prototype
used roughly 60 reprices per solve. Include the cost of importing an optional dependency and
test thread contention with the host. Four threads beat fourteen in this experiment. Leave
process-wide thread settings to the application.

### 6.5 Loading PyTorch in the background

The prototype observed about 960 modules loaded by PyTorch. Import can start early while the
user is doing something else. Python shares the module between threads, so
code that needs PyTorch sooner waits for the import already running.

```python
# finance/pricing/engines/torch/__init__.py   (does not import torch itself)
import threading


def _load():
    try:
        import torch
    except (ImportError, OSError):  # OSError: a PyTorch DLL is missing or broken on Windows
        pass  # an explicit engine request retries the import and reports the error


def preload():
    """Start loading PyTorch in the background."""
    threading.Thread(target=_load, name="torch-preload", daemon=True).start()
```

`engines/torch/program.py` imports PyTorch at the top as usual, and is only loaded when the engine is
requested.

**Preloading is an application opt-in.** Test it in the Excel host before enabling it at startup.
A notebook can request it in its first cell. Otherwise every script that imports the library would load PyTorch, even one
that only works with dates. If nobody calls it, the first risk call takes the full import time.

| | First price ready, after library import | Wait at first risk call |
|---|---:|---:|
| Load on first use | 0.19 s | 1.4 s |
| Load in background | 0.43 s | 0.01 s |

This test left 2 seconds between the library loading and the first risk call. The first price is slower
because the two compete for time.

Requesting risk mid-load, calling `preload()` twice, a missing PyTorch install and exiting mid-load all
behaved correctly in plain Python. So did a simulated broken install that raises `OSError`. It has not
been tested inside Excel.

### 6.6 A second authoring path with Numba and forward-mode AD

**Proposed experiment.** Can a team member write the caplet in §6.1 once, get price and risk,
and keep the current Numba execution path? The useful distinction is where differentiation starts.
PyTorch can follow the calculation through tensor-valued market queries. In this approach, the
toolkit resolves the market inputs and differentiates a small numerical formula locally.

#### What the author writes

The following is proposed Python syntax. The author supplies the pricing formula and identifies
its inputs. The toolkit supplies a tested Bachelier primitive with the same calling convention
for ordinary numbers and numbers carrying derivatives.

```python
from quant_toolkit.common.math.autodiff import differentiable
from quant_toolkit.finance.pricing.formulas import bachelier_call


@differentiable
def caplet(forward, strike, expiry, vol, discount, accrual, notional):
    unit = bachelier_call(forward, strike, expiry, vol)
    return notional * accrual * discount * unit


@differentiable
def payer_swaption(forward, strike, expiry, vol, annuity):
    return annuity * bachelier_call(forward, strike, expiry, vol)
```

Both functions use normal volatility. The swaption annuity includes notional. Decorated functions
must compose, so a library author can also write `bachelier_call` as a formula built from arithmetic,
`sqrt`, `normal_cdf` and `normal_pdf`. The primitive owns the expiry and zero-volatility limits.

```python
args = (0.045, 0.04, 2.0, 0.01, 0.95, 0.25, 1_000_000.0)
pv = caplet(*args)
pv, partials = caplet.value_and_grad(*args, wrt=("forward", "vol", "discount"))
```

`partials.forward` is the derivative with respect to the forward holding the other inputs fixed.
The named result is convenient in a notebook. A compiled batch calls a positional kernel directly
and writes values and partials into preallocated arrays.

#### Tangents and cost

Forward mode **is** tangent mode. A dual number carries a value and the directional derivative
of that value. A single tangent computes one directional derivative. A fixed-width tuple of
tangents propagates several directions in the same traversal.

| Operation | Value | Tangent |
|---|---|---|
| Addition | `x + y` | `dx + dy` |
| Multiplication | `x * y` | `y * dx + x * dy` |
| Exponential | `exp(x)` | `exp(x) * dx` |
| Normal CDF | `Φ(x)` | `φ(x) * dx` |

For the caplet, seed the forward with `(1, 0, 0)`, volatility with `(0, 1, 0)` and discount
with `(0, 0, 1)`. Strike, expiry, accrual and notional stay constant for this request.
The output carries the three local partials in that order. A PV-only call uses ordinary floats.

One traversal still does arithmetic for each tangent. Compare three scalar passes with a
width-three pass. Start with scalar tangents, then specialize small fixed widths if the benchmark
justifies it. Avoid a heap-allocated array per intermediate and a tangent per market pillar.

#### Ownership and compilation

| Location | Responsibility |
|---|---|
| `common/math/autodiff/` | Dual arithmetic, elementary functions, tangent seeding, the decorator and a Python reference path |
| `common/math/autodiff/numba/` | Optional native representations, overloads for supported primitives and compiled value and tangent kernels |
| `finance/pricing/formulas/` | Financial formulas, units, limiting cases and conventions at kinks |
| Finance pricers and engines | Bind market inputs, batch trades, propagate local partials to market risk and package results |

Resolve argument names, nested functions and seed order during preparation. Cache compiled
specializations by formula, argument types and tangent configuration. A new book size or changed
market value should reuse the same specialization. Keep Python objects, decorators and dispatch
outside the per-trade loop. Compare native tuples with a dedicated Numba value type before
committing to either representation. Start without AST rewriting or a runtime tape.

Numba compiles the arithmetic. We own the derivative rules. An unsupported operation must fail
clearly during preparation. Test that a nested call cannot silently coerce a dual to a float.
Numba is a required dependency of finance. The common distribution should remain usable on its own.

#### From local partials to market risk

For the caplet, let `F` be the forward, `σ` the normal volatility, `D` the discount factor
and `z` the owned curve parameters. The toolkit assembles

```text
dPV/dz = ∂PV/∂F · dF/dz + ∂PV/∂σ · dσ/dz + ∂PV/∂D · dD/dz
```

The decorator cannot infer how a float depends on a market. Each market query must supply
its value and a way to propagate the corresponding partial. Reuse the leg adjoints for forwards
and annuities, `log_df_affine` for compatible discount curves and the surface's parameter
sensitivities for volatility. For example, `dD/dz = D * d(log D)/dz`. Accumulate shared
curve contributions in the same `ParamLayout` columns, retaining the index and funding split.
Hold volatility fixed for sticky-strike curve risk when the quoted volatility is independent
of the forward. Include any forward dependence exactly once under other conventions.

This mapping belongs above the cashflow engine in §2. A product can expose its assembled curve
gradient through `Program.pillar_gradient`. If adding a floorlet requires the author to write
this chain rule again, the pilot has missed its main goal.

#### How to decide

1. Verify the arithmetic on a fixed coupon, then an FRA. For
   `PV = 1_000_000 * 0.25 * rate * discount` at 5% and 0.95, expect PV 11,875,
   rate derivative 237,500 and discount derivative 12,500.
2. Run the caplet and independent floorlet exercise from §6.1 on both paths. Add a European
   swaption to test reuse of the existing leg adjoints. Compare local partials with analytic
   values and assembled curve and volatility risk with independent whole-product bumps.
3. Compare hand-written Numba, decorated Numba and PyTorch on 1, 100, 1,000 and 10,000 trades.
   Include NumPy as a price reference. Separate cold compilation, warm PV, warm PV plus risk,
   allocations and peak memory. Time the complete market-to-risk calculation as well as the formula.
4. Record how much engine-specific code a second author had to write and how easily a reviewer
   could diagnose a bad result. Choose by workload and maintenance cost. No performance result
   for decorated Numba is claimed here.

Defer second-order duals. Local second derivatives alone omit the curvature of the market inputs.
Use the gamma conventions in §5 when comparing any later implementation.

### 6.7 A later option for C++

This is not planned. It becomes interesting if we want to distribute the library, or if performance matters
enough to own the adjoint or AAD math ourselves.

- **Cashflow support.** A C++ engine implements `DifferentiableEngine` (§2.1) and joins the list
  of registered cashflow engines. Whole-product formulas outside that contract need separate support.
- **Use independent references.** Compare C++ with known prices, whole-product bumps and PyTorch.
- **The adjoint is not a blank page.** The Numba kernel is a working version to port, so keep it easy to
  find if Numba is eventually retired.
- **Distribution may be the stronger reason.** Users of the covered products would need neither PyTorch nor
  Numba. We would need to publish a compiled build per platform; today `_core` is built by a separate script
  and is not part of the package build.
- **Measure before assuming a speedup.** Numba already compiles to machine code, so plain swaps may gain
  little. Merging days gained far more than a change of language is likely to.
- **It covers only what we port.** Other payoffs still need their original execution path.
