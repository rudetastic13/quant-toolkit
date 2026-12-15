# DAG implementation | Financial math and domain graphs

**Companion to DAG Implementation V2 · Proposed changes against [main at 8b780ee](https://github.com/rudetastic13/quant-toolkit/tree/8b780ee)**

The working branch implements [Graph, Run and View](../../packages/common/src/quant_toolkit/common/graph.py) and both common decorators. The finance-specific `PricingGraph`, `@pricing.measure` and domain builders remain proposals.

## Item 1 — Make financial calculations read like ordinary Python

Write a formula once and call it directly or through the graph. Declare external inputs explicitly so a misspelling cannot create a new input.

```python
from quant_toolkit.common.graph import Graph, Run

graph = Graph[str]()
graph.input("accrued_interest")
graph.input("unsettled_interest")

@graph.compute
def accrued_unpaid(accrued_interest, unsettled_interest):
    """Signed interest earned and still outstanding."""
    return accrued_interest + unsettled_interest

assert accrued_unpaid(120.0, 500.0) == 620.0
run = Run(graph, {"accrued_interest": 120.0, "unsettled_interest": 500.0})
assert run.pending("accrued_unpaid") == ("accrued_unpaid",)
assert run["accrued_unpaid"] == 620.0
assert run.pending("accrued_unpaid") == ()
assert run.fork({"unsettled_interest": 0.0})["accrued_unpaid"] == 120.0
```

The function name supplies the output key. Required parameter names supply the ordered dependencies. The decorator registers an adapter and returns the original callable unchanged. Keep array operations inside the function. Each call handles a batch.

### Three ways to register a calculation

| API | When to use it |
|---|---|
| `@graph.compute` | An ordinary function with named inputs, including a function defined outside finance |
| `@graph.node(key, *needs)` | Tuple keys, generated graph structure, explicit names or scenario forks |
| `@pricing.measure(...)` | A public output with a description, unit and result shape, discoverable in Python and Excel |

The first two belong in common. The third belongs in finance. A public measure can also be a prerequisite of another measure. Only public measures appear in the worksheet catalog.

### Registration contract

- Inspect the signature once at registration. Capture dependency keys and the call convention in the adapter. Execute through the same restricted view as explicit nodes.
- Start with required positional-or-keyword and keyword-only parameters. Reject defaults, positional-only parameters, variadic arguments and bound-method-style `self` or `cls` signatures with a clear registration error. Represent a scenario-dependent setting as an input.
- Keep annotations for documentation and type checking. Never resolve dependencies by type. Distinct rates and discount factors may all be NumPy arrays.
- Validate missing dependencies, duplicates and cycles before executing. A typo must fail validation rather than silently creating a new market input.
- Support `graph.compute(existing_function)` as well as decorator syntax. The functional form lets a builder install shared calculations on several graph instances without global registration.
- Keep profiling optional. Expose `run.pending(*targets)` as a diagnostic for uncached steps in the current plan. Child scenarios created inside a function become visible only during execution.

### Preserve explicit control for scenarios

```python
@graph.node("gradient_slope", "curve", "step", "gradient")
def gradient_slope(v):
    curve, h = v["curve"], v["step"]
    up = v.fork({"curve": bump_curve(curve, h)})
    down = v.fork({"curve": bump_curve(curve, -h)})
    return (up["gradient"] - down["gradient"]) / (2 * h)
```

Here `bump_curve` is a client-supplied pure function and the result is a derivative per unit shift. Scaling into a reported gamma belongs in the finance layer. Both forks retain the owner's read restrictions. Removing `gradient` from the declaration must fail even if it was already cached. This keeps downstream invalidation correct when another input to the gradient changes.

**Acceptance tests**

- [x] The decorated function remains directly callable with its original signature and docstring.
- [x] Inferred and explicit registrations give the same plan and values. Keyword-only arguments arrive by name.
- [x] Registration errors identify the function and offending argument. Renaming an input without updating its dependencies fails validation.
- [x] No signature inspection takes place during evaluation. A repeated request does no new numerical work.

## Item 2 — Construct graphs for each finance domain

Use one executor. Each builder decides how to derive keys and dependencies, which outputs to expose and when the structure is reusable.

| Builder | What determines the graph | Rebuild when |
|---|---|---|
| Pricing | Program type, available measures and compatible backend providers | The pricing method, provider or available dependency structure changes |
| Curve calibration | Resolved helpers, funding aliases, external curves and solve groups | The target set, ownership, dependencies or instrument topology changes |
| Schedule and instrument compilation | Contract features, schedule conventions and requested artifacts | The required operations or batch layout change |

A change in a bound value can invalidate a result without requiring a new graph. For example, a holiday revision changes dates. If it also changes observation counts, rebuild the affected offsets and prepared arrays before repricing.

### 2A. Pricing — explicit formulas and public measures

Start with the [leg program](https://github.com/rudetastic13/quant-toolkit/blob/8b780ee/packages/finance/src/quant_toolkit/finance/pricing/pricers/base.py). Extract the existing signed fixed-coupon aggregate into a pure helper that returns named arrays. Exclude principal exchanges. Keep the distinction between unsigned annuity and signed coupon PV01.

```python
pricing = PricingGraph()
pricing.input("program")
pricing.input("market")

@pricing.compute
def kernel(program, market):
    return program.reprice(market)

@pricing.compute
def fixed_coupons(program, kernel):
    return fixed_coupon_aggregates(program.inputs, kernel)

@pricing.measure(unit="currency", axis="instrument")
def pv(kernel):
    return kernel.instrument_pv

@pricing.measure(unit="currency", axis="instrument")
def annuity(fixed_coupons):
    return abs(fixed_coupons.signed_annuity)

@pricing.measure(unit="currency_per_bp", axis="instrument")
def pv01(fixed_coupons):
    return fixed_coupons.signed_annuity * 1e-4

pricing.freeze()
program = LegPricer().compile(swaps)
run = Run(pricing.graph, {"program": program, "market": market})
first = run.get("pv", "annuity")
second = run.get("pv01")
```

The first request runs the pricing kernel and aggregate once. The second only scales a cached array. This minimal example treats the market as one input. Split projections, discounting, fixings and volatility only where the backend can actually reuse the results.

For a compatible PV plus DV01 request, install a provider that extracts the primal from the adjoint result before freezing the graph. Preserve explicit backend choices. Keep the existing `Priceable` entry point and result adapters. Have Excel request all measures together and restore the caller's column order afterward.

### 2B. Curves — infer the graph from the quote helpers

Build this graph from data. A developer should not have to write a decorated function for every named curve. Keep discount curves independent of the instruments that produced them.

1. Read the target from the [helper](https://github.com/rudetastic13/quant-toolkit/blob/8b780ee/packages/finance/src/quant_toolkit/finance/pricing/calibration/instruments.py). Derive the keys needed to price its quote from the resolved legs and helper-specific inputs. Include both sides of a spread.
2. Resolve funding aliases against the configured market. Never infer the standard funding provider from input order. Ask for an override only when the target or provider remains ambiguous.
3. Group quotes by target. Resolve self-funding aliases before dropping trial-curve self-dependencies. Treat externally supplied curves as inputs.
4. Collapse mutually dependent targets into one configured joint solve. If no joint solver is available, report the dependency path. Keep numerical iterations inside the solver.
5. Register one solve node per group using explicit keys such as `("solve", group_id)`. Bind quote values separately. Publish the solved curves and diagnostics, with Jacobians available when needed.

```python
program = compile_calibration(helpers, as_of=as_of)
print(program.explain())
base = program.bind(quotes)
ftp = base["USD.XXX-FTP.1D"]
shocked = base.fork({("quotes", "USD.XXX-FTP.1D"): bumped_ftp_quotes})
ftp_up = shocked["USD.XXX-FTP.1D"]
```

For the repository's SOFR → UST-OTR → FTP fixture, shuffling helpers must preserve the solution. An FTP-only shock should reuse SOFR and UST-OTR. Compare every fork against a fresh solve. Keep risk-template binding separate so a supplied discount curve can support quote-risk reporting without a calibration graph.

### 2C. Schedules and instrument compilation — separate geometry from balances

The [composed leg design](../leg_design.md) assigns contractual balance rules to `Principal`.
Two legs sharing those terms can have different level-pay balances when their coupon rates differ.
Include rates and the relevant grid in the calculation's dependencies.

Keep product factories and basic date operations direct. Introduce a builder where the compiler has genuinely optional work. Group compatible legs and generate flattened arrays with offsets.

| Requested output | Required work | Work to skip |
|---|---|---|
| Payment dates | Contractual boundaries, selected payment anchor, adjustment and lag | Observation grid and rate projection |
| Fixed Treasury accrual | Unadjusted accrual grid, reference periods, coupon terms and cutoff | Discounting and overnight observation grid |
| Compounded floating leg | Accrual grid, observation dates, weights and fixing rules | Unrelated fixed-coupon reports |
| Floating level-pay balance path | Principal grid, reset mapping, recast rules, current balance and effective rates | Discounting unless the model explicitly uses it |

For a regular non-amortizing leg, the existing [payment schedule builder](https://github.com/rudetastic13/quant-toolkit/blob/8b780ee/packages/finance/src/quant_toolkit/finance/instruments/schedules/payment_schedule.py) may be sufficient. Do not introduce graph dispatch into each date operation.

For [floating level-pay amortization](https://github.com/rudetastic13/quant-toolkit/blob/8b780ee/packages/finance/src/quant_toolkit/finance/instruments/schedules/amortization.py), compile reset dates, recast masks and principal-to-coupon offsets once. At pricing time, share the projected rate array with one sequential balance kernel per compatible batch.

```python
@pricing.compute
def balance_path(amortization_plan, opening_balance, effective_rates):
    return level_pay_kernel(amortization_plan, opening_balance, effective_rates)
```

Return opening balances, interest, payments, principal and closing balances together. Let pricing, accrual and monthly NII consume this shared result. Keep the recurrence inside the numerical kernel. A discount-only shock should preserve the path for a projection-independent discount curve. A reset-rate shock should preserve realized history.

## Delivery sequence

1. **Common API.** Add inferred registration and parity tests on top of V2. Retain the explicit view interface.
2. **Pricing pilot.** Migrate PV, leg PVs, annuity, PV01 and par coupon. Assert one kernel call for a combined request, signed coupon sensitivity for both directions and unchanged output ordering.
3. **Curve builder.** Reproduce the FTP chain without repeating curve keys. Exercise missing aliases, externally supplied curves and cyclic dependencies.
4. **Schedule pilot.** Demonstrate payment-only pruning and fixed accrual without market data. Compare end-to-end compilation time and peak memory with the current builder before expanding coverage.
5. **Dynamic balances.** Add the floating level-pay kernel. Reconcile principal and closing balances through resets and maturity. Verify reuse across PV and NII.

Keep `RateGenerator` directly callable. Add a shared projection node only when multiple consumers would otherwise repeat that calculation. Introduce a domain-specific decorator only when it contributes metadata or validation that the generic registration API cannot express.
