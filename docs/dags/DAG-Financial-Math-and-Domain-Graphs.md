# DAG implementation | Financial math and domain graphs

[Graph, Run and View](../../packages/common/src/quant_toolkit/common/graph.py) provide the shared executor. The [leg pricing graphs](../../packages/finance/src/quant_toolkit/finance/pricing/graphs/legs.py) use it today. Curve and schedule builders below are proposals.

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
| `graph.measure(fn, unit=..., axis=...)` | A requestable output on a finance `PricingGraph` with a unit and leading result axis |

The first two belong in common. The third belongs in finance. A public measure can also be a prerequisite of another measure. Internal computations stay out of the request catalog.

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

Users request measures together through the existing pricing API. Compiled programs reuse their geometry across calls.

```python
from quant_toolkit.finance.instruments.priceable import compile_instruments

program = compile_instruments(swaps)
names = ["pv", "leg_pvs", "annuity", "pv01", "par_coupon"]
result = program.price(market, names)
columns = result.as_dict(names)
```

### Adding a measure

Write an ordinary batch function in [calculators/legs.py](../../packages/finance/src/quant_toolkit/finance/pricing/calculators/legs.py). Its required parameter names identify its inputs. For example, this optional measure gives the parallel coupon move in basis points that would bring a fixed-balance position to par.

```python
def bp_to_par(pv, pv01):
    return np.divide(-pv, pv01, out=np.full_like(pv, np.nan), where=pv01 != 0)
```

Register it in [build_leg_graph](../../packages/finance/src/quant_toolkit/finance/pricing/graphs/legs.py) before freezing with `graph.measure(legs.bp_to_par, unit="bp")`. Both providers then offer the measure through `program.price`. The axis defaults to `"instrument"`. Use `graph.compute(fn)` for an internal calculation. Test the formula directly and check it against a reprice.

### Inspecting a run

```python
from quant_toolkit.common.graph import Run
from quant_toolkit.finance.pricing.graphs import LEG_GRAPH

run = Run(LEG_GRAPH, {"program": program, "market": market, "backend": None})
first = run.get("pv", "annuity")
assert run.pending("pv01") == ("pv01",)
second = run.get("pv01")
```

The same run shares the kernel result and coupon aggregate. Each `price` call gets fresh market results. For a combined Numba risk request, the adjoint graph takes PV from the gradient pass. An explicit NumPy price keeps its own forward pass.

Use the adjoint graph to inspect how a risk request extends that calculation.

```python
from quant_toolkit.finance.pricing.graphs import ADJOINT_LEG_GRAPH

run = ADJOINT_LEG_GRAPH.run(program, market, profile=True)
first = run.get("dv01", "zero_ladder")
gamma = run.get("gamma_1bp", "gamma_ladder")
passes = [(event.run_id, event.key) for event in run.events if event.key == "adjoint"]
```

For one reporting curve and a native gradient, `passes` contains the base valuation
and two market forks. The two gamma measures share one central difference.
Futures and swaptions use the same curve calculations with their own value and
gradient formulas. Changing the reporting template with `run.fork({"settings":
{"template": template}})` reuses the base gradient.

A fork with a new market reuses the coupon geometry and recomputes the kernel. Treat shared values as immutable. The market is still a single input, so a change to an unrelated curve also triggers repricing.

### 2B. Curves — infer the graph from the quote helpers

Build this graph from data. A developer should not have to write a decorated function for every named curve. Keep discount curves independent of the instruments that produced them.

1. Read the target from the [helper](https://github.com/rudetastic13/quant-toolkit/blob/8b780ee/packages/finance/src/quant_toolkit/finance/pricing/calibration/instruments.py). Derive the keys needed to price its quote from the resolved legs and helper-specific inputs. Include both sides of a spread.
2. Resolve funding aliases against the configured market. Never infer the standard funding provider from input order. Ask for an override only when the target or provider remains ambiguous.
3. Group quotes by target. Resolve self-funding aliases before dropping trial-curve self-dependencies. Treat externally supplied curves as inputs.
4. Collapse mutually dependent targets into one configured joint solve. If no joint solver is available, report the dependency path. Keep numerical iterations inside the solver.
5. Register one solve node per group, keyed by its sorted tuple of target names. Publish the solved curves and diagnostics, with Jacobians available when needed.

The [current planner](../../packages/finance/src/quant_toolkit/finance/pricing/calibration/program.py) compiles the helpers and keeps their quotes as defaults. Each calibration uses a fresh run.

```python
program = compile_calibration(helpers, as_of=as_of)
print(program.explain())
fit = program.calibrate()
ftp = fit.market["USD.XXX-FTP.1D"]
```

Bind quotes separately to reuse the compiled program. Each target's quote vector is its own graph input, so a fork solves only the groups downstream of the quotes that moved.

```python
base = program.bind(quotes)                                   # omitted targets keep their compiled quotes
market = base.market                                          # solve before forking to share the fits
shocked = base.fork({"USD.XXX-FTP.1D": bumped_ftp_quotes})    # vectors in ascending pillar order
assert shocked.pending() == (("USD.XXX-FTP.1D",),)
ftp_up = shocked["USD.XXX-FTP.1D"]
```

`bind` and `fork` take the same mapping from target to quotes. The graph also holds a starting point for each group. A fork sets it to the parent's fit for the groups it invalidates, which shortens the solve without adding work elsewhere. See [moving quotes](../pricing_architecture.md#moving-quotes-without-recompiling) for units and failure behavior.

For the repository's SOFR → UST-OTR → FTP fixture, shuffling helpers preserves the solution and an FTP-only shock reuses SOFR and UST-OTR. The [tests](../../packages/finance/src/quant_toolkit/finance/tests/unit/pricing/calibration/test_calibration_run.py) compare forks against fresh solves. Keep risk-template binding separate so a supplied discount curve can support quote-risk reporting without a calibration graph.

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
