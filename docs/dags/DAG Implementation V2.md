# DAG Implementation V2

**Quant Toolkit · Engineering specification · December 12, 2026**

**Status** — Proposed revision of *Generic DAG engine implementation write-up*. The baseline is [quant-toolkit at 222a9b2](https://github.com/rudetastic13/quant-toolkit/tree/222a9b2). The examples and acceptance tests below define the intended behavior. The working branch implements the common engine and [inferred registration](DAG-Financial-Math-and-Domain-Graphs.md). See section 9 for verification and outstanding client work.

## 1. Decisions for implementation

Build a standard-library execution engine in `quant_toolkit.common`. Keep topology in `Dag`, attach computations in `Graph`, and store values in `Run`. A scenario starts with a fork of an existing run. Creating a fork invalidates affected cached results. Asking for a result triggers computation.

| Question | V2 decision | Reason |
|---|---|---|
| Node signature | Ordinary named parameters with `@graph.compute`, or one restricted `View` with `@graph.node` | Named reads remain auditable, including reads in bumped scenarios. |
| Logging | Opt in with `profile=True` | Short numerical kernels should pay no clock or log allocation costs by default. |
| Freezing | Explicit `graph.freeze()`, automatic on first `Run` | Registration can span modules. Execution requires a stable topology. |
| Module layout | Put `graph.py` beside `dag.py` | Existing imports and structural uses of `Dag` remain intact. |

**PR 2 must preserve one invariant.** Every input capable of changing a cached result must be reachable through declared dependencies. This includes values read in a child scenario created inside a node. An unrestricted child run would break that guarantee.

Keep the first two PRs additive. Pricing, calibration, schedules and Excel remain clients. They decide how to group arrays, select backends and interpret financial settings.

## 2. The public interface

| Object | Owns | Lifetime |
|---|---|---|
| `Dag[K]` | Keys, edges, structural queries and ordering | A dependency structure |
| `Graph[K]` | Input declarations, node functions, comparators and cached plans | One stable combination of topology and providers |
| `Plan[K]` | Requested target set, required input keys and ordered computation steps | Reusable across runs of its graph |
| `Run[K]` | Bound inputs and successfully computed results | One evaluation, extendable by later requests |
| `View[K]` | The direct dependencies a specific node may read or evaluate | One node invocation and its restricted forks |

Use Python 3.12 generic syntax with hashable keys. Support strings, tuples and mixed hashable types without sorting keys against each other. Keep NumPy and financial types out of the common package.

```python
from quant_toolkit.common.graph import Graph, Run

graph = Graph()
graph.input("rate")
graph.input("notional")

@graph.node("coupon", "rate", "notional")
def coupon(v):
    return v["rate"] * v["notional"]

graph.freeze()
base = Run(graph, {"rate": 0.04, "notional": 100.0})
assert base.get("coupon") == {"coupon": 4.0}
bumped = base.fork({"rate": 0.05})
assert bumped["coupon"] == 5.0
assert base["coupon"] == 4.0
```

A node should normally compute a whole batch. For a portfolio, let the node invoke a kernel over the flattened book or one compatible group. Keep individual cashflows and arithmetic operations inside the numerical kernels.

## 3. PR 1 — downstream queries on Dag

Extend [common/dag.py](https://github.com/rudetastic13/quant-toolkit/blob/222a9b2/packages/common/src/quant_toolkit/common/dag.py) without changing the existing signatures or empty-request behavior.

| Call | Result | No arguments |
|---|---|---|
| `closure(*targets)` | Targets plus all prerequisites | All declared nodes |
| `plan(*targets)` | Prerequisites before consumers | Entire graph |
| `layers(*targets)` | Ordered groups with no within-group dependencies | Entire graph |
| `dependents(*nodes)` | Seeds plus all downstream consumers, as a frozenset | Empty frozenset |
| `leaves(*targets)` | Members of the closure with no direct prerequisites, as a frozenset | All structural leaves |

Build reverse edges lazily. Invalidate the reverse index after every successful addition or overwrite. Overwriting a node must remove its old reverse paths. Preserve forward declarations and use `DagError` for unknown queried keys. Use iterative traversal with a visited set so a downstream query cannot loop indefinitely. Cycle reporting remains the responsibility of planning.

For every pair of declared nodes in a complete graph, test the following equivalence before and after overwriting an edge.

```python
assert (a in dag.closure(b)) == (b in dag.dependents(a))
```

A structural leaf can be a zero-argument computation. Only the graph's explicit input declarations determine what the caller must bind.

## 4. PR 2 — registration, validation and planning

### Registration lifecycle

1. Declare inputs with `graph.input(key, same=None)` and computations with `@graph.compute` or `@graph.node(key, *needs)`. Permit forward references. Reject duplicate keys across both categories.
2. `graph.check()` validates every node, including disconnected components. It executes no user functions and leaves registration open.
3. `graph.freeze()` validates and closes registration. Repeated calls are harmless. Failed validation leaves the graph editable.
4. The first `Run` freezes an unfrozen graph. Subsequent registrations raise `DagError`. Import all client registration modules before creating a run.
5. Expose structural queries through forwarding methods or a read-only facade. Returning a mutable `Dag` from a getter would still allow `graph.dag.add(...)` to bypass these rules.

A graph shared across books is safe when the books use the same keys, edges and providers. A portfolio with a different set of named curve inputs may require its own graph instance. Never capture a particular market or portfolio in a shared node closure.

### Planning contract

`Graph.plan(*targets)` returns a frozen `Plan` with `targets` and `inputs` as frozensets and `steps` as a tuple of computed keys. Preserve the deterministic order supplied by the underlying DAG. Cache by target set and clear the cache on successful registration before freeze.

| Case | Required behavior |
|---|---|
| `graph.plan()` | Empty plan. Never forward this call to the all-node behavior of `Dag.plan()`. |
| `run.get()` | Empty dictionary, no calls or input checks |
| Input requested directly | Return its bound value with no calculation |
| Reversed target order | Same cached plan. Build the response dictionary in the caller's order. |
| Repeated target | One computation and one dictionary entry in first-occurrence order |
| Unknown target or undeclared prerequisite | Raise `DagError` |
| Missing required input | Raise `MissingInput` before the first computation in that request |
| Zero-need computation | Include it in steps and execute it once on demand |

Keep plan ordering separate from presentation. An Excel adapter that needs two identical output columns can expand duplicates after evaluating the unique keys.

## 5. Run semantics and scenario reuse

### Evaluating a request

Validate all supplied bindings against the graph's inputs. Allow unused inputs to remain unbound. On `get(*targets)`, resolve the plan, preflight its required inputs, then run uncached steps in order. `run[key]` is the scalar convenience form.

Use membership to check the cache. Zero, `False` and `None` are all valid results. Cache a value only after the node returns successfully. On failure, preserve successful prerequisites, annotate the original exception with the failing key and propagate it. A later request retries the failed node.

The precise guarantee is **at most one successful computation per node per run**. A failed attempt can be retried. A child run may evaluate the same node with different inputs.

### Forking a run

`run.fork(changes)` accepts only declared input keys. A child may bind an input that its parent left unbound. Treat that binding as a change even when its value is `None`.

```python
# Conceptual algorithm after validating the changes
changed = {
    k for k, new in changes.items()
    if k not in bindings or not same[k](bindings[k], new)
}
invalid = dag.dependents(*changed)
child_cache = {k: v for k, v in cache.items() if k not in invalid}
```

Copy the binding and cache dictionaries by reference to their values. Keep the original binding when the comparator reports equivalence. Do not deep-copy arrays or retain the parent run solely to resolve cache misses. A child inherits the parent's completed values at fork time. Later computations in either run stay local to that run.

A fork performs no pricing. On the next request, evaluate only the requested steps absent from the child's cache. This includes previously unrequested prerequisites. Invalidated branches outside the request stay unevaluated.

With a warm reverse index, account for the cost of input comparison, traversing affected edges and scanning the parent's cached keys. Sharing a large array is cheap. Comparing a large parameter vector element by element may dominate a small fork.

### Input equivalence and mutability

Default to identity. Allow a supplied `same(old, new)` that returns a single boolean. It must guarantee interchangeable results for every consumer of that input. Clients may choose exact array equality when shape, units, dtype and metadata have compatible semantics. Avoid numerical tolerances that could swallow a deliberate risk bump.

All inputs and results must remain immutable while any run shares them. This applies to nested arrays, calendars, fixing histories and volatility resolvers. An in-place update destroys the old state even if a subsequent comparison checks every element.

The [swaption tests](https://github.com/rudetastic13/quant-toolkit/blob/222a9b2/packages/finance/src/quant_toolkit/finance/tests/unit/pricing/test_futures_swaptions.py) rebind cubes within a market. A graph client should bind an independent cube snapshot or immutable parameter block before reuse. Reusing the same mutable resolver as the only input can leave the base and scenario caches inconsistent.

## 6. Nested forks must preserve declared dependencies

A public run can evaluate any valid target. A node receives a narrower interface. If `v.fork()` returns an unrestricted run, the function can read values that the graph cannot see. For example, gamma might declare only a curve, then read DV01 from two bumped runs. If volatility changes DV01, the graph has no path from volatility to gamma and may return a stale answer.

**V2 rule.** A fork created through a view returns another restricted view with the same owner and direct read permissions. Check permissions before planning or serving a cache hit.

| Operation inside a node | Allowed in V2 |
|---|---|
| Read a directly declared prerequisite | Yes, on the base or a restricted child |
| Read an undeclared key, even if cached | No. Raise `UndeclaredRead` with owner and attempted key. |
| Rebind a directly declared graph input | Yes |
| Rebind a computed node or an undeclared input | No. Reject before evaluating the child. |
| Evaluate the owner or a downstream consumer | No. The direct dependency rule prevents recursion. |
| Fork a restricted child again | Yes, with the same restrictions |

When a permitted dependency runs in a child, that dependency receives its own view of its own declared needs. The caller never receives the unrestricted child run.

### Regression fixture

Use a small synthetic gradient whose derivative depends on volatility. The expected result changes under a vol-only shock. This test exercises dependency tracking independently of market conventions.

```python
from math import isclose
from quant_toolkit.common.graph import Graph, Run

g = Graph()
for key in ("rate", "vol", "step"):
    g.input(key)

@g.node("gradient", "rate", "vol")
def gradient(v):
    return 2.0 * v["rate"] * v["vol"]

@g.node("gamma", "rate", "step", "gradient")
def gamma(v):
    r, h = v["rate"], v["step"]
    up = v.fork({"rate": r + h})
    down = v.fork({"rate": r - h})
    return (up["gradient"] - down["gradient"]) / (2.0 * h)

base = Run(g, {"rate": 0.04, "vol": 0.20, "step": 1e-5})
assert isclose(base["gamma"], 0.40)
shocked = base.fork({"vol": 0.30})
assert isclose(shocked["gamma"], 0.60)
assert isclose(base["gamma"], 0.40)
```

Remove `"gradient"` from gamma's declaration in a negative test. Reading it through either fork must fail, even if another request already populated a compatible cached value. Also test a direct attempt to read `"gamma"` from its own fork.

The simple rule eagerly evaluates the base gradient before the two bumped gradients. Accept that cost for V2. Consider separate invalidation-only dependencies only if measurements show material waste.

## 7. Diagnostics, errors and concurrency

Profiling defaults to off. Skip clock reads and event creation when disabled. With `profile=True`, share one event collector across the run family. Assign each run a unique ID within that family and record its parent ID. A compact event contains the run ID, node key, elapsed seconds and success or failure.

Measure inclusive wall time and append events in completion order. An outer gamma event includes time spent evaluating its child scenarios. Summing all events will double-count nested work. Read the family history through `run.events`. Use a separate timer for end-to-end latency. Cache hits do not create computation events.

Keep `Run` single-threaded. Parallel forks, concurrent plan-cache writes and thread-safe tracing are outside the initial guarantee. `run.pending(*targets)` returns uncached plan steps without running functions. It cannot predict arbitrary nested forks before the owner executes.

| Failure | Required behavior |
|---|---|
| Unknown graph key, invalid binding, duplicate registration or frozen registration | `DagError` |
| Dependency cycle | Existing `CycleError` with a named cycle |
| Unbound input required by a request | `MissingInput`, a `DagError` subclass |
| Undeclared read, including through a restricted fork | `UndeclaredRead`, a `DagError` subclass |
| Client function fails | Preserve the exception type and traceback. Add node context and leave the failed result uncached. |

## 8. Applying the engine to Quant Toolkit

### Derive scenario sensitivity from the graph

Use explicit leaves for contract data, calendars, dates, curve components, fixings, volatility and settlement status. A node inherits the dependencies of its prerequisites. The client decides whether an input is a whole batch, one curve or one parameter block. Overly broad inputs lose reuse. Excessively fine inputs increase Python overhead.

| Changed input | Expected invalidation | Expected reuse |
|---|---|---|
| Volatility cube only | Implied vol, option kernel, monetary greeks and affected option risk | Underlying swap primal and curve adjoint |
| Discount-only curve | Discount factors, PV and downstream sensitivities | Independent projected rates and fixed accrued interest |
| Accrual cutoff only | Active periods, elapsed fractions, accrued amounts | Contract schedule and reference periods |
| Actual coupon posting | Outstanding coupon balance and accrued-unpaid total | Current-period interest |
| Holiday calendar revision | Affected date grids and their consumers | Civil-date tables and unrelated calendars |

Represent shared components of composite curves explicitly. A curve serving both projection and discounting must invalidate both branches. A market-independent fixed Treasury accrual request should run without a pricing kernel or yield curve.

### Provider selection stays in the pricing client

The [leg pricing program](https://github.com/rudetastic13/quant-toolkit/blob/222a9b2/packages/finance/src/quant_toolkit/finance/pricing/pricers/base.py) already reuses the Numba adjoint's primal. Preserve that behavior when choosing a graph for a request.

- For PV only, select the requested pricing kernel.
- For PV and curve risk with a compatible Numba backend, select a value-and-gradient pass and extract both outputs.
- When pricing and risk require different backends, preserve their semantics even if two passes are needed.

Choose the provider variant before constructing a run. A run can extend to other targets already supported by that graph. If a later request requires a different graph, create a new run. Avoid sharing cached values across variants until the client can establish provider equivalence.

The [Excel book adapter](https://github.com/rudetastic13/quant-toolkit/blob/222a9b2/apps/excel/src/quant_toolkit/xl/core/book.py) should submit all requested measures together. Resolve providers once and format columns afterward. In joint calibration, keep iterative or mutually dependent solves inside a solver node. The graph orders the solver's inputs and outputs while the solver owns convergence.

### Swaption parity and performance evidence

The original draft reports the following results for its swaption fixture. They are useful replication targets. The draft patch and its benchmark harness were unavailable for independent verification.

| Request | Existing path reported in V1 | Graph path reported in V1 |
|---|---|---|
| PV and DV01 | 1 adjoint, 2 reprices, 3 vol lookups, 1 vol parameter gradient | 1 adjoint and 1 vol lookup |
| PV, DV01 and curve gamma | 3 adjoints, 4 reprices, 7 vol lookups, 3 vol parameter gradients | 3 adjoints and 3 vol lookups |
| Vol-only fork after base valuation | Fresh valuation | 1 vol lookup, no underlying rates pass. The option kernel still runs. |

Record the backend, surface type, number of bumped curves, template settings and exact measure names when reproducing these counts. Distinguish forward option `gamma` from `gamma_1bp` and `gamma_ladder`. The [swaption program](https://github.com/rudetastic13/quant-toolkit/blob/222a9b2/packages/finance/src/quant_toolkit/finance/pricing/pricers/swaption.py) holds implied volatility fixed in its local curve derivative. The [parallel gamma routine](https://github.com/rudetastic13/quant-toolkit/blob/222a9b2/packages/finance/src/quant_toolkit/finance/pricing/pricers/protocol.py) evaluates gradients in bumped markets, where the smile may be sampled at different forwards. Test frozen instrument volatility and reinterpolated volatility separately on a forward-dependent smile.

V1 reports about 0.6 µs per node on first evaluation, 1.9 µs per repeated get and 6.8 µs per fork on a 20-node chain. Rebenchmark V2 with profiling off and on. Include a wide graph with many unaffected cached values, an unchanged fork, an expensive comparator and a nested gamma request. Report fork creation separately from the first request in the child.

## 9. Merge checklist

### PR 1 · Structural queries

- [x] Existing `Dag` tests pass without modification.
- [x] Forward declarations work after completion. Unknown queried keys fail clearly.
- [x] Downstream and upstream reachability agree for every pair of nodes.
- [x] A cached reverse index reflects both added and removed edges after overwrite.
- [x] Empty downstream queries, empty leaf queries and deep chains have explicit tests.

### PR 2 · Graph and Run

- [x] Export `Graph`, `Run`, `Plan`, `View`, `MissingInput` and `UndeclaredRead` from `common/graph.py`.
- [x] Check and freeze have distinct behavior. No public topology handle bypasses freezing.
- [x] Empty requests execute nothing. Reordered requests reuse a plan and preserve response order.
- [x] Missing required inputs fail before any step. Zero-need functions and cached falsy results work.
- [x] Failed nodes retry. Successful predecessors remain cached. A child failure leaves the parent usable.
- [x] Empty, unchanged, newly bound, chained and sibling forks behave correctly. Large immutable results retain identity.
- [x] Nested forks enforce direct dependencies, reject self-evaluation and pass the vol-sensitive gamma fixture.
- [x] Profiling is off by default. Enabled logs distinguish parent and child calls and include failures.
- [x] Run the common unit suite, doctests, lint and formatting checks. Record the exact commit and commands with the results.

### Working tree verification

Base commit `8b780eebf62fbeb2e62a2381fa405deffbcfb701` plus the local DAG and graph changes, Python 3.12.16. The common unit suite passed (231 tests, 743 subtests, 3 deselected). Both module doctests, common lint and formatting for the four DAG files passed.

```bash
common=packages/common/src/quant_toolkit/common
python -m pytest --no-cov -q -m unit "$common/tests"
python -m doctest "$common/dag.py" "$common/graph.py"
ruff check "$common"
ruff format --check "$common"/{dag,graph}.py "$common"/tests/common/test_{dag,graph}.py
```

### Follow-up integration evidence

- [ ] Verify pricing parity and call counts for the three swaption requests under specified conventions.
- [ ] Demonstrate fixed Treasury accrual without curves, then change only the date or the cash posting.
- [ ] Verify that Excel PV plus leg PV shares one compatible valuation pass.
- [ ] Document any benchmark regression before expanding the engine to more clients.

Defer graph merging, parallel execution, persistent numerical caches, alternative-provider optimization and automatic kernel fusion. Revisit each when a client demonstrates a concrete requirement.
