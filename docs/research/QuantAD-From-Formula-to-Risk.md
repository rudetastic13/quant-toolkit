# QuantAD | From formula to portfolio risk

**Engineering design and repository review · 24 December 2026**  
QuantAD is a working name. Sections 1 and 4 contain tested Python. Sections 2 and 3 describe the intended API.

## Decision

Make it easy for a pricing quant to add one formula and request it anywhere the product’s other measures are available. Start by adding a decorator to the existing financial graph. Prototype array differentiation in a separate Python package, with NumExpr as an optional execution backend. Keep the current Numba implementation for swap legs and as a reference for pricing and risk.

Two findings drive that choice. The existing graph already resolves ordinary function arguments, so a new measure can be published in a few lines. In the synthetic portfolio test, four-thread NumExpr accelerated discounting from 6.24 to 3.38 ms, yet the full calculation took 7.28 ms against NumPy’s 6.45 ms. Optimize the complete request before investing in a native executor.

| Reader question | Where to start |
|---|---|
| Can I add a custom measure today? | Section 1, a working asset swap example |
| What should the quant write for an option? | Section 2, Bachelier and risk conventions |
| How do the graph, plan and workspace interact? | Sections 3–5, including a runnable derivative check |
| What should we build or reuse? | Sections 6–8, evidence and release criteria |
| What should change in the GitHub project? | Appendix A, source review, TorchQuant comparison and benchmark history |

## 1. Add a measure to the current graph

Suppose a quant wants the par asset swap spread in basis points. Start from the pricing relationship

$$
s = \frac{P_{\mathrm{reference}}-P_{\mathrm{bond}}}{A_{\mathrm{float}}}.
$$

For this simplified par package, both dirty prices are per unit face at the same settlement date. The reference price discounts the bond’s full remaining cash flows on the SOFR curve. The spread annuity gives PV per unit of decimal spread on the same face basis. Assume a par floating leg at settlement, a linear spread and matching upfront treatment. A one-point price difference divided by a five-year annuity gives 20 bp.

The following example runs against the repository revision in Appendix A with the common and finance packages installed. Only the small `publish` wrapper and example functions are new.

```python
from quant_toolkit.common.graph import Run
from quant_toolkit.finance.pricing.graphs import PricingGraph

graph = PricingGraph()
for name in ("reference_dirty", "bond_dirty", "float_annuity"):
    graph.input(name)

def publish(graph, *, unit, axis="instrument"):
    def register(fn):
        graph.measure(fn, unit=unit, axis=axis)
        return fn
    return register

@graph.compute
def price_gap(reference_dirty, bond_dirty):
    return reference_dirty - bond_dirty

@publish(graph, unit="decimal_rate")
def par_asw(price_gap, float_annuity):
    return price_gap / float_annuity

@publish(graph, unit="bp")
def par_asw_bp(par_asw):
    return 10_000 * par_asw

graph.freeze()
run = Run(graph, dict(reference_dirty=1.015, bond_dirty=1.005,
                      float_annuity=5.0))
assert abs(run["par_asw_bp"] - 20.0) < 1e-10
print(round(run["par_asw_bp"], 6))
```

The caller requests one output. The graph resolves `price_gap`, then `par_asw`, then `par_asw_bp`. The decorator returns the original function, so a quant can also unit-test `par_asw(0.01, 5.0)` directly.

**Scope of the test.** This uses a standalone graph with scalar inputs. Publishing the measure into the default portfolio API still requires attaching it to the appropriate product graph before that graph is frozen and exposing it to request validation. The formula assumes validated prices and a positive annuity.

**For calibration**, keep the quote in decimal units internally. One residual is $r=P_{\mathrm{reference}}-P_{\mathrm{bond}}-s_{\mathrm{market}}A_{\mathrm{float}}$. Its zero matches the spread equation. If fitting many quotes in least squares, divide by the annuity to give equal weight to equal spread errors. Different desk weights can then be applied explicitly.

Confirm the Bloomberg field, sign and benchmark before using the equation. A conventional swap-minus-Treasury-yield quote needs a different helper. Resolve the actual CUSIP for an on-the-run benchmark or use the specified par curve for a constant-maturity quote. A tenor label alone does not settle that choice.

## 2. Write the option formula once

Consider a European payer swaption under Bachelier. Let $F$ be the forward swap rate, $K$ the strike, $A$ the discounted fixed-leg annuity per unit notional, $N$ the notional, and $s=σ_N\sqrt{T}$ the normal standard deviation. For $s>0$,

$$
V=NA[(F-K)\Phi(d)+s\phi(d)],\qquad d=\frac{F-K}{s}.
$$

The quant should be able to translate this expression directly. The examples in sections 2–3 are proposed API sketches. Section 4 contains a runnable prototype.

```python
import quantad as qa

@qa.formula
def normal_call(forward, strike, std):
    x = forward - strike
    d = x / std
    return x * qa.norm_cdf(d) + std * qa.norm_pdf(d)

@qa.formula
def payer_pv(forward, strike, normal_vol, expiry, annuity, notional):
    std = normal_vol * qa.sqrt(expiry)
    return notional * annuity * normal_call(forward, strike, std)
```

Ordinary calls should accept numbers or arrays. Risk is a request at the call site. Nobody has to maintain a second implementation of the formula for Greeks.

```python
trade = dict(forward=0.04, strike=0.04, normal_vol=0.01,
             expiry=1.0, annuity=4.5, notional=1_000_000)

pv = payer_pv(**trade)
pv, greeks = payer_pv.value_and_grad(
    **trade, wrt=("forward", "normal_vol")
)
```

**A desk check.** For this at-the-money trade, $d=0$ and $\phi(0)=1/\sqrt{2\pi}$. The expected PV is **$17,952.40**. Holding the annuity fixed, a 1 bp forward increase has a first-order value of **$225.00**. A 1 bp increase in annualized normal volatility has a first-order value of **$179.52**. The proposed API returns derivatives per unit decimal input. Multiply by $10^{-4}$ for these quoted moves.

Forward delta alone does not give curve DV01. A curve bump can also move the annuity and, depending on the smile convention, the volatility. Make those dependencies explicit at the pricing layer.

For this initial sketch, require positive expiry and volatility. A production wrapper should reject negative values before evaluation, implement intrinsic value at zero standard deviation and document its derivative convention at the kink. Masking a divide by zero after evaluating both branches is unsafe. The normal CDF also needs a tested implementation outside the initial NumExpr subset.

### Two decorators with separate jobs

| Decorator | Owner | What it does |
|---|---|---|
| `@qa.formula` | Numerical package | Makes a pure numerical function callable with concrete or symbolic inputs. Supports composition, differentiation and inspection. |
| `@rates.measure(...)` | Pricing toolkit | Publishes a named output with product scope, units, reporting axis and bindings to financial inputs. |

Start with one decorator in the standalone package. Keep dependencies such as SOFR, settlement, coupon calendars and sticky-strike policy in the pricing toolkit. An existing decorated formula can be reused across products without registering anything globally.

```python
@rates.measure(product="swaption", name="pv", unit="currency", axis="instrument")
def swaption_pv(forward_rate, strike, normal_vol, expiry, annuity, notional):
    return payer_pv(forward_rate, strike, normal_vol, expiry, annuity, notional)
```

The toolkit resolves parameter names within a product scope and can supply explicit aliases when names differ. Reject missing, ambiguous or cyclic dependencies when registering the product. Resolve all requested measures together so related outputs can share one forward rate and annuity.

**A useful first integration.** Have the existing leg engine supply $F$ and $A$. Ask the formula for sensitivities to those two inputs. Reuse the leg engine's curve sensitivities to assemble the chain rule under fixed strike and volatility.

$$
\frac{dV}{dz_j}=V_F\frac{dF}{dz_j}+V_A\frac{dA}{dz_j}.
$$

If the selected volatility rule depends on the curve, include $V_σ\,dσ/dz_j$. Keep the existing swaption implementation as an independent reference until both PV and pillar sensitivities reconcile. First-order callbacks alone cannot supply exact second-order curve risk.

## 3. How a reusable plan should feel

One-off calls should work without a workspace. A user pricing many scenarios can request a plan and bring their own scratch space.

```python
plan = payer_pv.plan(
    wrt=("forward", "normal_vol"),
    reduction="sum",
)
print(plan.explain())

with qa.Workspace() as ws:
    for scenario in scenarios:
        pv, risk = plan(**scenario, workspace=ws)
        save(pv, risk)
        ws.reset()
```

**Derivative contract.** For a scalar output, return its gradient. For a vector, require a reduction or explicit output weights. A weighted reverse pass returns $J^T v$. All-ones weights give portfolio risk. A trade-by-pillar Jacobian is a separate request. Never silently sum trades when a user asks for trade risk.

**Execution contract.** Trace a pure formula with symbolic arguments. Arithmetic and supported functions add nodes. Ordinary Python branching on a symbolic value should fail with the function name and a suggested alternative. Capture immutable scalar literals. Bind market arrays on each execution. Cache by formula, requested outputs, active inputs, dtype and supported rank or broadcasting pattern. Validate lengths and indices at runtime. Keep mutable arrays out of the plan.

**Memory contract.** The plan can be shared. Each concurrent execution owns its workspace. Reset recycles scratch buffers. Returned results own their memory by default. Add borrowed views only if profiling warrants the lifetime complexity.

An explanation should show which expressions were shared, which intermediates were retained for backward, where NumExpr handed off to NumPy, and the estimated scratch bytes. Report measured timings separately. This gives a quant a way to investigate a slow calculation without reading executor code.

### How a request moves through the system

| Stage | Decision | Example |
|---|---|---|
| Financial graph | Which quantities and conventions does the requested measure require? | Obtain the forward and annuity from the same underlying leg valuation. |
| Expression graph | Which inputs are active for this risk request? | Treat strike as fixed and differentiate through forward and normal volatility. |
| Optimizer | Which operations and values can be shared? | Reuse a discounted payment across value and its rate derivative. |
| Execution plan | Which backend should run each group of operations? | Use NumExpr for eligible arithmetic and NumPy for indexed accumulation. |
| Workspace | Which buffers can be recycled safely? | Release a temporary after its last use in either pass. |

A plan is a list of operations and buffer requirements. Preparing it does not require generating native machine code. NumExpr already has a vectorized interpreter. The first prototype can rely on that interpreter and NumPy. LLVM only enters the discussion if runtime code generation later proves valuable.

**What changes between calls?** New market values reuse the plan. A change in portfolio length can reuse the expression structure if the operation signatures are unchanged, while the workspace grows and the toolkit revalidates its schedule and index mappings. Switching interpolation rules, changing a branch that alters the formula, or requesting new derivatives may require a different plan. A new input array must never silently reuse an old price.

**Performance policy.** Start with one level of parallelism. Compare NumExpr workers within one scenario against single-threaded evaluations across scenarios. Keep thread configuration outside the hot loop. If a native extension later runs a whole plan, validate Python inputs first, release the GIL explicitly around native work, and give each concurrent evaluation independent scratch space. Test repeated indices with thread-local accumulation before parallelizing scatter operations.

## 4. A runnable decorator experiment

This small example uses NumPy, SymPy and NumExpr. Install them in a scratch environment with `python -m pip install numpy sympy numexpr`. Save the block as a Python script and run it. It demonstrates a decorator for independent scalar formulas evaluated over arrays. SymPy builds symbolic partial derivatives once when the function is decorated.

```python
from functools import wraps
from inspect import signature

import numpy as np
import sympy as sp


def formula(fn):
    sig = signature(fn)
    symbols = [sp.Symbol(name, real=True) for name in sig.parameters]
    expr = fn(*symbols)
    outputs = (expr, *(expr.diff(s) for s in symbols))
    evaluate = sp.lambdify(symbols, outputs, modules="numexpr")

    @wraps(fn)
    def value_and_partials(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        return evaluate(*bound.arguments.values())

    return value_and_partials


@formula
def discounted(left, right, weight, time, amount):
    zero = left + weight * (right - left)
    return amount * sp.exp(-zero * time)


# Two trades, two payments each. Both trades use the middle pillar.
pillars = np.array([0.03, 0.04, 0.05])
i = np.array([0, 0, 1, 1])
j = i + 1
t = np.array([0.25, 0.75, 1.25, 1.75])
w = t - i  # pillar times are 0, 1 and 2 years
c = np.array([5., 105., 4., 104.])
starts = np.array([0, 2])

p, dl, dr, *_ = discounted(pillars[i], pillars[j], w, t, c)
trade_pv = np.add.reduceat(p, starts)
gradient = (np.bincount(i, weights=dl, minlength=pillars.size)
            + np.bincount(j, weights=dr, minlength=pillars.size))

# Independent check using direct interpolation and a central difference.
def total(z):
    rates = np.interp(t, [0., 1., 2.], z)
    return np.sum(c * np.exp(-t * rates))


h = 1e-5
fd = np.array([(total(pillars + h * e) - total(pillars - h * e)) / (2*h)
               for e in np.eye(pillars.size)])
np.testing.assert_allclose(trade_pv.sum(), total(pillars))
np.testing.assert_allclose(gradient, fd, rtol=1e-8, atol=1e-8)
print("PV by trade", trade_pv)
print("Portfolio zero-pillar gradient", gradient)
```

Expected trade PVs are 107.04755631 and 99.49760138. The portfolio gradient is approximately (−20.071417, −103.161204, −126.797556). The middle pillar collects contributions from both trades. Missing one of them can leave the prices correct and the risk wrong.

**What the prototype proves.** A plain Python formula can produce vectorized values and partial derivatives. The same callable can process different vector lengths. NumPy handles the grouped sum and repeated indices. This example uses linear interpolation of continuously compounded zero rates. Match the interpolation convention before comparing it with a log-linear discount-factor curve.

**What remains manual.** The decorator always returns every local partial, including those discarded by the caller. It accepts simple required positional-or-keyword arguments and uses SymPy functions explicitly. The gather, grouping and gradient accumulation are handwritten. It has no graph-wide reverse pass, automatic buffer reuse or optimizer. Restrict symbolic generation to trusted formulas.

## 5. Where the engineering effort belongs

For a payment $k$ with adjacent pillar indices $i,j$ and fixed weight $w_k$, write

$$
z_k=(1-w_k)r_i+w_k r_j,\qquad p_k=c_k e^{-t_k z_k}.
$$

A trade-level adjoint seed $v$ gives the payment a weight $v_{g(k)}$, where $g(k)$ is its trade. The reverse pass adds $-v_{g(k)}t_k p_k(1-w_k)$ to pillar $i$ and $-v_{g(k)}t_k p_k w_k$ to pillar $j$. This lets the program accumulate a portfolio gradient without constructing a dense cash-flow-by-pillar matrix.

| Forward operation | Reverse rule | First implementation |
|---|---|---|
| Elementwise arithmetic and exponentials | Local derivative times incoming adjoint | NumExpr expressions |
| Broadcast a scalar | Sum all contributions to the scalar | NumPy sum |
| Gather repeated indices | Add contributions at each source index | NumPy bincount or add.at |
| Sum contiguous payment groups | Broadcast each group seed to its payments | NumPy reduceat and repeat |
| Linear interpolation with fixed weights | Weighted scatter into both neighbors | Compose the preceding operations |

For the first version, require contiguous float64 vectors, scalars, integer indices and strictly increasing group starts for nonempty groups. Validate bounds and lengths before execution. Define empty-group behavior separately because repeated starts in `reduceat` do not produce ordinary empty sums.

**Planning order.** Trace the formula, remove unrequested outputs, generate reverse rules for active inputs, and share common expressions across value and gradient. Split at gathers, reductions and unsupported functions. Send compatible elementwise regions to NumExpr. Reuse a buffer only after its last forward and reverse consumer. Preserve floating-point behavior by default.

For example, storing $p_k$ once allows the reverse pass to compute $-t_k p_k$ without evaluating the exponential again. Benchmark this against recomputing it. The trade-off is one full-size array against an extra exponential pass. The answer can depend on the workload.

## 6. Findings and limits

The earlier CPU experiments used synthetic data on a shared machine. Treat the times as exploratory. They do not establish a ranking of AD libraries.

### NumExpr and NumPy

The test used NumExpr 2.14.2, float64, 300,000 cash flows, 10,000 equal-sized groups and 30 pillars. It gathered two neighboring rates per payment, interpolated a zero rate, discounted, aggregated by trade and accumulated one portfolio gradient. Each timing is the median of nine warm batches of three calls, expressed per call.

| Implementation | Gather, interpolate and discount | Full trade PVs and portfolio gradient |
|---|---:|---:|
| NumPy | 6.24 ms | 6.45 ms |
| NumExpr, one thread | 7.71 ms | 12.59 ms |
| NumExpr, four threads | 3.38 ms | 7.28 ms |

**The four-thread expression was faster, but the complete calculation was slower than NumPy.** Both paths used the same handwritten NumPy gradient. NumExpr reused a discounting output buffer. The runs timed each scope independently, so subtracting columns cannot reliably isolate aggregation cost. The portfolio gradients agreed with central differences to about $6.9×10^{-9}$ maximum relative error. These timings exclude the SymPy decorator above.

### Other baselines

- **XAD 2.3.0.** For 300,000 independent zeros in a discounted sum, the Python array test reported 1,200,001 tape positions and 39.6 MB of tape memory. A fresh recording with reused inputs and tape took about 78 ms for value and gradient, against 2.8 ms for a handwritten Numba loop. This comparison concerns that Python tape path only. The array interface also rejected integer-array indexing and `np.add.reduceat` in that test.
- **Existing toolkit (see Appendix A).** At [quant-toolkit revision d352dff](https://github.com/rudetastic13/quant-toolkit/tree/d352dff385778484b164d839558f83cead8674be), the prepared Numba engine repriced 10,000 SOFR swaps with 307,950 flows in 8.20 ms and returned value plus analytical gradients in 31.81 ms. Those gradients include richer cash-flow and instrument outputs. A single aggregate zero gradient is a different workload.
- **Symbolic feasibility.** A separate SymPy function generated left and right interpolation derivatives and ran at lengths 5 and 300,000. This establishes shape reuse for that expression only.

## 7. What to reuse and when to build

| Project | What to take from it |
|---|---|
| [NumExpr](https://numexpr.readthedocs.io/en/latest/intro.html) | Reuse its vector-register VM and cache-blocked execution for compatible array expressions. |
| [SymPy](https://docs.sympy.org/latest/modules/utilities/lambdify.html) | Prototype local derivatives with the NumExpr target. Keep it optional if the final runtime can emit expressions directly. |
| [CasADi](https://web.casadi.org/home/card-ad/) | Evaluate its matrix expression graphs, sparse Jacobians and reusable functions before implementing a general AD engine. |
| [PyTensor](https://pytensor.readthedocs.io/en/latest/tutorial/modes.html) | Study how graph rewrites are separated from the execution backend. |
| [XAD](https://pypi.org/project/xad/2.3.0/) | Compare native array operations and recording costs on representative calculations. |

## 8. First release decision

1. **Prove the user experience.** Have a pricing quant implement a second formula from a model note. It should compose with an existing formula, run on a scalar and a book, and produce useful errors without touching the executor.
2. **Prove the derivatives.** Implement the five rules in section 5. Test repeated indices, unequal trade lengths, shared scalar inputs, opposing cash flows and nonuniform output seeds. Compare with independent PyTorch float64 or JAX x64 implementations, central differences and small analytical cases. Keep these oracle libraries in development dependencies. Add Hessian-vector products only after first-order checks pass.
3. **Measure the whole request.** Repeat the benchmark with matched allocation policies, irregular schedules and changing book sizes. Separate planning, first call, warm execution, peak scratch bytes and output copying. Compare identical output granularity. Verify that two concurrent workspaces cannot overwrite each other.
4. **Decide on native code.** Keep the NumPy path when it wins. If profiling shows repeated gather and scatter dominate, prototype one fused interpolation-and-adjoint kernel against that baseline. If the real cost is expression construction, cache the plan first.

Ship a pure Python wheel initially if the wrapper proves useful. A Python wheel can depend on existing NumExpr and NumPy binary wheels. Defer a dedicated C++ runtime, a private thread pool and code generation until there is a measured reason to own them.

**Success criterion.** A quant changes one pricing formula, checks a known trade, and obtains correct portfolio sensitivities without editing a backend. The first performance decision is whether the complete request improves over the simplest correct implementation.

---

## Appendix A. GitHub repository review

**Review scope.** I compared [rudetastic13/quant-toolkit at d352dff](https://github.com/rudetastic13/quant-toolkit/tree/d352dff385778484b164d839558f83cead8674be) with [jialuechen/torchquant at 06064d7](https://github.com/jialuechen/torchquant/tree/06064d777ab5ef0c1bbcc379fba3c1b70a1b25c8). The toolkit HEAD archive retrieved for this revision matched the original benchmark archive byte for byte. The links below pin the reviewed source. This was a review of the public repositories and a local integration test. No repository files were changed.

### A.1 Is the toolkit overengineered?

**The core pricing architecture earns its complexity. The overlap in measure execution deserves cleanup.** A useful test is the number of places an author must touch to add a calculated output. The ASW example in section 1 needs just the financial inputs and two formulas. A new derived measure should rarely require a new pricer, a backend implementation or a second dependency declaration.

| Source inspected | What it does well | What to change next |
|---|---|---|
| [SwapPricer](https://github.com/rudetastic13/quant-toolkit/blob/d352dff385778484b164d839558f83cead8674be/packages/finance/src/quant_toolkit/finance/pricing/pricers/swap.py) and [LegPricer](https://github.com/rudetastic13/quant-toolkit/blob/d352dff385778484b164d839558f83cead8674be/packages/finance/src/quant_toolkit/finance/pricing/pricers/legs.py) | A swap reuses signed-leg pricing. The alias keeps the public name without duplicating the implementation. | Keep this pattern for products that differ only in how legs are assembled. |
| [PricingGraph](https://github.com/rudetastic13/quant-toolkit/blob/d352dff385778484b164d839558f83cead8674be/packages/finance/src/quant_toolkit/finance/pricing/graphs/pricing.py) and [leg graphs](https://github.com/rudetastic13/quant-toolkit/blob/d352dff385778484b164d839558f83cead8674be/packages/finance/src/quant_toolkit/finance/pricing/graphs/legs.py) | A function’s arguments determine dependencies. Public measures also carry units and an output axis. | Expose a product-scoped registration hook before freezing. Reuse the existing catalog and preserve the function signature. |
| [PricingProgram.price](https://github.com/rudetastic13/quant-toolkit/blob/d352dff385778484b164d839558f83cead8674be/packages/finance/src/quant_toolkit/finance/pricing/pricers/base.py#L230-L250) | A shared primal or adjoint run can feed several measures. | It also sends remaining requests through `on_demand` with a second cache. Move one measure at a time onto the graph. Verify that asking for PV and risk together does not duplicate a kernel call. |
| [Pricer protocols](https://github.com/rudetastic13/quant-toolkit/blob/d352dff385778484b164d839558f83cead8674be/packages/finance/src/quant_toolkit/finance/pricing/pricers/protocol.py) | Standardizes requests and risk across products. | Separate public interfaces and request validation from quote moves, DV01 and gamma calculations. Keep a compatibility adapter until existing callers pass parity tests. |
| [Calibration instruments](https://github.com/rudetastic13/quant-toolkit/blob/d352dff385778484b164d839558f83cead8674be/packages/finance/src/quant_toolkit/finance/pricing/calibration/instruments.py) and [calibration program](https://github.com/rudetastic13/quant-toolkit/blob/d352dff385778484b164d839558f83cead8674be/packages/finance/src/quant_toolkit/finance/pricing/calibration/program.py) | Quote helpers and inferred market reads already provide a place to express curve dependencies. | Add an ASW helper with an explicit quote convention. Test both SOFR and Treasury curve reads and a benchmark roll. |
| [Numba execution](https://github.com/rudetastic13/quant-toolkit/blob/d352dff385778484b164d839558f83cead8674be/packages/finance/src/quant_toolkit/finance/pricing/engines/numba/program.py#L129-L130) and [aggregation](https://github.com/rudetastic13/quant-toolkit/blob/d352dff385778484b164d839558f83cead8674be/packages/finance/src/quant_toolkit/finance/pricing/engines/numba/program.py#L254-L263) | A fused pass supplies projection and funding risk at several levels. | Add a portfolio-only accumulation path when no consumer needs per-flow detail. Retain detailed outputs for attribution and existing swaption calculations. |
| [NumbaRisk](https://github.com/rudetastic13/quant-toolkit/blob/d352dff385778484b164d839558f83cead8674be/packages/finance/src/quant_toolkit/finance/pricing/risk/adjoint.py) | First-order adjoints are available without a fresh JIT specialization for each book length. | Label gamma as central differences of the gradient. Compare new Hessian-vector products against this reference on smooth test cases. |

### A.2 First integration target and a unit trap

Use [SwaptionProgram’s underlying and risk methods](https://github.com/rudetastic13/quant-toolkit/blob/d352dff385778484b164d839558f83cead8674be/packages/finance/src/quant_toolkit/finance/pricing/pricers/swaption.py#L95-L235) to test the boundary between the two libraries. The existing implementation sets the fixed coupon to one, then computes the forward as minus floating PV divided by fixed PV. Its annuity is the absolute fixed-leg PV. The monetary result multiplies the option’s unit value by that annuity and position.

**Do not multiply by notional twice.** Section 2 defines the teaching formula with a per-unit annuity and an explicit notional. In the existing path, pass the monetary fixed-leg annuity directly to the unit option price and apply position once. Test by doubling underlying notional and checking that PV and first-order monetary risk double. Reverse position and check that both signs reverse.

For the first parallel implementation, keep the toolkit’s date resolution, volatility selection and sticky-strike policy. Compare forward, annuity, option PV, forward delta, unit vega, curve gradient and cube-parameter vega separately. Confirm that a +1 bp zero-pillar move and a +1 bp market-quote move are reported under distinct names. Check calibration Jacobians before comparing market-quote risk.

### A.3 Earlier performance study

The earlier run used the [swap study’s seeded population and calibrated market](https://github.com/rudetastic13/quant-toolkit/blob/d352dff385778484b164d839558f83cead8674be/research/swap_performance/benchmark.py) with explicit backend selection. It covered 1Y–30Y SOFR swaps and an 11-instrument calibration strip. Warm rows are median wall times over 11 calls. The compilation row is a single observation per size and excludes trade generation. These measurements were retained from the original review.

| Operation | 1,000 swaps | 10,000 swaps |
|---|---:|---:|
| Cash flows | 29,838 | 307,950 |
| Portfolio compilation | 0.786 s | 19.14 s |
| NumPy reprice | 3.15 ms | 32.93 ms |
| Prepared Numba reprice | 0.85 ms | 8.20 ms |
| Standard Numba pricing API | 1.06 ms | 10.58 ms |
| Prepared Numba value and gradients | 2.25 ms | 31.81 ms |

Aggregate NumPy and Numba PVs differed by less than $0.00001. The earlier [Numba](https://github.com/rudetastic13/quant-toolkit/blob/d352dff385778484b164d839558f83cead8674be/packages/finance/src/quant_toolkit/finance/tests/unit/pricing/test_numba_engine.py) and [futures and swaptions](https://github.com/rudetastic13/quant-toolkit/blob/d352dff385778484b164d839558f83cead8674be/packages/finance/src/quant_toolkit/finance/tests/unit/pricing/test_futures_swaptions.py) test run reported 24 passed and one skipped because JAX was unavailable. Aggregate agreement alone cannot detect offsetting trade errors. Add per-trade PV and per-pillar comparisons to the benchmark harness.

**What the timings suggest.** Cash flows increased about 10.3× and warm Numba repricing took about 9.7× as long. The single compilation observations differed by about 24×. Repeat compilation in isolated runs at several book sizes and profile scheduling, lowering, date deduplication and allocation before inferring a scaling law. For Excel, measure the first book build separately from repricing an unchanged book with refreshed quotes.

**Memory check.** Two dense float64 arrays of shape (flows, parameters) consume $16FQ$ bytes. At 300,000 flows and 100 parameters that is 480 MB for those two arrays alone. This is a hypothetical sizing example. An aggregate portfolio request can often accumulate directly into parameter-sized buffers. Ensure the caller does not also need leg-level gradients.

### A.4 How the project compares with TorchQuant

| Question | Evidence and implication |
|---|---|
| Which is the stronger starting point for a rates desk? | Keep the toolkit for dated cash flows, curve calibration, reusable portfolio execution and risk attribution. TorchQuant has a broader set of model examples and offers ideas for expressing math through PyTorch. |
| Could we reuse its Hull–White simulator as supplied? | The [simulation loop](https://github.com/jialuechen/torchquant/blob/06064d777ab5ef0c1bbcc379fba3c1b70a1b25c8/torchquantlib/models/interest_rate/hull_white.py#L62-L72) explicitly sets the drift adjustment to zero. A model intended to fit today’s SOFR term structure needs a curve-consistent drift or equivalent deterministic shift. |
| Is the curve implementation comparable? | The [bootstrap helper](https://github.com/jialuechen/torchquant/blob/06064d777ab5ef0c1bbcc379fba3c1b70a1b25c8/torchquantlib/utils/yield_curve_construction.py#L4-L28) makes a simplified single-maturity cash-flow assumption. It does not exercise the same quote helpers, schedules and multicurve dependencies as the toolkit benchmark. |
| Does product count establish depth? | The [callable bond example](https://github.com/jialuechen/torchquant/blob/06064d777ab5ef0c1bbcc379fba3c1b70a1b25c8/torchquantlib/core/asset_pricing/bond/bond_pricer.py#L37-L61) adds a call-date amount, continues subsequent coupons and adds maturity principal. An exercised bond must terminate its remaining contractual payments. Test continuation and exercise cash flows before reusing that code. |
| Which library is faster? | No equivalent convention-aware SOFR portfolio test was identified in the reviewed TorchQuant source. There is no measured head-to-head speed ranking. Test an equivalent PyTorch implementation separately, matching precision, outputs, thread count and timing boundaries. |

### A.5 Suggested pull requests in order

1. **Publish one custom measure.** Add the section 1 decorator as a thin wrapper, protect against duplicate registration, and test units, product scope, frozen graphs and shared dependencies.
2. **Reconcile one model.** Keep the production swaption path intact. Run the proposed formula in tests against its existing values and Greeks, including position, notional and zero-expiry cases.
3. **Make performance reproducible.** Record per-trade parity, compilation distributions, warm timings, peak memory, hardware and dependency versions. Compare like-for-like risk outputs.
4. **Remove one duplicate execution path.** Migrate one on-demand measure, count kernel calls and verify public result compatibility. Repeat only once that migration is understood.
5. **Optimize the measured bottleneck.** Choose among faster book construction, aggregate gradient accumulation or a specialized array kernel based on the measured workflow.

The first change can ship independently of QuantAD. It tests the most important design claim directly in the existing project — a quant can turn a pricing relationship into a discoverable, composable measure with a few ordinary Python functions.
