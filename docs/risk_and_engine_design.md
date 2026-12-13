# Quote risk and proposed extensions

## 1. Implementation status

[RiskTemplate](../packages/finance/src/quant_toolkit/finance/pricing/risk/template.py)
and [RiskEngine](../packages/finance/src/quant_toolkit/finance/pricing/risk/engine.py)
implement quote risk. See the [worked example](engine_selection.md#74-risk-on-a-template)
and the [curve mathematics](curves/05_risk_jacobian_hessian.md).

Sections 3–5 describe proposed products, an alternative numerical engine and reporting work.
The numerical operation graph in section 4 is separate from the [common DAG](dags/)
that schedules calls to whole calculations. Verify proposed interfaces before using them.

## 2. RiskTemplate

### 2.1 Purpose

A template expresses pillar risk in terms of a chosen set of quotes without recalibrating
or changing PV. For example, report SOFR futures positions on a par-swap strip.
Use `RiskTemplate.identity(helpers)` for the original calibration instruments or
supply a separate set of deposits, FRAs, swaps or SOFR futures. A template cannot
have more independent nodes on a curve than the curve has parameters.

### 2.2 Notation and the math

Fixed market, as-of date `t₀`.

| Symbol | Shape | Meaning |
|---|---|---|
| `z` | `(P,)` | base pillar parameters of all curves the template spans, concatenated per curve: `z = (z₁ … z_C)`, `z_c ∈ ℝ^{P_c}` are that curve's `node_zero_rates` |
| `G` | `(N, P)` | book pillar risk, `G[i, j] = ∂PV_i/∂z_j` (one row per position) — from the adjoint |
| `t_k` | | template instrument `k = 1..K`, on curve `c(k)`, with node offset `x_k` (days from origin, from its `pillar_date`) and quote measure `p_k(z)` (par rate, simple rate, futures rate, yield, price) |
| `J_T` | `(K, P)` | template Jacobian, `J_T[k, j] = ∂p_k/∂z_j`, **on the base curve**, all curves the instrument touches |
| `B` | `(P, K)` | bucket basis: column `k` is the base-pillar move (in `z` units) for a unit move of template node `k`; block-diagonal by curve (`B_c ∈ ℝ^{P_c×K_c}`) |
| `M = J_T B` | `(K, K)` | template quote response to template node moves |
| `A = B M⁻¹` | `(P, K)` | transfer: base move per unit template-quote move; satisfies `J_T A = I_K` |
| `R = G A` | `(N, K)` | **quote risk**, `R[i, k] = ∂PV_i/∂q_k` with all other template quotes held fixed |
| `U = G − R J_T` | `(N, P)` | **unexplained pillar risk**: what remains after the template hedge is executed |
| `s_k` | `(K,)` | unit sensitivity of template instrument `k` to its own quote (§2.7) |

Derivation. Bumping template quote `k` by `δ` and holding the others fixed means finding a base
move `Δz` with `J_T Δz = δ e_k`. Restricting `Δz` to the span of the basis, `Δz = B y`, gives
`M y = δ e_k`, so `Δz = A e_k δ`. The PV change is `G A e_k δ = R[:, k] δ`. Computationally,

```
R = G A = G B M⁻¹      ⇒   solve  Mᵀ X = Bᵀ Gᵀ,   R = Xᵀ          (one LU of Mᵀ, multi-RHS)
```

Properties that matter:

- **Square case is basis-independent.** If `K = P` and `B` is invertible, `R = G J_T⁻¹`. The
  identity template (template instruments = calibration instruments) therefore reproduces
  the square calibration mapping `g @ inv(J)`.
- **Exactness on the template.** `J_T A = I` holds for any basis: a template bump always
  reprices template instrument `k` to `q_k + δ` and the others to their quotes, to first order,
  even when base and template interpolate differently between pillars. The basis only decides
  how the base curve moves *between* template nodes, i.e. how pillar risk between nodes is
  attributed.
- **Hedge meaning.** By construction template instrument `k` (built at its quote) has quote
  risk `s_k e_k`. A book with quote risk `R[i, :]` is flattened on the template by
  `h_k = −R[i, k] / s_k` units of instrument `k`. The base-pillar risk of the hedged book is
  `U[i, :]`: `U` is literally the risk left after executing the template hedge (for a futures
  strip hedged with par swaps, `U` is the futures-swap basis exposure; it is not zero and must
  be shown).
- **Two parallels.** A parallel basis-point move in pillar space gives `1e-4 × Σ_j G[i, j]`.
  Moving the template quotes instead gives `1e-4 × Σ_k R[i, k]`. State which space is used.

### 2.3 Basis rules

`B` is built per curve from the base pillar offsets `x^base_c` (`zero_curve.x[1:]`, days) and the
template node offsets `x^T_c` on that curve, strictly increasing.

| Rule | `B_c[j, k]` | Character | When |
|---|---|---|---|
| **`TentBasis`** (default) | hat function of node `k` evaluated at base pillar `j`: linear in days between adjacent template nodes, `1` on `[0, x_1]` for the first node and on `[x_K, ∞)` for the last (flat extension) | local, non-negative, partition of unity. Strata's `CurveSensitivityUtils.linearRebucketing` rule. | always, unless there is a reason |
| `LeastSquaresBasis` | `J_T[k, j]` restricted to curve `c` (so `B = J_Tᵀ`, `A = J_Tᵀ (J_T J_Tᵀ)⁻¹`) | global; minimises `‖U‖₂`; see `research/risk_reconciliation.py` | cross-check |
| `SchemeBasis(space, interpolator)` | `−diag(365 / x^base) · log_df_affine(x^base)` of a template-shaped `ZeroCurve` (origin + template nodes) | smooth bumps (cubic → overshoot = "curve noise" in buckets); near the origin the `ZeroRate`-space extrapolated node pollutes the first basis function | opt-in experiments only |

`TentBasis` is implemented directly with `np.interp` on node positions, not through a
`ZeroCurve`, so that the flat extension and the origin behave exactly as stated. Under
`TentBasis` the unit of a "template node move" is one unit of zero rate at the node; the
normalisation cancels in `A` and only affects conditioning.

Structural requirement under `TentBasis`: every template node must own at least one base pillar
strictly inside its support `(x_{k−1}, x_{k+1})` (with `x_0 = 0`, `x_{K+1} = ∞`), otherwise its
column of `B` is zero and the template is rank-deficient — "template finer than the base". This is
checked explicitly (§2.5) and the error names the node.

### 2.4 Multiple curves

Template nodes are grouped by the owning curve in `ParamLayout`. The basis `B`
is block diagonal. The quote Jacobian can couple curves through the discount and
projection legs of the same swap, so the solve uses the full matrix `M = J_T B`.

Curves in the book's pillar risk that no template covers are reported raw (pillar ladder) and
flagged in `QuoteRisk.uncovered`; they are never silently dropped.

### 2.5 Production safety rules (the checklist `bind` enforces)

Every rule is a hard failure (`TemplateError` with a reason code) unless marked *warn*. Defaults
are parameters on `TemplateLimits`; raising a limit requires passing it explicitly.

| # | Rule | Reason code | Default |
|---|---|---|---|
| 1 | Template nodes strictly increasing per curve; no two template instruments share a node | `UNSORTED_NODES` | — |
| 2 | `K_c ≤ P_c` for every curve | `K_GT_P` | — |
| 3 | `rank(B_c) = K_c` (SVD); under `TentBasis` also the structural support check of §2.3 | `RANK_DEFICIENT` (names the node) | — |
| 4 | `cond₂(M) ≤ max_condition` | `ILL_CONDITIONED` | refuse `1e8`, *warn* above `1e4` |
| 5 | Leverage `ℓ_k = max_j |A[j, k]| ≤ max_leverage` (how far any base pillar moves per unit template move; ringing shows up here before it shows in `cond`) | `LEVERAGE` (names the node) | refuse `25`, *warn* above `5` |
| 6 | Template residuals `ρ_k = p_k(z) − quote_k` (when the template instrument carries a quote) within `max_abs_residual` | `RESIDUAL` | report only (`None`); a desk may set e.g. `2e-4` |
| 7 | Every curve referenced by a template instrument exists in the market and has ≥ 2 nodes | `MISSING_CURVE` | — |
Reconciliation lines reported with every `QuoteRisk` (never thresholds, always visible):
zero-parallel DV01, template-parallel DV01, their difference, `‖U_i‖_∞` and `Σ_j U[i, j]` per
position, the naive tent rebucketing `G B` (no `J_T`; Strata's linear rebucketing) as a
cross-check column, and the template diagnostics (`cond`, leverage, residuals, warnings).

Why these particular defaults: a par-swap template on a swap-built curve gives `cond(M)` in the
tens; a futures-heavy front end legitimately reaches `1e3` (a 3M futures rate responds to its end
pillar with weight `t_end/τ ≈ 8`, a 10Y par rate to its end pillar with weight ≈ 0.6). Singular
templates sit at `1e15+`. `1e8` separates "unusual but real" from "garbage"; the warn level makes
the unusual visible. Leverage is the trader-facing version of the same fact: a 1bp template move
should move base pillars by about 1bp; 5bp is suspicious, 25bp is a distorted view.

### 2.6 Units and signs

The template Jacobian uses decimal rates. `QuoteRisk.dv01` scales sensitivities
by `1e-4` for a positive basis-point move. Keep the derivative sign. A futures
helper quotes `FuturesRate` in decimal units after converting the displayed price.
See [SOFR futures](sofr_futures.md).

### 2.7 Binding and scenarios

Bind once with `bound = template.bind(market)`. `bound.quote_risk(pillar)` applies
the transfer matrix to a `PillarRisk`. `bound.hedge(risk)` uses the unit sensitivities
to calculate hedge sizes. `bound.apply(market, k, size)` returns a scenario for a
move in quote `k`. Template configurations use `from_spec` and `to_spec`.

`RiskEngine.with_market` checks the as-of date and the identity of the owned curve
atoms before reusing a binding. For program requests, `dv01` sums the selected
curve's ladder. `gamma_1bp` and `gamma_ladder` difference gradients across parallel
bumps. With a template, the default holds the binding fixed across those bumps.
Set `rebind_template=True` to recompute it in the bumped markets. The swaption
`gamma` measure is a separate derivative with respect to the forward.

## 3. Products

### 3.1 Prerequisites shared by bonds and futures (phase 0)

| Item | Change | File | Why |
|---|---|---|---|
| Settlement calendar | Validate the existing `us_sifma` rules against Treasury settlement and delivery fixtures | `finance/dates/calendars/rules/impl/us_rule_sets.py` | Settlement, coupon and delivery dates |
| Act/Act ICMA | new member `DayCountMethod.ActualActualICMA`; `period_fractions` gains keyword `reference` `(ref_starts, ref_ends, frequency)` and computes `days/(ref_days × freq)`; regular periods give exactly `1/freq`; implement `ActualActual` as ISDA at the same time | `finance/dates/day_counts/calculator.py` | UST accrued and coupon amounts |
| 30/360 fix | `Thirty360` → US rule (`D1=31→30`; `D2=31→30 if D1 ∈ {30,31}`; end-of-February rules optional flag); keep the current code as `ThirtyE360` | same | the current implementation is 30E/360 under the wrong name |
| No silent zero accrual | `CommonInstrument.day_count_method` has no default (required) — or validation rejects `Unused` on a leg with a non-zero coupon | `instruments/common_instrument.py` | a leg without a day count accrues zero today |
| Discount spread | `KernelInputs.discount_spread: FloatArray (F,)` default 0; kernels use `DF · exp(−s·τ_pay)` with `τ_pay = days(as_of→pay)/365`; adjoint unchanged (constant) | `kernels/inputs.py`, `kernels/compiler.py`, `engines/numba/program.py`, `engines/jax/program.py` | per-bond z-spread; later CSA/funding spreads |
| Conventions for a bond market | `MarketConventions.swap/deposit/fra` become `| None = None`; add `bond: BondConventions | None` (`coupon_frequency`, `day_count_method`, `settlement_lag`, `calendar`, `bdc`, `roll`, `yield_convention`, `price_quote`); register `("USD", "UST")` with `RateIndex(day_count=ActualActualICMA, fixing_calendar="SIFMA", tenor=None)` | `finance/conventions/` | curve name `"USD.UST"` and bond builders |

### 3.2 US Treasury bonds (phase B)

**Instrument** — `packages/finance/src/quant_toolkit/finance/instruments/resolution/bond.py`:

```python
@dataclass(kw_only=True)
class Bond(Priceable):
    """A fixed-coupon bullet bond. The leg is the truth the pricer reads (flat fields + schedule, as everywhere)."""
    leg: CommonInstrument            # Fixed coupon, PrincipalExchange.Final, ActualActualICMA, SemiAnnually, Direction.Backward
    issue_date: Date
    first_coupon_date: Date | None = None     # sets leg.first_regular_accrual_date for short/long first coupons
    security_id: str                          # CUSIP or ISIN; the key into a BondUniverse
    currency: str = "USD"
    index_name: str = "UST"                   # curve family: "USD.UST"
    funding_id: str = "UST"                   # discount curve = the bond curve itself
    settlement_lag: Term = Term(1, BusinessDays)
    settlement_calendar: str = "SIFMA"
    yield_convention: YieldConvention = YieldConvention.Street
    legs -> ((leg, 1.0),)

    @classmethod
    def ust(cls, *, coupon: float, maturity: Date, issue_date: Date, security_id: str, face: float = 100.0,
            first_coupon_date: Date | None = None, registry=default_registry) -> "Bond": ...
    def settlement_date(self, as_of: Date) -> Date: ...
    def coupon_dates(self) -> DateArray: ...          # unadjusted, from the leg schedule
```

Coupon dates are generated backwards from maturity (`Direction.Backward`), roll = maturity
day-of-month with `Roll.EOM` when maturity is a month end, payment adjusted `Following` on SIFMA,
accrual unadjusted (ICMA). `Frequency.SemiAnnually` exists.

**Analytics** — `packages/finance/src/quant_toolkit/finance/analytics/bonds.py` (pure functions, vectorised across bonds;
`YieldConvention = Street | USTreasury`):

- Accrued (per 100 face): `AI = (C/2) · (settle − prev)/(next − prev)` on actual days of the
  unadjusted coupon period; for an odd first period use the quasi-coupon reference period.
  (31 CFR 356 App. B: `A = [(s − r)/s]·(C/2)`.)
- Street price from yield, `N` remaining coupons, `w = (next − settle)/(next − prev)`:
  `Dirty = Σ_{j=1}^{N} (C/2)/(1 + y/2)^{j−1+w} + 100/(1 + y/2)^{N−1+w}`, `Clean = Dirty − AI`.
  Last coupon period (`N = 1`): simple interest, `Dirty = (100 + C/2)/(1 + w·y/2)`.
  Odd first coupon: the first cash flow is the ICMA-prorated amount at the first coupon date.
- US Treasury convention (auction formula, 31 CFR 356 App. B, II.A–C): simple interest over the
  fractional first period for every `N`:
  `P[1 + (r/s)(i/2)] = (C/2)(r/s) + (C/2)·a_n + 100·vⁿ` (regular/short first), long first:
  `P[1 + (r/s)(i/2)] = [(C/2)(r/s)]·v + (C/2)·a_n + 100·vⁿ`. Needed to reproduce auction
  prices; `Street` is the secondary-market default.
- Yield from price: vectorised Newton with analytic `dP/dy`, start from current yield
  `C/P + (100 − P)/(P·T)`, stop at `|ΔP| < 1e-10`, max 50 iterations, bracket fallback
  (`brentq`) on failure. `dP/dy`, modified duration, convexity closed-form from the same sums.
- Bills (optional, same file): `P = 100(1 − d·r/360)`; investment yield per App. B VI.D.

**Pricing off the curve** — `pricers/bonds.py`:

```python
class BondPricer(LegPricer):                    # registered "Bond"
    def compile(self, bonds, *, backend=None) -> BondProgram: ...

class BondProgram(PricingProgram):
    spreads: np.ndarray                         # (N,) per-bond z-spread → discount_spread column
    def reprice(self, market) -> BondResult     # dirty PV, clean PV, accrued, curve-implied yield
    def implied_yields(self, market) -> np.ndarray
```

`BondResult` adds `accrued` (from the analytics, not the kernel — the kernel has no accrual-to-date
column yet; `portfolio_and_scenarios.md` §5 plans one) and `clean_pv`.

**Spread model.** Each bond carries a spread `s_i` such that `PV_curve(z, s_i) = market dirty
price`. `fit_bond_spreads(bonds, prices, market) -> np.ndarray` (vectorised Newton; the
derivative is `−Σ τ_j · cash_j · DF_j e^{−s τ_j}`). Risk holds `s_i` fixed ("curve + idiosyncratic");
`∂PV/∂s_i` is reported as the bond's `IDIO01`.

**Calibration helper** — `pricing/calibration/instruments.py`:

```python
@dataclass
class BondHelper:
    bond: Bond
    quote: Quote                 # QuoteKind.Yield (decimal) or QuoteKind.CleanPrice (per 100); price converted to yield once
    curve: str                   # "USD.UST"
    spread: float = 0.0          # held fixed during the fit
    weight: float = 1.0          # on-the-runs vs off-the-runs
    pillar_date -> bond.leg.maturity
    implied(market) -> float     # curve-implied street yield (price off the curve with `spread`, then yield)
    residual(market) -> implied − quote_yield
    numba_gradient(market) -> (P,)   # ∂y/∂z = (∂P_curve/∂z)/(∂P/∂y): implicit-function rule
```

`QuoteKind` gains `CleanPrice = 5`, `FuturesPrice = 6`.

**UST curve fit.** `CurveDefinition("USD.UST", interpolation=Mixed(Linear(), Cubic(), k) or LogCubicDF)`.
`CurveCalibrator` changes: `knots: Sequence[Date | Term] | None = None` (explicit pillar set;
helpers no longer need to be one per node), `GlobalSolver` accepts `K > P` (scipy
`least_squares` already does), weights from `Quote.weight`, and an optional Tikhonov penalty on
second differences of instantaneous forwards (`regularization: float = 0.0`). After the fit,
`fit_bond_spreads` gives each bond its spread; the OTR bonds are the natural template nodes (their
spreads are ≈ 0 by construction if they are knots).

**Oracles and tests** (`tests/unit/analytics/test_bonds.py`, `tests/parity/test_bonds_oracle.py`):
App. B worked examples (price/yield/accrued for regular, short and long first coupons; the
`N = 1` simple-interest case); QuantLib (`pytest.importorskip("QuantLib")`,
`ql.BondFunctions.yield`, `ActualActual(ISMA)`, `ql.UnitedStates(GovernmentBond)`) and rateslib
(`FixedRateBond(spec="us_gb")`) parity on a basket of 20 real CUSIPs; vectorised yield solver
agrees with scalar `brentq`; curve-priced bond at `spread = fit` reprices to market; identity
template on the OTRs; a 7-year off-the-run shows risk split between the 5Y and 10Y OTR buckets by
tents and `U` carries its curvature.

### 3.3 Treasury bond and note futures (phase F)

**Contract table** — `packages/finance/src/quant_toolkit/finance/instruments/resolution/treasury_futures.py`, data, not code
(the row values below are from CME's published specifications and must be re-verified against
the current CBOT rulebook chapters 18–21/26 when implemented; they are inputs, not derived facts):

| Code | Deliverable remaining term (from first day of delivery month) | Original term | CF rounding of `z` | Face | Last trading day | Last delivery day |
|---|---|---|---|---|---|---|
| ZT (TU) 2-Year | ≥ 1y9m and ≤ 2y | ≤ 5y3m | to the month | $200,000 | last business day of month | 3rd business day after last business day of month |
| Z3N 3-Year | per rulebook | per rulebook | to the month | $200,000 | as 2-Year | as 2-Year |
| ZF (FV) 5-Year | ≥ 4y2m | ≤ 5y3m | to the month | $100,000 | as 2-Year | as 2-Year |
| ZN (TY) 10-Year | ≥ 6y6m and < 8y | ≤ 10y | to the quarter | $100,000 | 7th business day before last business day of month | last business day of month |
| TN Ultra 10-Year | ≥ 9y5m and ≤ 10y | ≤ 10y | to the quarter | $100,000 | as 10-Year | as 10-Year |
| ZB (US) Bond | ≥ 15y and < 25y | — | to the quarter | $100,000 | as 10-Year | as 10-Year |
| UB Ultra Bond | ≥ 25y | — | to the quarter | $100,000 | as 10-Year | as 10-Year |

Point value is `face / 100` per price point ($1,000 for $100k face). `DeliveryRule` holds the
two date rules; `assumed_delivery` defaults to the last delivery day (positive carry → deliver
late), overridable.

**Conversion factor** (CME, *Calculating U.S. Treasury Futures Conversion Factors*, verified
2026-10-13 against the CME document):

```
factor = a · [ coupon/2 + c + d ] − b           rounded to 4 decimals
coupon : annual coupon, decimal
n      : whole years from the first day of the delivery month to maturity
z      : whole months beyond n, rounded DOWN to the nearest quarter (ZN, TN, ZB, UB) or month (ZT, Z3N, ZF)
v      : z            if z < 7
         z − 6        otherwise            (quarter contracts: 9 → 3)
a      : 1 / 1.03^(v/6)
b      : (coupon/2) · (6 − v) / 6
c      : 1 / 1.03^(2n)        if z < 7
         1 / 1.03^(2n+1)      otherwise
d      : (coupon/0.06) · (1 − c)
```

Worked example from the CME document (pinned as a test): Dec-2008 2-Year contract, the 1½% of
31-Oct-2010: remaining 1y 10m 30d → `n = 1`, `z = 10`, `v = 4`, `a = 0.980487`, `b = 0.002500`,
`c = 0.915142`, `d = 0.021215`, factor `0.922939 → 0.9229`.

```python
def conversion_factor(coupon: float, maturity: Date, delivery_month: tuple[int, int], *, rounding: CfRounding) -> float
def deliverable(bond: Bond, contract: str, delivery_month: tuple[int, int]) -> bool
def basket(universe: BondUniverse, contract: str, delivery_month) -> tuple[Deliverable, ...]   # (bond, cf)
```

**Instrument**:

```python
@dataclass(frozen=True, kw_only=True)
class TreasuryFuture:
    contract: str                               # "ZN"
    delivery_month: tuple[int, int]
    basket: tuple[Deliverable, ...]             # (bond, conversion_factor); supplied or built from a universe
    delivery_date: Date                         # assumed; default from DeliveryRule
    currency: str = "USD"; index_name: str = "UST"; funding_id: str = "STDCSA"   # financing (repo proxy) curve
    repo_spreads: tuple[float, ...] | None = None   # per basket bond, specials; default 0
    point_value: float; contracts: float = 1.0; entry_price: float | None = None
    net_basis: float = 0.0                      # price points; exogenous delivery-option value, like SofrFuture.convexity
```

**Pricing** — `pricers/treasury_futures.py`, `TreasuryFuturesProgram`:

For basket bond `i`, with settlement `t_s` (regular way from as-of), delivery `t_d`, financing
DFs `D(t) = DF_fund(t)/DF_fund(t_s)` (optionally times `e^{−spread_i (t − t_s)}`):

```
S_i        = dirty price at t_s           (curve: bond program at spread s_i; or market price if supplied)
Fwd_i      = [ S_i − Σ_{t_s < t_j ≤ t_d} c_j · D(t_j) ] / D(t_d) − AI_i(t_d)     clean forward
conv_i     = Fwd_i / CF_i
F_model    = min_i conv_i − net_basis                                            CTD = argmin
PV         = (F_model − entry_price) · point_value · contracts                   margined: no discounting
```

Reports per basket bond: gross basis `S_i^clean − F_mkt·CF_i`, net basis (`conv_i − F_mkt`),
implied repo (solve the financing rate that makes `conv_i = F_mkt`), DV01 of the future
(`DV01_CTD / CF_CTD`), and the **switch margin** `conv_(2) − conv_(1)` in price points plus the
yield move that would flip the CTD (linearised).

**Risk.** `∂F/∂z` through the CTD only: `∂conv_CTD/∂z_UST = (∂S/∂z_UST)/(CF · D(t_d))` from the
bond program adjoint; `∂conv/∂z_fund` through the `D(·)` factors via `log_df_affine` rows on
the financing curve. Hand-chained in phase F (about 60 lines), subsumed by the `min_basket` op
in phase E. `pillar_risk` returns blocks on both curves; the template shows on-the-run buckets
and a SOFR financing line. The runner-up's risk is reported alongside so a near switch is visible.

**Helper** — `TreasuryFuturesHelper(future, quote=Quote(price, FuturesPrice), curve="USD.UST")`:
implied = `F_model`, residual in price points; `numba_gradient` from the program. This lets a
futures strip be a UST-curve input and lets `ZN`/`ZB` be template instruments ("risk in TY
equivalents").

**Oracles and tests**: CME published conversion factors for the current baskets (pinned table);
rateslib `BondFuture(calc_mode="ust_long"/"ust_short").cfs`, `ctd_index`, `dlv()` parity; a
synthetic basket where the CTD switch is forced by a rate move, asserting the switch margin and
the discontinuity in `∂F/∂z` are reported; futures template bump oracle; "futures position hedged
with its CTD DV01/CF is flat on the UST template".

### 3.4 Options on Treasury futures (phase O)

CME Treasury options are American-style and exercise into the futures contract (verified on the
CME Ultra 10-Year options specification); their premium is settled as premium-style (full
premium at trade, the CME Clearing default). Model:

```python
@dataclass(frozen=True, kw_only=True)
class TreasuryFutureOption:
    future: TreasuryFuture; strike: float; expiry: Date; call: bool
    exercise: Exercise = Exercise.American
    premium: PremiumStyle = PremiumStyle.Upfront
    model: OptionModel = OptionModel.Black        # Black-76 on F (lognormal price vol) | Bachelier (normal price vol)
    vol_name: str | None = None                   # VolNamespace key, e.g. "USD.ZN.PRICEVOL"
    contracts: float = 1.0
```

European pricing (phase O): `unit = black(F, K, T, σ)` or `bachelier(...)` from the existing
kernels (`engines/numpy/option.py`, Numba twins), `T = (expiry − as_of)/365`,
`PV = DF_fund(t_settle, T_expiry) · unit · point_value · contracts` for `Upfront` premium (no
discounting for `FuturesStyle`). Risk: `delta · ∂F/∂z` (sticky strike) plus the discount term;
vega in the surface's units; gamma from the kernel. The `VolSurface` protocol is reused with
`tenor = 0` and `forward = F`; a `PriceVolSurface` implementation keyed per contract.

American exercise is **not approximated silently**: with `exercise=American` the pricer raises
unless `allow_european_approximation=True` is passed, until the CRR binomial on `F` (zero drift,
`n_steps` parameter, Richardson extrapolation) lands. For short-dated near-the-money options the
early-exercise premium is small; for deep in-the-money puts it is not, which is why the flag is
explicit.

### 3.5 Swaptions and SOFR futures

[European swaptions](swaptions.md) already expose node vegas for flat and grid
surfaces. Open work includes smile interpolation, smile-adjusted delta, cash
settlement and premium dates. [SOFR futures](sofr_futures.md) already share leg
compilation and support a callable adjustment in calibration. A built-in convexity
model remains a proposal.

## 4. Engine: the op graph (phase E)

This section is the implementation plan for the op-graph engine (it absorbed the earlier design
note). Decisions already taken stand: **not a tape, not JAX at runtime** (the rationale is in
[engine_selection.md](engine_selection.md) §1), hand-written VJPs over a small op
vocabulary, JAX as the test oracle. The additions here are the exact representation, the op
vocabulary extended to bonds, futures and options, the reverse sweep's row map (so per-instrument
gradients cost one sweep, not `N`), the contract with the RiskTemplate, and the migration gates.

### 4.1 Representation

```python
# packages/finance/src/quant_toolkit/finance/pricing/engines/graph/program.py
@dataclass(frozen=True)
class Slot:
    name: str; shape: tuple[int, ...]; dtype: np.dtype
    kind: Literal["param", "static", "value"]      # param: z blocks, vol params; static: compiled columns; value: op outputs
    rows: str | None                                # row map for value slots: "flow" | "obs" | "leg" | "instrument" | "scalar"

@dataclass(frozen=True)
class OpInstance:
    kind: str                                       # registry key
    inputs: tuple[str, ...]                         # slot names
    outputs: tuple[str, ...]
    static: dict[str, np.ndarray | float | int]     # offsets, masks, CSR table, τ, point values

@dataclass(frozen=True)
class GraphProgram:
    slots: dict[str, Slot]
    ops: tuple[OpInstance, ...]                     # topological order; reverse order is the sweep
    params: ParamLayout                             # curve name -> slice of z; vol surface name -> slice (phase S)
    row_maps: dict[str, np.ndarray]                 # "flow"->instrument, "obs"->instrument, "leg"->instrument
    outputs: dict[str, str]                         # measure name -> slot ("instrument_pv", "flow_pv", "par_rate", "futures_price", ...)
    queries: QueryTable                             # today's _QueryTable, promoted
```

The compiler (`kernels/compiler.compile_portfolio` + `NumbaProgram.__init__`'s query dedup)
emits a `GraphProgram` once per book; `KernelInputs` stays as the columnar input the compiler
reads. Products add ops, never new engines.

### 4.2 Op vocabulary with reverse rules

Registry `engine_registry[(kind, Backend)] = OpImpl(primal, vjp)`. Cotangent of `x` is `x̄`.

| kind | primal | vjp (accumulate) | rows |
|---|---|---|---|
| `df` | `DF_q = exp(c_q + Σ_p coef_{qp} z_p)` (CSR) | `z̄_p += DF̄_q · DF_q · coef_{qp}` scattered **by query id** into the `(rows, P)` output | query |
| `df_spread` | `DF_f = DF_q(f) · exp(−s_f τ_f)` | `DF̄_q += DF̄_f · exp(−s τ)`; `s̄_f += −τ DF_f DF̄_f` | flow |
| `fwd_simple` | `r = (DF_s/DF_e − 1)/τ` | `DF̄_s += r̄/(τ DF_e)`; `DF̄_e += −r̄ DF_s/(τ DF_e²)` | flow / obs |
| `fix` | overlay historical fixings on `r` (mask) | `r̄ *= 1 − mask` | obs / flow |
| `prep_obs`, `shape_float`, `shape_period` | `kernels/shaping.*` | elementwise masks; floor/cap: `1[inside]` subgradient | obs / flow |
| `compounded` | `R = (Π(1 + r_m w_m) − 1)/W` segmented | `r̄_m += R̄ · Π/(1 + r_m w_m) · w_m / W` (segmented prefix products, as the current adjoint) | flow |
| `averaged` | `R = Σ r_m w_m / W` | `r̄_m += R̄ w_m / W` | flow |
| `cash` | `cash_f = N_f · r_f · τ_f` | `r̄_f += cash̄_f N τ` | flow |
| `dcf` | `pv_f = cash_f · DF_f · sign_f` | `cash̄ += pv̄ DF sign`; `DF̄ += pv̄ cash sign` | flow |
| `reduce` | segmented sum `flow → leg → instrument`, or weighted sum to scalar | broadcast | leg / instrument / scalar |
| `par_rate` | `p = −PV_float / PV_fixed_unit` | quotient rule | instrument |
| `black`, `bachelier` | value, delta, vega (existing kernels) | `F̄ += v̄ Δ`; `σ̄ += v̄ vega`; `ann̄ += v̄ unit` | instrument |
| `bond_fwd` | `Fwd = (S − Σ c_j D_j)/D_d − AI` | `S̄ += F̄/D_d`; `D̄_j += −F̄ c_j/D_d`; `D̄_d += −F̄ (S − Σ c D)/D_d²` | instrument (basket bond) |
| `min_basket` | `F = min_i x_i / CF_i` over a segment | `x̄_{argmin} += F̄ / CF` (subgradient; the runner-up index and margin are side outputs) | instrument |
| `yield_from_price` | `y = Y(P)` (Newton inside the primal) | `P̄ += ȳ / (dP/dy)` (implicit function; `dP/dy` is a primal side output) | instrument |
| `affine` | `y = a·x + b` (point values, convexity, net basis, bp scaling) | `x̄ += a ȳ` | any |

The reverse sweep's **row map** is what keeps per-instrument gradients at one sweep: every value
slot belongs to exactly one instrument (flows, observations, legs, basket bonds, options), so the
`df` VJP scatters `DF̄_q · DF_q · coef` into row `instrument_of(q)` of a `(rows, P)` buffer. A
scalar seed (book PV, one par rate) uses a one-row map; a per-leg request uses the leg map. There
is no `(F, Z)` intermediate anywhere; `cashflow_gradient` becomes an on-request sweep with the
flow row map (only reports ask for it).

### 4.3 Runners

`NumbaRunner`, `NumpyRunner`, `JaxRunner` execute the same op list. Per-op Numba kernels replace
the fused `_execute`; the Python dispatch of ~20 ops per sweep costs tens of microseconds and
loses some fusion. **Gate:** primal reprice of the 10k-swap benchmark within 2× of today's fused
kernel; adjoint time ≤ today; adjoint memory `O(F + NNZ + N·P)` instead of `O(F·Z)`. If the
primal gate fails, fuse the hot path (`df → fwd → shape → compounded → cash → dcf`) into one
composite op with its own VJP — the representation allows it, and parity tests are per op either
way. `JaxRunner` builds a `jax.jit` function from the op list for oracle tests only (never in
production; `jax_enable_x64` set in the test harness).

### 4.4 The single risk entry

```python
# packages/finance/src/quant_toolkit/finance/pricing/risk/engine.py (phase E form)
def risk(program: GraphProgram, market: MarketContext, *, seed: str = "instrument_pv",
         rows: Literal["instrument", "leg", "flow", "scalar"] = "instrument",
         wrt: tuple[str, ...] = ("curves",)) -> PillarRisk | VolRisk
```

`PillarRisk` (§2.7) is the output for curve parameters; `VolRisk` for vol slots (phase S). The
`pillar_risk()` adapters of phase R become this one function; `SwaptionProgram.risk`,
`FuturesProgram.risk`, `NumbaRisk`, `AutodiffRisk` and `RiskEngine._adjoint_ladder` are retired;
`Sensitivities` (bump) stays as the universal cross-check. `template_jacobian` becomes
`risk(template_program, market, seed="quote")` with the quote measures as ops (`par_rate`,
`fwd_simple`, `yield_from_price`, `min_basket`).

### 4.5 Migration order and gates

1. **E1 — registry and parity harness.** `OpImpl(primal, vjp)`; register the existing numpy and
   Numba kernels as primal-only; a per-op parity test template (numpy vs Numba vs JAX finite
   differences and `jax.vjp`).
2. **E2 — `GraphProgram` emitted by the compiler** (no engine change yet): slots, ops, row maps,
   query table. Test: the op list evaluated by `NumpyRunner` equals `compiler.reprice` bit-for-bit
   on the regression suite (`test_leg_shapes`).
3. **E3 — VJPs and the reverse sweep** in `NumbaRunner`; `risk()` returns `PillarRisk`. Gates:
   equals `NumbaAdjointResult.instrument_gradient` to 1e-12 relative on every existing adjoint
   test; the memory/time gate of §4.3.
4. **E4 — retire the doors.** `RiskEngine` and the RiskTemplate consume `risk()`; delete
   `NumbaRisk`, `AutodiffRisk`, `SwaptionProgram.risk`, `FuturesProgram.risk`, the dense `(F, Z)`
   arrays, `engines/jax/program.py`'s monolith (replaced by `JaxRunner`). `Sensitivities` stays.
5. **E5 — products as ops.** `black`/`bachelier` with a vol slot (swaption inside the IR),
   `bond_fwd`, `min_basket`, `yield_from_price`; the hand-chained risk code of phases B/F/O is
   deleted. Gate: product regression expects unchanged.
6. **E6 — `JaxRunner` as the oracle**, `engines/jax/calibration.py` deleted (the JAX calibration
   Jacobian is `jax.jacobian` over the runner).

---

## 5. `leg_group` and the cashflow report edge

Joined legs (`quant_toolkit.finance.instruments.join_legs`) are separate legs to the engine and separate rows
in `CashflowReport`. A trader wants one row per economic leg.

- `LegSpec.group: int` and `KernelInputs.leg_group: IntArray (L,)` (default = leg index).
  `LegPricer.compile` assigns one group per `legs` entry that came from a join (the join returns
  its pairs tagged; `join_legs` gains `group: int | None`).
- `CashflowReport` gains `leg_group`, `instrument`, and the per-period compile-time metadata the
  compiler already computes and currently drops: `coupon_type` (`int8`, the governing event's
  `CouponType`), `spread`, `index_floor`, `cap`, `floor`, `margin`. These are captured into
  `KernelInputs` as report-only columns (the kernels ignore them) — the "capture, don't lower"
  rule: reporting edges are captured, never lowered into kernels.
- `PricingResult.cashflows(net=True)` nets flows by `(instrument, leg_group, pay_date)` with
  `np.add.reduceat` over the group offsets (joined legs are adjacent, so groups are contiguous).
  The leg-level `CouponType` reported for a group is `Custom` when any member leg is `Custom` or
  when members differ, else the shared type.
- `regression/test_leg_shapes.py` example 10 (monthly-then-quarterly fixed) gains a netted-report
  assertion: one row per pay date, PVs equal to the sum of the two legs' rows.

---

## Appendix A — Proposed test cases

The Treasury formulas below are design inputs for future parity tests.

**Treasury price/yield (31 CFR 356, Appendix B).** Variables: `P` price per 100 (rounded to six
places), `C` annual coupon per 100, `i` yield (semiannual-pay nominal), `n` full semiannual
periods from issue/settlement to maturity, `r` days from settlement to the next coupon, `s` days
in that coupon period, `v = 1/(1 + i/2)`, `a_n = (1 − vⁿ)/(i/2)`.
Regular and short first coupon: `P[1 + (r/s)(i/2)] = (C/2)(r/s) + (C/2)a_n + 100vⁿ`.
Long first coupon: `P[1 + (r/s)(i/2)] = [(C/2)(r/s)]v + (C/2)a_n + 100vⁿ`.
Accrued: `A = [(s − r)/s](C/2)`. Bills: `P = 100(1 − d·r/360)`; investment rate (≤ half year)
`i = [(100 − P)/P](y/r)`.

**Street convention** (proposed secondary-market convention): compound fractional-period
discounting `(1 + y/2)^{j−1+w}` with `w = r/s`, and simple interest `(100 + C/2)/(1 + w·y/2)` in
the final coupon period.

**Conversion factor**: §3.3, with the CME worked example `0.9229`.

**Cheapest to deliver**: `conv_i = (clean forward_i)/CF_i`, CTD = argmin; implied repo for bond
`i` at futures price `F`: the simple Act/360 rate `ρ` solving
`(F·CF_i + AI_i(t_d)) + Σ c_j (1 + ρ·(t_d − t_j)/360) = (S_i)(1 + ρ·(t_d − t_s)/360)`.

**Quote risk**: `R = G B (J_T B)⁻¹`, `U = G − R J_T`, `h = −R/s`.

## Appendix B — References

- CME Group, *Calculating U.S. Treasury Futures Conversion Factors* (cmegroup.com, Interest Rate
  Resource Center); *U.S. Treasury Futures Conversion Factor Lookup Tables*; CBOT Rulebook
  chapters 18 (T-Bond), 19 (10-Year), 20/21 (5-/2-Year), 26 (options); Ultra 10-Year options
  contract specifications (American exercise); CME Clearing Advisory 15-260 (premium-style vs
  futures-style options).
- 31 CFR Part 356, Appendix B — *Formulas and Tables* (price, yield, accrued interest, bills).
- OpenGamma Strata: `RatesCurveCalibrator.jacobianDirect`, `JacobianCalibrationMatrix`,
  `CurveSensitivityUtils.linearRebucketing`, `MarketQuoteSensitivityCalculator`.
- rateslib: `Solver` (`grad_s_vT = pinv(J)`, `Solver.jacobian(other)`), `FixedRateBond(spec="us_gb")`,
  `BondFuture` (`calc_mode="ust_short"|"ust_long"`, `cfs`, `ctd_index`, `dlv`, `implied_repo`,
  `net_basis`).
- QuantLib: `BondFunctions`, `ActualActual(ISMA)`, `UnitedStates(GovernmentBond)` — parity oracle.
- This repository: [risk reconciliation harness](../research/risk_reconciliation.py).
