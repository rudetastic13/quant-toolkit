# YieldCurveGroup and proposed FX extensions

## 1. Current market registration

`MarketContext` holds one [YieldCurveGroup](../packages/finance/src/quant_toolkit/finance/markets/yield_curve_group.py)
per currency. See [curve architecture](curve_architecture.md) for a complete calibration
example and [YieldCurve](curves/04_yield_curve.md) for scenario propagation.

## 2. Keys and aliases

- `market.add(sofr, funding_names=["USD.STDCSA"])` registers a projection curve and
  a discount view over the same underlying curve. The discount view has no fixings.
- `market["USD.SOFR.1D"]` resolves a projection key. Its family must publish the
  requested tenor. Overnight keys use `1D`. A funding key uses `CCY.NAME`.
- `market.group("USD")` exposes the group's `projection` and `discount` lookups.
  A group can carry `default_funding` and a positive `fx_rate`.

## 3. Scenario ownership

`leaf_owner`, `owned`, `bump`, `with_curve` and `with_params` operate across
groups. An atom shared by several curves has one parameter block.

The USD example in section 5 and rate spreads in section 6 are implemented.
Section 4 describes **proposed** interfaces for FX quote conventions, collateral links,
forward FX and cross-currency calibration. Its examples are design sketches.

## 4. FX proposal

The proposal distinguishes translation from quote direction. The market would name
a base currency, validate a unit conversion rate for that group and reject cycles
in collateral links. Chained links must resolve to a unique root.

**`fx_rate` — translation, one per group.** `YieldCurveGroup("GBP", fx_rate=1.27)`: the value of one unit of
the group's currency in the market's base currency (GBP group, USD base: USD per GBP). Defaults to
1.0, which is right for the base group only.

**`fx_quote` — quote style.** `YieldCurveGroup("JPY", fx_rate=150.0, fx_quote=FxQuoteStyle.European)` for JPY.
Defined relative to the market's base currency: *American* = base per one unit of local (GBPUSD 1.27),
*European* = local per one unit of base (USDJPY 150). The group normalises to American on
construction (`European` → `1 / fx_rate`) and everything downstream reads one direction. `None` takes
the pair's market convention from the `FxQuote` registry (EUR, GBP, AUD, NZD American against USD;
most others European), so the common case needs no argument and an explicit style wins when a desk
quotes the other way. No silent default to American: a wrong direction inverts a PV translation. Used only to translate a PV between currencies
(`PV_root = fx_rate * PV_local`; FX delta is `PV_local`). It is **not** in the engine parameter vector
and is never differentiated through: the implied discounters are calibrated to quantities in which the
spot cancels (4a), so the curves are spot-free. `FxQuote` normalises the market quote (USDJPY is JPY
per USD) into the group's direction on ingestion; no engine code sees a raw quote.

**`ForYc` — collateral links, zero or more per group.** Each collateralised discounter the group holds
hangs off one foreign discounter, named at registration:

```python
gbp = YieldCurveGroup("GBP")
gbp.add(sonia, funding_names=["GBP.STDCSA"])                                              # local collateral
gbp.add(gbp_usd_disc, funding_names=["GBP.USDSTDCSA"], collateral=ForYc(usd, "USD.STDCSA"))  # USD collateral
gbp.add(gbp_eur_disc, funding_names=["GBP.EURSTDCSA"], collateral=ForYc(eur, "EUR.STDCSA"))  # EUR collateral
```

A GBP book can face GBP, USD and EUR CSAs, so one link per collateral currency is normal and bounded.
The link is metadata the group needs for three things: forward FX derivation (which two curves form
`F/S`), validation, and documentation of the dependency; bump propagation does not need it, identity
does that. A `local_funding_id` is not part of the link: in the standard construction the implied
curve hangs off the foreign discounter plus FX points / MTM basis, and the calibrating xccy swap is
itself foreign-collateralised, so the local discounter does not enter.

**Derived, never stored.** `spot_date = FxQuote.spot_date(as_of)` (spot lag, joint calendars of both
currencies plus USD; T+2, T+1 for USD/CAD). Forward FX for a link: `F(T) = S * DF_local_coll(T) /
DF_foreign(T)`, with `DF_local_coll` the linked curve, `DF_foreign` the `ForYc` target, both re-based
to the spot date. Validate spot calendars and holidays for each currency pair before using this design.

**No SuperYieldCurveGroup.** The combination (projection index × collateral currency × CSA flavour)
is selected per trade by `rate_index` + `funding_id`; the facade resolves `GBP.USDSTDCSA` to whatever
the group holds. A layer that lets the same funding name mean different curves for different books is a
market-per-book problem, not a curve one.

## 4a. Calibrating a collateralised discounter

`gbp_usd_disc` is built from a mixed strip, like SOFR from deposits, futures and swaps:

- **FX swap points** (to about 1Y): forward minus spot; the spot cancels in `F/S`.
- **MTM cross-currency basis swaps** (1Y and out): spread on the non-USD float leg (SONIA + basis vs
  SOFR flat), USD notional resetting to spot each period, so no spot exposure beyond the initial
  exchange (standard formulation; re-derive for the exact conventions before relying on it).

Outright forwards or constant-notional basis swaps would bring the spot level into the curve; do not
calibrate to them. Needed: an FX-swap helper and an xccy-basis helper with their own `QuoteKind` (the
seam exists in `calibration/instruments.py`); a cross-currency basis swap convention per pair (spread
leg, payment/reset frequencies, reset lag, calendars) next to `FxQuote`; an MTM-swap pricer whose
per-period notionals use forward FX from the two curves.

## 4b. Currencies with no local rates market (non-G10)

No IRS market; the derivatives market is FX forwards/swaps/NDFs only. The group has **one discounter,
one link, and no projection curves**:

```python
brl = YieldCurveGroup()
brl.add(brl_disc, funding_names=["BRL.USDSTDCSA"], collateral=ForYc(usd, "USD.STDCSA"))
```

`brl_disc = usd_stdcsa + fx_implied_spread`: a composite on the shared USD object, the spread solved so
model forwards match the full strip of point quotes. Consequences:

- the projection map is empty; a trade resetting off a local index raises a clear error;
- no `IndexFamily` is registered for the currency;
- `default_funding` is the single discounter automatically;
- bumping USD SOFR moves the BRL discounter; the implied-spread block is owned by the BRL key
  (market-wide `leaf_owner`).

Points are quoted in absolute price units, so `F/S = 1 + points/S`: the calibration input uses the spot
level, and calibration and valuation must use the same `S` (the group's `fx_rate`); a mismatch is a bug.

## 5. Worked example: the USD set including FTP

The [FTP chain test](../packages/finance/src/quant_toolkit/finance/tests/unit/pricing/calibration/test_ftp_chain.py)
builds SOFR, UST and FTP in sequence. The table shows how those curves can share
a market with additional projection and collateral curves. Apply arithmetic to
`market[key].zero_curve`, then register the result under the new key.

| Curve | Built as | Role | Projection name | Discount name |
|---|---|---|---|---|
| SOFR | base | Both | `USD.SOFR.1D` | `USD.STDCSA` |
| Fed Funds | `sofr + spread` | Both | `USD.FEDFUND.1D` | `USD.FEDFUND` |
| CME basis | `sofr + basis` | Discount | | `USD.CMECSA` |
| UST | `sofr + ASW spread` | Both | `USD.UST-OTR.1D` | `USD.UST-OTR` |
| FTP | `ust + credit spread` | Projection | `USD.XXX-FTP.1D` | |

All spreads are composites over shared objects (`CompositeCurve`, nesting allowed), so:

- bump SOFR → moves SOFR, Fed Funds, CME, UST, FTP;
- bump the UST ASW spread → moves UST and FTP, not SOFR;
- bump the FTP credit spread → moves FTP only;
- `ln DF_ftp = ln DF_sofr + ln DF_ust_spread + ln DF_ftp_spread`: spreads are exactly additive in
  continuous space.

The `UST-OTR` and `XXX-FTP` families use an overnight tenor. The UST projection
key lets `RateGenerator` use Act/360 when comparing the UST and SOFR curves.
`XXX-FTP` is a placeholder for a bank's funds-transfer-pricing index.

`spread_helper` builds one `BasisSwap` receiving the target index and paying the
reference index plus an additive spread. For these matching schedules and day counts,
the par spread equals the difference between the two par swap rates. This is an asset-swap
proxy. Direct calibration to bond prices would also need settlement, accrued interest
and price/yield analytics. `SpreadHelper` is supported in calibration but still needs
a template Jacobian implementation for quote risk.

## 6. Rate spreads

```python
rg = RateGenerator(market)
rg.simple_rate("USD.XXX-FTP.1D", starts, ends)
rg.spread("USD.XXX-FTP.1D", over="USD.UST-OTR.1D", starts=starts, ends=ends, day_count=None)
```

`spread` subtracts two simple rates on the same day count. It defaults to the first curve’s index convention. Pass `day_count` explicitly for a discount key. For projected windows the equivalent calculation in continuous rates is given below.

1. Continuous forward rate of each curve over the window (Act/365 clock, as `continuous_forward_rate`).
   `s_c = r_c(curve) - r_c(over)` is exact because log-DFs add.
2. To report in a convention (simple on a day count), convert **each full rate** and subtract:
   `r_conv(x) = (exp(x * dt_cont) - 1) / tau`, `spread_conv = r_conv(r_c_curve) - r_conv(r_c_over)`.
   Converting `s_c` alone drops the `r_over * tau` cross term and is wrong.
3. Both keys must be in one currency (a cross-currency spread means nothing without FX).
4. Past windows need fixings on both curves, so `over` must be a projection key for realised windows; a
   discount-name `over` is allowed for windows at or after the origin only.

The market-quoted FTP spread is **not** this quantity. It is a spread of bank-issued debt over UST
yields (a bond/par-style quantity). For now the FTP and UST legs come from ASW spreads, an
annuity-weighted par quantity that belongs to calibration (`par_swap_rate`-style), not to
`RateGenerator`. `spread` above answers "how far apart are two curves over a window"; both are needed.

## 7. Remaining design work

- Resolve whether builders should inherit the group's `default_funding` when callers omit `funding_id`.
- Implement and validate the FX extensions in section 4.
- Preserve shared curve identities when serializing a market snapshot.
- Revisit FTP calibration with bank and corporate bonds after the
  [Treasury analytics](risk_and_engine_design.md) are available.
