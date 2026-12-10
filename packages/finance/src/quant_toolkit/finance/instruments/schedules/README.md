# Schedules: payment and observation

A floating or fixed leg needs two date grids. They are separate objects and the leg works with both.

| Object | Answers | One row per |
|---|---|---|
| `PaymentSchedule` | When does interest accrue and when is it paid? | accrual period |
| `ObservationSchedule` | Which rate(s) are read for each accrual period, and with what weight? | fixing (one or more per accrual period) |

The two are joined by `offsets`: `offsets[p]` is the index of the first observation row of accrual period `p`; the
period ends where the next one begins (or at the last row). Fixed legs have no observation schedule.

> **Status.** The split is not built yet. Today both live in `PaymentSchedule`: the observation rows are
> `PaymentSchedule.observations` (an `ObservationGrid`, built by `build_payment_schedule(..., build_observations=True)`)
> and single-fixing windows are `reset_starts` / `reset_ends`. The examples below run against that API. After the split
> `reset_*` becomes `fixing_*` and the grid becomes `ObservationSchedule`; the dates in the examples do not change.
> See [Planned changes](#planned-changes).

## PaymentSchedule

Arrays, one entry per accrual period (N periods):

| Field | Type | Meaning |
|---|---|---|
| `accrual_starts`, `accrual_ends` | `datetime64[D]` | Accrual period (ISDA: Calculation Period), business-day adjusted. |
| `payment_dates` | `datetime64[D]` | Accrual end, adjusted, plus `payment_delay`. |
| `period_fracs` | `float64` | Day count fraction of the accrual period under the leg's day count. |

Built by `build_payment_schedule(effective, maturity, frequency, day_count_method, bdc, calendar, ...)`. Optional
arguments: `roll`, `direction`, `first_regular` / `last_regular` (stubs), `payment_delay`, `adjust_endpoints`.
Notional is contract data on the leg, not part of the schedule.

Used by: the compiler (payment dates, period fractions, accrual windows), the notional profile
(`amortization.py`), and the observation builder (accrual boundaries).

### Examples

```python
from quant_toolkit.finance.dates import Date, Term, Frequency, DayCountMethod, BDC, Roll
from quant_toolkit.finance.dates.enums import FixingType
from quant_toolkit.finance.instruments.schedules import build_payment_schedule
from quant_toolkit.finance.instruments.schedules.observation import LookbackStyle

A360 = DayCountMethod.Actual360

def show(ps):
    for i in range(ps.n_periods):
        print(ps.accrual_starts[i], ps.accrual_ends[i], ps.payment_dates[i], f"{ps.period_fracs[i]:.6f}")
```

Quarterly, Modified Following, payment two business days after accrual end:

```python
ps = build_payment_schedule(Date(2026, 1, 15), Date(2027, 1, 15), Frequency.Quarterly, A360,
                            BDC.ModifiedFollowing, "no_holidays", payment_delay=Term.from_str("2BD"))
show(ps)
```
```
# accrual_start accrual_end payment_date frac
2026-01-15 2026-04-15 2026-04-17 0.250000
2026-04-15 2026-07-15 2026-07-17 0.252778
2026-07-15 2026-10-15 2026-10-19 0.255556
2026-10-15 2027-01-15 2027-01-19 0.255556
```

Short front stub (first regular date is 15 Apr; the first period is 10 Feb to 15 Apr):

```python
ps = build_payment_schedule(Date(2026, 2, 10), Date(2027, 1, 15), Frequency.Quarterly, A360,
                            BDC.ModifiedFollowing, "no_holidays", first_regular=Date(2026, 4, 15))
show(ps)
```
```
2026-02-10 2026-04-15 2026-04-15 0.177778
2026-04-15 2026-07-15 2026-07-15 0.252778
2026-07-15 2026-10-15 2026-10-15 0.255556
2026-10-15 2027-01-15 2027-01-15 0.255556
```

End-of-month roll, 30/360. 31 Jan 2026 is a Saturday, so Modified Following moves the first date back to Friday 30 Jan:

```python
ps = build_payment_schedule(Date(2026, 1, 31), Date(2026, 7, 31), Frequency.Monthly, DayCountMethod.Thirty360,
                            BDC.ModifiedFollowing, "no_holidays", roll=Roll.EOM)
show(ps)
```
```
2026-01-30 2026-02-27 2026-02-27 0.075000
2026-02-27 2026-03-31 2026-03-31 0.091667
2026-03-31 2026-04-30 2026-04-30 0.083333
2026-04-30 2026-05-29 2026-05-29 0.080556
2026-05-29 2026-06-30 2026-06-30 0.086111
2026-06-30 2026-07-31 2026-07-31 0.083333
```

## ObservationSchedule

Arrays, one entry per observation row (M rows over all N accrual periods), plus `offsets` (N):

| Field | Meaning | ISDA term |
|---|---|---|
| `interest_starts`, `interest_ends` | The days the row accrues interest for. The rows of a period tile it exactly. | Calculation Period, split at each Applicable Business Day |
| `fixing_starts`, `fixing_ends` | The window the rate is read from. | the Observation Day's rate, after Lookback / Observation Period Shift / Lockout |
| `weights` | Day count fraction applied to the row's rate. | the `n_i / N` factor |
| `offsets` | First row of each accrual period. | |

Interest and fixing windows are equal until Lookback, Observation Period Shift or Lockout moves the fixing window.
A day that is not an Applicable Business Day takes the rate of the preceding business day, so a Friday row spans
the weekend and carries three days of weight.

Used by: the compiler, which copies the rows of every compounded or averaged period into the kernel inputs, and
the engines, which project one rate per row and reduce each period with `reduceat` over `offsets`. The grid does not
depend on the valuation date, so a compiled program reprices on any date; rows whose fixing window starts before
the origin read history instead of the curve.

### Compounding methods

All three act on the daily rows (`reset_frequency=Frequency.Daily`, Applicable Business Days from the observation
calendar). `n` is the shift or lockout length in business days.

| Method | `rate_lookback` / `rate_lockout` / `lookback_style` | Fixing window | Weight |
|---|---|---|---|
| OIS Compounding | none | the day itself | real days to the next business day |
| Compounding with Lookback | `rate_lookback=n`, `LookbackStyle.Lookback` (default) | the day shifted back `n` business days | real days of the Calculation Period |
| Compounding with Observation Period Shift | `rate_lookback=n`, `LookbackStyle.ObservationShift` | the day shifted back `n` business days | days of the shifted Observation Period |
| Compounding with Lockout | `rate_lockout=n` | the day, but frozen from the Lockout date to the period end | real days |

Lockout: the rate on the last `n - 1` business days is frozen at the cutoff, so the cutoff day's rate is used `n` times in
total (`n = 1` freezes nothing). Locked rows keep their own weights and are never merged.

### Examples

A helper that prints the observation rows of one period, Wed 10 Jun to Wed 24 Jun 2026 (one weekend):

```python
def obs(title, eff, mat, freq=Frequency.Once, **kw):
    ps = build_payment_schedule(eff, mat, freq, A360, BDC.Following, "no_holidays", build_observations=True, **kw)
    g = ps.observations
    print(f"{title}: rows={g.n_obs} offsets={g.offsets.tolist()} sum(w)={g.weights.sum():.6f}")
    for i in range(g.n_obs):
        print(g.interest_starts[i], g.interest_ends[i], "|", g.fixing_starts[i], g.fixing_ends[i], "|", f"{g.weights[i]:.6f}")

e, m = Date(2026, 6, 10), Date(2026, 6, 24)
```

**OIS Compounding.** Fixing window equals interest window; Friday carries three days.

```python
obs("daily", e, m, reset_frequency=Frequency.Daily)
```
```
daily: rows=10 offsets=[0] sum(w)=0.038889
2026-06-10 2026-06-11 | 2026-06-10 2026-06-11 | 0.002778
2026-06-11 2026-06-12 | 2026-06-11 2026-06-12 | 0.002778
2026-06-12 2026-06-15 | 2026-06-12 2026-06-15 | 0.008333
2026-06-15 2026-06-16 | 2026-06-15 2026-06-16 | 0.002778
2026-06-16 2026-06-17 | 2026-06-16 2026-06-17 | 0.002778
2026-06-17 2026-06-18 | 2026-06-17 2026-06-18 | 0.002778
2026-06-18 2026-06-19 | 2026-06-18 2026-06-19 | 0.002778
2026-06-19 2026-06-22 | 2026-06-19 2026-06-22 | 0.008333
2026-06-22 2026-06-23 | 2026-06-22 2026-06-23 | 0.002778
2026-06-23 2026-06-24 | 2026-06-23 2026-06-24 | 0.002778
```

**Compounding with Lookback, 2 days.** The fixing window moves back two business days. The weight stays with the
real day, so the Friday weight is still on the 12th and 19th, while the rate read on those rows comes from other days.

```python
obs("lookback 2", e, m, reset_frequency=Frequency.Daily, rate_lookback=2)
```
```
lookback 2: rows=10 offsets=[0] sum(w)=0.038889
2026-06-10 2026-06-11 | 2026-06-08 2026-06-09 | 0.002778
2026-06-11 2026-06-12 | 2026-06-09 2026-06-10 | 0.002778
2026-06-12 2026-06-15 | 2026-06-10 2026-06-11 | 0.008333
2026-06-15 2026-06-16 | 2026-06-11 2026-06-12 | 0.002778
2026-06-16 2026-06-17 | 2026-06-12 2026-06-15 | 0.002778
2026-06-17 2026-06-18 | 2026-06-15 2026-06-16 | 0.002778
2026-06-18 2026-06-19 | 2026-06-16 2026-06-17 | 0.002778
2026-06-19 2026-06-22 | 2026-06-17 2026-06-18 | 0.008333
2026-06-22 2026-06-23 | 2026-06-18 2026-06-19 | 0.002778
2026-06-23 2026-06-24 | 2026-06-19 2026-06-22 | 0.002778
```

**Compounding with Observation Period Shift, 2 days.** The weight moves with the rate: the three-day weight
sits on the row that reads the Friday-to-Monday window.

```python
obs("observation shift 2", e, m, reset_frequency=Frequency.Daily, rate_lookback=2,
    lookback_style=LookbackStyle.ObservationShift)
```
```
observation shift 2: rows=10 offsets=[0] sum(w)=0.038889
2026-06-10 2026-06-11 | 2026-06-08 2026-06-09 | 0.002778
2026-06-11 2026-06-12 | 2026-06-09 2026-06-10 | 0.002778
2026-06-12 2026-06-15 | 2026-06-10 2026-06-11 | 0.002778
2026-06-15 2026-06-16 | 2026-06-11 2026-06-12 | 0.002778
2026-06-16 2026-06-17 | 2026-06-12 2026-06-15 | 0.008333
2026-06-17 2026-06-18 | 2026-06-15 2026-06-16 | 0.002778
2026-06-18 2026-06-19 | 2026-06-16 2026-06-17 | 0.002778
2026-06-19 2026-06-22 | 2026-06-17 2026-06-18 | 0.002778
2026-06-22 2026-06-23 | 2026-06-18 2026-06-19 | 0.002778
2026-06-23 2026-06-24 | 2026-06-19 2026-06-22 | 0.008333
```

**Compounding with Lockout, 2 days.** The last business day is 23 Jun, so the cutoff is 22 Jun and the final row
reads 22 Jun again.

```python
obs("lockout 2", e, m, reset_frequency=Frequency.Daily, rate_lockout=2)
```
```
lockout 2: rows=10 offsets=[0] sum(w)=0.038889
...
2026-06-22 2026-06-23 | 2026-06-22 2026-06-23 | 0.002778
2026-06-23 2026-06-24 | 2026-06-22 2026-06-23 | 0.002778
```
(rows 1 to 8 are the same as the daily example)

### Term sub-periods

`reset_frequency` can be a tenor inside the accrual period. Each row is then one sub-period and its fixing window
is the whole sub-period. Quarterly accrual with monthly sub-periods:

```python
obs("quarterly / monthly", Date(2026, 1, 15), Date(2026, 7, 15), Frequency.Quarterly, reset_frequency=Frequency.Monthly)
```
```
quarterly / monthly: rows=6 offsets=[0, 3] sum(w)=0.502778
2026-01-15 2026-02-16 | 2026-01-15 2026-02-16 | 0.088889
2026-02-16 2026-03-16 | 2026-02-16 2026-03-16 | 0.077778
2026-03-16 2026-04-15 | 2026-03-16 2026-04-15 | 0.083333
2026-04-15 2026-05-15 | 2026-04-15 2026-05-15 | 0.083333
2026-05-15 2026-06-15 | 2026-05-15 2026-06-15 | 0.086111
2026-06-15 2026-07-15 | 2026-06-15 2026-07-15 | 0.083333
```
`offsets=[0, 3]`: period 0 is rows 0 to 2, period 1 is rows 3 to 5. A term sub-period grid defaults to
`ObservationShift` (a daily grid defaults to `Lookback`).

### One fixing per period

A term-rate coupon (or a compounded one whose reset equals its payment frequency) reads one window per
accrual period. With `reset_frequency` unset or equal to the payment frequency:

- **Arrears** reads the window of the accrual period itself.
- **Advance** reads the previous window; the first period reads a synthetic window one reset term before effective.

```python
for ft in (FixingType.Arrears, FixingType.Advance):
    ps = build_payment_schedule(Date(2026, 1, 15), Date(2026, 7, 15), Frequency.Quarterly, A360,
                                BDC.Following, "no_holidays", fixing_type=ft)
    print(ft.name)
    for i in range(ps.n_periods):
        print(" ", ps.accrual_starts[i], ps.accrual_ends[i], "<-", ps.reset_starts[i], ps.reset_ends[i])
```
```
Arrears
  2026-01-15 2026-04-15 <- 2026-01-15 2026-04-15
  2026-04-15 2026-07-15 <- 2026-04-15 2026-07-15
Advance
  2026-01-15 2026-04-15 <- 2025-10-15 2026-01-15
  2026-04-15 2026-07-15 <- 2026-01-15 2026-04-15
```

### Reset slower than payment

When the rate is held across several payment periods (pay monthly, reset quarterly), each payment period repeats
the enclosing fixing window:

```python
ps = build_payment_schedule(Date(2026, 1, 15), Date(2026, 7, 15), Frequency.Monthly, A360,
                            BDC.Following, "no_holidays", reset_frequency=Frequency.Quarterly)
for i in range(ps.n_periods):
    print(" ", ps.accrual_starts[i], ps.accrual_ends[i], "<-", ps.reset_starts[i], ps.reset_ends[i])
```
```
  2026-01-15 2026-02-16 <- 2026-01-15 2026-04-15
  2026-02-16 2026-03-16 <- 2026-01-15 2026-04-15
  2026-03-16 2026-04-15 <- 2026-01-15 2026-04-15
  2026-04-15 2026-05-15 <- 2026-04-15 2026-07-15
  2026-05-15 2026-06-15 <- 2026-04-15 2026-07-15
  2026-06-15 2026-07-15 <- 2026-04-15 2026-07-15
```
Repeated dates are de-duplicated when the engine projects.

### Frequency rules

| `reset_frequency` vs `frequency` | Rows |
|---|---|
| unset or equal | one per period, window = the accrual period (Arrears) or the previous one (Advance) |
| slower | one per period, repeating the enclosing reset window |
| faster | several per period; requires a compounded or averaged coupon (`build_observations=True`) |

Faster with `FixingType.Advance` is not implemented and raises `NotImplementedError`.

## Planned changes

1. **Split the types.** `PaymentSchedule` keeps only the four accrual/payment arrays. `ObservationSchedule` replaces
   `ObservationGrid` and absorbs `reset_starts` / `reset_ends` (one row per period for the single-fixing case, with
   fixing dates equal to the accrual dates under Arrears). `leg.payment_schedule()` and `leg.observation_schedule()`
   build them.
2. **Generation parameters on the payment schedule.** The observation builder regenerates a reset grid for term
   sub-periods and slower resets. That needs `effective`, `maturity`, `roll`, `direction`, the first/last regular
   dates and the protected endpoints, which cannot be recovered from adjusted dates. The payment schedule keeps them
   as one `spec` value so both schedules are built from the same inputs.
3. **One grid-generation helper** replacing the three copies of generate-and-adjust.
4. **Zero-length periods.** If two boundaries adjust to the same date (Saturday and Sunday under `Following`), the
   builder today keeps a period of zero length, and the compounding kernel needs at least one fixing per period.
   Drop consecutive duplicate boundaries after adjustment and require non-decreasing boundaries.
5. **`mergeable` per period.** A period whose fixing windows are contiguous and whose weights equal the Act/360
   projection length of each window telescopes to `DF(start) / DF(end)`. That covers daily OIS Compounding, Observation
   Period Shift and term sub-periods, and excludes Lookback with a shift, Lockout and repeated windows. The engine may
   collapse the future rows of a mergeable period to one row when the coupon has no per-fixing index floor or
   inclusive spread. Past fixings stay as rows.
6. **Accrual and payment adjustments separate** (`accrual_bdc` / `payment_bdc`, `accrual_calendar` /
   `payment_calendar`), needed for Treasuries (unadjusted accrual, payment on the next business day).
7. **Fixing calendar and day count from the index** instead of the accrual calendar and the leg's day count. The
   engines project over Act/360, so the builder should reject any other fixing day count until the engines carry a
   per-fixing projection length.
8. **SOFR conventions as data.** `definitions.py` registers every SOFR calendar as `no_holidays` with no payment delay.
   The correct calendar (SIFMA, Fed or USGS) and payment lag (1 or 2 business days) are not confirmed by the ARRC
   documents read so far; settle them from the ISDA definitions or the CCP rulebooks.
