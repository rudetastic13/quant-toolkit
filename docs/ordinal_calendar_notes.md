# Ordinal calendar: notes and next research

Working notes, Dec 2026. Numbers are from an Apple-silicon Mac, 3,700-date arrays, best of repeated runs.

## Built

`dates/calendars/ordinal.py`: `OrdinalCalendar`, reached through `StaticCalendar.ordinal`. `np_based.is_good_bd`,
`adjust_date` and `add_business_days` run on it. Tests: `tests/unit/dates/calendars/test_ordinal_calendar.py`.

- **Date = ordinal** (days since 1970-01-01). A `datetime64[D]` is `.view(np.int64)`, so no conversion.
- **Window** 1970-01-01 to 2100-12-31, the horizon the rule-set calendars generate holidays over. Out of window raises
  `CalendarRangeError`; nothing wraps or clips.
- **Tables per calendar:** `good` (bool), `bd_days` (ordinal of the k-th business day), `bd_before` (business days
  strictly before each ordinal). About 0.7 MB, read-only, built once, reset when holidays change.
- **Roll = bytemap.** One signed byte per day per convention: how many days to move. `adjust(o) = o + delta[o]`. Month
  rule of the modified conventions is baked in at build. `-128` marks a roll that leaves the window. Built lazily,
  48 KB each.
- **Add n business days** = `bd_days[bd_before[roll(o)] + n]`.
- A date array must be `datetime64[D]` (other units raise `TypeError`).

| Call | numpy `busday_*` | ordinal tables | + bytemap (now) |
|---|---|---|---|
| `is_good_bd` | 87 µs | 5 µs | 5 µs |
| `adjust` Following | 152 µs | 15 µs | 8 µs |
| `adjust` Modified Following | 169 µs | 29 µs | 8 µs |
| add 2 business days | 359 µs | 24 µs | 17 µs |

Compile of a 1,000-swap book: 842 ms before, about 580 ms now. The remaining time is not calendar work.

## What did not help

- **Reusing output buffers** (`ArrayBuffer`, `out=`): no change at 4k elements, 67% faster at 1M+. Matters for the
  observation grid, not for calendar calls. `np.take` is about 3x slower than fancy indexing here.
- **Cutting validation:** a range check is about 1 µs once done as one pass (`view(uint64).max()`). The cost was bool
  arithmetic and chained gathers, not the checks.
- **Per-convention tables of adjusted dates:** faster than the gather chain but 8x the memory of the bytemap, which
  matched it.
- **A one-day-advance byte table:** only the grid builder adds one business day, and the grid rewrite makes it index
  arithmetic.

## Research: day counts

Scratch test only, nothing integrated (`/private/tmp/.../scratchpad/daycount_bench.py` is not kept; redo it).

- **30E/360 is linear:** `days = K[end] - K[start]` with `K(o) = 360*y + 30*m + min(d, 30)`. Two gathers, one
  subtract, bit-identical to today's `period_fractions(Thirty360)`.
- 3,700 periods: current 517 µs; y/m/d `uint8` tables 34 µs; `K` table 9.6 µs. `K` is 191 KB int32, y/m/d bytes are
  144 KB. Both are calendar-independent: one shared copy.
- Pair-dependent conventions (US 30/360, 30E/360 ISDA with the end-of-February rule) cannot be a difference of one
  number. Use the byte tables plus `np.where`.
- **Today's `Thirty360` already computes the Eurobond form** (see `risk_and_engine_design.md` §3.1). The `K` result
  matches that, so a correct US 30/360 needs the byte-table version.
- To do: Act/Act ISDA via a year-start ordinal table; Act/Act ICMA reference periods; range checks on the day-count
  gathers; decide where the tables live (next to `month_id`, shared).

## Research: batching

- Compile profile (1,000 swaps, 2,000 legs): `build_payment_schedule` about 190 µs per leg, calendar about 45 µs of it.
  The rest is per-call Python and small-array overhead.
- Idea: take all legs' dates in one call (flatten and `reduceat`, as elsewhere in the repo): adjust, payment delay,
  period fractions across the whole book.
- Further: a compiled per-leg schedule builder (Numba or C++) that takes the tables as plain arrays. `_core` already
  has schedule generation.
- To do: measure what share of the remaining compile is per-call overhead; check how many legs share a schedule
  (cache by inputs); `compile_portfolio` (about 190 ms) is its own loop.
- Open decision: Numba vs pybind for the compiled builder. Startup measured at about 2 s cold, 0.5 s warm for Numba
  here; Windows and Excel untested.

## Research: observation grid

- **Prototype** (scratch `prefix_proto.py`, not kept): compounding over a business-day range as a prefix sum of
  `log1p(r_j w_j)`. Matches the repo's row grid to about 5e-15 for plain, ISDA lookback, observation shift, lockout, and
  lookback plus lockout, over 7,145 periods and 437,635 rows.
- **A period is an index range** `[i0, i1)` into `bd_days`. Rows are slices; Act/360 weights are `np.diff(bd_days)`;
  lookback is an index shift; lockout clamps the index. Nothing per row needs storing.
- **Edge found:** a lockout longer than the period (one-day stub). The cutoff falls before the period; clamp the normal
  range and the frozen tail to the period. The repo's grid handles it.
- **Zero-length periods are common:** about 3% of random swaps. The row grid's `offsets` pointed past the last row on
  those. Dedup after adjustment goes first (see the schedule design in `schedules/README.md`).
- **Memory:** 1,000 swaps give 3.7M rows; `KernelInputs` 93 MB, Numba program arrays 186 MB, about 500 MB extra RSS in
  prepare. An index-range grid is `O(periods)`.
- **Not shared across trades:** inclusive spread and per-fixing index floors (they sit inside the compounding).
- **Not tested:** projected rates from a curve, the adjoint (reverse cumulative-sum scatter), term sub-periods,
  boundaries that are not business days, past fixings, speed against the real engine.
- **NII:** monthly windows read the prefix growth at mapped business-day indices, `N * (G[i1] - G[i0])`. Pseudo dates
  map to real dates first, so no row is split. Linear by days inside coarse rows. Open: caps and floors, exclusive
  spread, amortising notional.
- To do: curve-driven prototype with gradient against `_execute`; then the `ObservationSchedule` descriptor.

## Smaller items

- `StaticCalendar.__eq__` raises: `_holidays_arr` is a numpy array that is compared as a field.
- `BDC["MF"]` fails in the helper, so the docstring examples that use `"MF"` do not work.
- `Calendars.clear()` in some tests empties the registry; tests need `Calendars()` first.
- Calendar `+` could build the table as `good_a & good_b` instead of merging holiday sets.
- Window is fixed per calendar. Make it configurable if anything needs dates outside 1970 to 2100.
