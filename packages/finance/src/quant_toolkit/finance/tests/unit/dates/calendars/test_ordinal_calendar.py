"""OrdinalCalendar: parity with numpy's busday functions, range errors, and cache invalidation."""
import dataclasses

import numpy as np

from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.dates import BDC, Calendars, Date
from quant_toolkit.finance.dates.calendars.calendar import StaticCalendar
from quant_toolkit.finance.dates.calendars.ordinal import CalendarRangeError, OrdinalCalendar
from quant_toolkit.finance.dates.utils.impl import np_based

NP_ROLL = {
    BDC.Following: "following",
    BDC.Preceding: "preceding",
    BDC.ModifiedFollowing: "modifiedfollowing",
    BDC.ModifiedPreceding: "modifiedpreceding",
}
CALENDARS = ("no_holidays", "us_sifma", "us_fed", "us_nyse", "us_fed+us_nyse")


def _dates(n: int = 4000, seed: int = 11) -> np.ndarray:
    """Random dates well inside the window, so rolling and advancing stay in range."""
    ords = np.random.default_rng(seed).integers(365 * 5, 365 * 125, n)
    return ords.view("datetime64[D]")


class _RegisteredCalendars(UnitTest):
    """Other tests clear the registry; ``Calendars()`` re-creates the singleton with the built-ins."""

    def setUp(self):
        Calendars()


class TestOrdinalParity(_RegisteredCalendars):
    """Every result equals numpy's own busday function on the same calendar."""

    def test_is_good_bd_matches_numpy(self):
        dt = _dates()
        for name in CALENDARS:
            cal = Calendars.get(name)
            np.testing.assert_array_equal(cal.ordinal.is_good_bd(dt), np.is_busday(dt, busdaycal=cal.np_calendar), name)

    def test_adjust_matches_numpy_for_every_convention(self):
        dt = _dates()
        for name in CALENDARS:
            cal = Calendars.get(name)
            for bdc, roll in NP_ROLL.items():
                expected = np.busday_offset(dt, 0, roll=roll, busdaycal=cal.np_calendar)
                np.testing.assert_array_equal(cal.ordinal.adjust_date(dt, bdc), expected, f"{name} {bdc.name}")

    def test_add_business_days_matches_numpy(self):
        dt = _dates(1500)
        for name in CALENDARS:
            cal = Calendars.get(name)
            for bdc, roll in NP_ROLL.items():
                for days in (-9, -5, -2, -1, 0, 1, 2, 3, 10):
                    expected = np.busday_offset(dt, days, roll=roll, busdaycal=cal.np_calendar)
                    got = cal.ordinal.add_bdays(dt, days, bdc)
                    np.testing.assert_array_equal(got, expected, f"{name} {bdc.name} {days}")

    def test_no_adjustment_is_identity_and_calendar_days(self):
        dt = _dates(50)
        cal = Calendars.get("us_sifma").ordinal
        np.testing.assert_array_equal(cal.adjust_date(dt, BDC.NoAdjustment), dt)
        np.testing.assert_array_equal(cal.add_bdays(dt, 3, BDC.NoAdjustment), dt + 3)

    def test_non_default_weekend(self):
        """A Friday/Saturday weekend, to rule out any hard-wired Saturday/Sunday."""
        cal = StaticCalendar(name="test_fri_sat", week_mask="1110011")
        dt = _dates(1000)
        for bdc, roll in NP_ROLL.items():
            np.testing.assert_array_equal(
                cal.ordinal.add_bdays(dt, 4, bdc), np.busday_offset(dt, 4, roll=roll, busdaycal=cal.np_calendar)
            )

    def test_scalar_in_scalar_out(self):
        cal = Calendars.get("us_sifma")
        out = np_based.add_business_days(np.datetime64("2025-01-02"), 5, BDC.Following, "us_sifma")
        self.assertIsInstance(out, np.datetime64)
        self.assertEqual(out, np.datetime64("2025-01-09"))
        self.assertIsInstance(cal.ordinal.is_good_bd(np.datetime64("2025-12-25")), np.bool_)
        self.assertFalse(cal.ordinal.is_good_bd(np.datetime64("2025-12-25")))
        adjusted = np_based.adjust_date(np.datetime64("2025-08-30"), BDC.ModifiedFollowing, "us_sifma")
        self.assertIsInstance(adjusted, np.datetime64)
        self.assertEqual(adjusted, np.datetime64("2025-08-29"))

    def test_empty_array(self):
        out = np_based.add_business_days(np.array([], dtype="datetime64[D]"), 2, BDC.Following, "us_sifma")
        self.assertEqual(out.shape, (0,))
        self.assertEqual(out.dtype, np.dtype("datetime64[D]"))


class TestOrdinalRange(_RegisteredCalendars):

    def test_date_outside_window_raises(self):
        cal = Calendars.get("no_holidays").ordinal
        for dt in ("1969-12-31", "2101-01-01"):
            with self.assertRaises(CalendarRangeError):
                cal.is_good_bd(np.datetime64(dt))
            with self.assertRaises(CalendarRangeError):
                cal.adjust_date(np.datetime64(dt), BDC.Following)

    def test_roll_leaving_the_window_raises_not_wraps(self):
        # 1970-01-01 is a holiday on rule-set calendars: Preceding has nothing before it in the window
        cal = Calendars.get("us_sifma").ordinal
        with self.assertRaises(CalendarRangeError):
            cal.adjust_date(np.datetime64("1970-01-01"), BDC.Preceding)
        with self.assertRaises(CalendarRangeError):
            cal.add_bdays(np.datetime64("1970-01-06"), -10, BDC.Following)
        with self.assertRaises(CalendarRangeError):
            cal.add_bdays(np.datetime64("2100-12-30"), 10, BDC.Following)

    def test_one_bad_element_raises_for_the_array(self):
        dt = np.array(["2025-01-02", "1960-01-01"], dtype="datetime64[D]")
        with self.assertRaises(CalendarRangeError):
            np_based.is_good_bd(dt, "us_sifma")

    def test_other_datetime_unit_is_refused(self):
        with self.assertRaises(TypeError):
            np_based.is_good_bd(np.array(["2025-01-02"], dtype="datetime64[ns]"), "us_sifma")

    def test_custom_window(self):
        cal = Calendars.get("no_holidays")
        small = OrdinalCalendar(cal.np_calendar, np.datetime64("2025-01-01"), np.datetime64("2026-01-01"))
        self.assertEqual(small.add_bdays(np.datetime64("2025-03-03"), 5, BDC.Following), np.datetime64("2025-03-10"))
        with self.assertRaises(CalendarRangeError):
            small.is_good_bd(np.datetime64("2026-01-01"))
        with self.assertRaises(ValueError):
            OrdinalCalendar(cal.np_calendar, np.datetime64("2026-01-01"), np.datetime64("2025-01-01"))


class TestOrdinalCalendarObject(_RegisteredCalendars):

    def test_tables_are_read_only(self):
        cal = Calendars.get("us_sifma").ordinal
        for table in (cal.good, cal.bd_days, cal.bd_before):
            with self.assertRaises(ValueError):
                table[0] = table[0]

    def test_built_once_per_calendar(self):
        cal = Calendars.get("us_sifma")
        self.assertIs(cal.ordinal, cal.ordinal)

    def test_holiday_changes_rebuild_the_tables(self):
        cal = StaticCalendar(name="test_mutable", week_mask="1111100")
        before = cal.ordinal
        day = np.datetime64("2025-03-05")  # a Wednesday
        self.assertTrue(before.is_good_bd(day))
        cal.add_holidays(Date(2025, 3, 5))
        self.assertIsNot(cal.ordinal, before)
        self.assertFalse(cal.ordinal.is_good_bd(day))
        cal.remove_holidays(Date(2025, 3, 5))
        self.assertTrue(cal.ordinal.is_good_bd(day))

    def test_combined_calendar_is_a_new_object_with_the_union_of_holidays(self):
        a, b = Calendars.get("us_fed"), Calendars.get("us_nyse")
        combined = Calendars.get("us_fed+us_nyse").ordinal
        dt = _dates()
        np.testing.assert_array_equal(combined.is_good_bd(dt), a.ordinal.is_good_bd(dt) & b.ordinal.is_good_bd(dt))

    def test_table_cache_is_not_part_of_calendar_equality(self):
        fields = {f.name: f for f in dataclasses.fields(StaticCalendar)}
        self.assertFalse(fields["_ordinal"].compare)


class TestRollBytemap(_RegisteredCalendars):
    """The per-convention roll tables are signed bytes, built lazily, with a sentinel at the window edges."""

    def test_tables_are_signed_bytes_one_per_day(self):
        cal = Calendars.get("us_sifma").ordinal
        for bdc in NP_ROLL:
            table = cal._delta(bdc)
            self.assertEqual(table.dtype, np.dtype(np.int8))
            self.assertEqual(table.shape, (cal.hi - cal.lo,))
            self.assertFalse(table.flags.writeable)

    def test_built_on_first_use_only(self):
        cal = OrdinalCalendar(Calendars.get("no_holidays").np_calendar)
        self.assertEqual(cal._deltas, {})
        cal.adjust_date(np.datetime64("2025-03-01"), BDC.Following)
        self.assertEqual(set(cal._deltas), {BDC.Following})

    def test_business_days_never_roll(self):
        cal = Calendars.get("us_sifma").ordinal
        for bdc in NP_ROLL:
            self.assertTrue((cal._delta(bdc)[cal.good] == 0).all())

    def test_roll_off_either_end_of_a_small_window_raises(self):
        # window 2025-01-04 (Saturday) to 2025-02-01 (Saturday): the first and last days are not business days
        cal = OrdinalCalendar(Calendars.get("no_holidays").np_calendar, np.datetime64("2025-01-04"),
                              np.datetime64("2025-02-02"))
        sat_first, sat_last = np.datetime64("2025-01-04"), np.datetime64("2025-02-01")
        with self.assertRaises(CalendarRangeError):
            cal.adjust_date(sat_first, BDC.Preceding)  # nothing before it in the window
        with self.assertRaises(CalendarRangeError):
            cal.adjust_date(sat_last, BDC.Following)  # nothing after it in the window
        self.assertEqual(cal.adjust_date(sat_first, BDC.Following), np.datetime64("2025-01-06"))
        self.assertEqual(cal.adjust_date(sat_last, BDC.Preceding), np.datetime64("2025-01-31"))

    def test_modified_conventions_at_the_window_edge_match_numpy_where_defined(self):
        np_cal = Calendars.get("us_sifma").np_calendar
        cal = OrdinalCalendar(Calendars.get("us_sifma").np_calendar, np.datetime64("2025-01-01"),
                              np.datetime64("2025-12-31"))
        days = np.arange(np.datetime64("2025-01-03"), np.datetime64("2025-12-29"), dtype="datetime64[D]")
        for bdc, roll in NP_ROLL.items():
            np.testing.assert_array_equal(
                cal.adjust_date(days, bdc), np.busday_offset(days, 0, roll=roll, busdaycal=np_cal)
            )

    def test_calendar_too_sparse_for_a_byte_is_refused(self):
        mondays = np.datetime64("2025-01-06") + 7 * np.arange(130)
        sparse = StaticCalendar(name="test_sparse", week_mask="1000000",
                                holidays={Date.from_numpy(d) for d in mondays})
        with self.assertRaises(ValueError):
            sparse.ordinal.adjust_date(np.datetime64("2025-01-07"), BDC.Following)
