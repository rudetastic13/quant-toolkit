"""Test calendars singleton"""
import pytest
from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.dates.calendars import Calendars
from quant_toolkit.finance.dates.calendars.calendar import StaticCalendar

# calendars registered when the singleton is built: no holidays plus the US rule sets
BUILTIN = ["no_holidays", "all_days", "us_fed", "us_nyse", "us_sifma", "us_cme_treasury_futures"]

@pytest.mark.datemath
class TestCalendars(UnitTest):

    def test_calendars_ctor(self):
        """Test building of calendars and show the singleton pattern is respected"""
        self.assertNotEqual(Calendars._calendars, {}) # built-in calendars are loaded
        calendars = Calendars()
        self.assertListEqual(list(Calendars._calendars.keys()), BUILTIN)
        self.assertListEqual(list(calendars._calendars.keys()), BUILTIN)
        other_calendars = Calendars()
        self.assertEqual(id(calendars), id(other_calendars))
        Calendars.clear()

    def test_list_calendars(self):
        """Test listing of calendars registered"""
        calendars = Calendars()
        self.assertListEqual(calendars.list_calendars(), BUILTIN)
        Calendars.clear()

    def test_get(self):
        """Test getting of 1 calendar"""
        calendars = Calendars()
        self.assertEqual(calendars.get("no_holidays").name, "no_holidays")
        Calendars.clear()

    def test_register(self):
        """Test the registry works as expected"""
        calendars = Calendars()
        other_cal = StaticCalendar(name="carlos", week_mask="1111000")
        calendars.register(other_cal)
        self.assertListEqual(calendars.list_calendars(), BUILTIN + ["carlos"])
        Calendars.clear()

    def test_get_combination(self):
        """Testing the getter but with combo calendars"""
        calendars = Calendars()
        other_cal = StaticCalendar(name="carlos", week_mask="1111000")
        calendars.register(other_cal)
        combo_cal = calendars.get("carlos+no_holidays")
        self.assertEqual(combo_cal.name, "carlos+no_holidays")
        combo_cal = calendars.get("no_holidays+carlos")
        self.assertEqual(combo_cal.name, "carlos+no_holidays")
        Calendars.clear()



