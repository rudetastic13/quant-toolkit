"""Tests for the ConventionRegistry (families, then product conventions beside them) and the MarketConventions model."""
from dataclasses import FrozenInstanceError, replace

from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.dates import Term
from quant_toolkit.finance.dates.term.term_type import TermType
from quant_toolkit.finance.dates.enums import BDC, DayCountMethod, Frequency, Roll
from quant_toolkit.finance.instruments.enums import CouponType
from quant_toolkit.finance.conventions import ConventionRegistry, CurveKey, IndexFamily
from quant_toolkit.finance.instruments.conventions import (
    MATCH_TENOR,
    DepositConventions,
    FixedLegConventions,
    FloatLegConventions,
    FraConventions,
    MarketConventions,
    SwapConventions,
    frequency_for_tenor,
)


def _make_market(**index_overrides) -> MarketConventions:
    family = IndexFamily(
        currency="USD",
        name="TEST",
        day_count_method=DayCountMethod.Actual360,
        fixing_calendar="NYC",
        **index_overrides,
    )
    spot_lag = Term(2, TermType.BusinessDays)
    return MarketConventions(
        family=family,
        swap=SwapConventions(
            fixed_leg=FixedLegConventions(
                payment_frequency=Frequency.SemiAnnually,
                day_count_method=DayCountMethod.Thirty360,
                business_day_convention=BDC.ModifiedFollowing,
                roll_convention=Roll.EOM,
                pay_calendar="NYC",
            ),
            float_leg=FloatLegConventions(
                payment_frequency=Frequency.Quarterly,
                coupon_type=CouponType.GeometricAveraged,
                reset_frequency=Frequency.Daily,
                business_day_convention=BDC.ModifiedFollowing,
                roll_convention=Roll.EOM,
                pay_calendar="NYC",
            ),
            spot_lag=spot_lag,
            spot_calendar="NYC",
        ),
        deposit=DepositConventions(
            spot_lag=spot_lag, business_day_convention=BDC.ModifiedFollowing, calendar="NYC",
        ),
        fra=FraConventions(
            spot_lag=spot_lag, business_day_convention=BDC.ModifiedFollowing, calendar="NYC",
        ),
    )


class TestMarketConventions(UnitTest):

    def test_per_leg_conventions_differ(self):
        m = _make_market()
        self.assertEqual(m.swap.fixed_leg.payment_frequency, Frequency.SemiAnnually)
        self.assertEqual(m.swap.float_leg.payment_frequency, Frequency.Quarterly)
        self.assertEqual(m.swap.fixed_leg.day_count_method, DayCountMethod.Thirty360)

    def test_float_day_count_defaults_from_index(self):
        m = _make_market()
        self.assertIsNone(m.swap.float_leg.day_count_method)
        self.assertEqual(m.float_leg_day_count, DayCountMethod.Actual360)

    def test_float_day_count_explicit_wins_over_index(self):
        m = _make_market()
        float_leg = replace(m.swap.float_leg, day_count_method=DayCountMethod.ActualActual)
        m2 = replace(m, swap=replace(m.swap, float_leg=float_leg))
        self.assertEqual(m2.float_leg_day_count, DayCountMethod.ActualActual)

    def test_deposit_and_fra_day_counts_default_from_index(self):
        m = _make_market()
        self.assertEqual(m.deposit_day_count, DayCountMethod.Actual360)
        self.assertEqual(m.fra_day_count, DayCountMethod.Actual360)

    def test_coupon_type_is_a_convention(self):
        m = _make_market()
        self.assertEqual(m.swap.float_leg.coupon_type, CouponType.GeometricAveraged)

    def test_frozen(self):
        m = _make_market()
        with self.assertRaises(FrozenInstanceError):
            m.family = None
        with self.assertRaises(FrozenInstanceError):
            m.swap.fixed_leg.payment_frequency = Frequency.Annually

    def test_replace_returns_new_instance(self):
        m = _make_market()
        fixed = replace(m.swap.fixed_leg, payment_frequency=Frequency.Annually)
        self.assertEqual(fixed.payment_frequency, Frequency.Annually)
        self.assertEqual(m.swap.fixed_leg.payment_frequency, Frequency.SemiAnnually)

    def test_match_tenor_resolves_per_index(self):
        m = _make_market(tenors=("1M", "3M", "6M"))
        float_leg = replace(m.swap.float_leg, payment_frequency=MATCH_TENOR, reset_frequency=MATCH_TENOR)
        m2 = replace(m, swap=replace(m.swap, float_leg=float_leg))
        three = m2.index("3M")
        self.assertEqual(m2.float_leg_payment_frequency(three), Frequency.Quarterly)
        self.assertEqual(m2.float_leg_reset_frequency(three), Frequency.Quarterly)
        self.assertEqual(m2.float_leg_payment_frequency(m2.index("6M")), Frequency.SemiAnnually)
        # a fixed frequency is left alone
        self.assertEqual(m.float_leg_payment_frequency(m.index("3M")), Frequency.Quarterly)
        self.assertEqual(m.float_leg_reset_frequency(m.index("1M")), Frequency.Daily)

    def test_frequency_for_tenor(self):
        self.assertEqual(frequency_for_tenor(Term.from_str("12M")), Frequency.Annually)
        self.assertEqual(frequency_for_tenor(Term.from_str("1Y")), Frequency.Annually)
        with self.assertRaises(ValueError):
            frequency_for_tenor(Term.from_str("5M"))


class TestConventionRegistry(UnitTest):

    def _fresh_registry(self) -> ConventionRegistry:
        from quant_toolkit.common.registry import Registry
        return ConventionRegistry(families=Registry("TestFamilies"), conventions=Registry("TestConventions"))

    def test_a_family_is_enough_for_the_curve_layer(self):
        reg = self._fresh_registry()
        family = _make_market().family
        reg.register_family(family)
        self.assertIs(reg.family("USD.TEST.1D"), family)
        self.assertIs(reg.family("usd.test"), family)  # a discount-shaped key names the family too
        self.assertEqual(reg.index("USD.TEST.1D").family, family)
        self.assertEqual(reg.validate("USD.TEST.1D"), CurveKey.parse("USD.TEST.1D"))
        self.assertTrue(reg.has("USD", "TEST"))
        self.assertFalse(reg.has("EUR", "EURIBOR"))
        with self.assertRaises(KeyError):
            reg.get("USD.TEST.1D")  # no product conventions registered yet

    def test_conventions_register_beside_their_family(self):
        reg = self._fresh_registry()
        conv = _make_market()
        with self.assertRaises(KeyError):
            reg.register("USD", "TEST", conv)  # the family must come first
        reg.register_family(conv.family)
        reg.register("USD", "TEST", conv)
        self.assertEqual(reg.get("USD.TEST.1D"), conv)
        self.assertEqual(reg.get(CurveKey.parse("USD.TEST.3M")), conv)  # the tenor is not checked by get

    def test_key_is_case_insensitive(self):
        reg = self._fresh_registry()
        conv = _make_market()
        reg.register_family(conv.family)
        reg.register("usd", "test", conv)
        self.assertEqual(reg.get("USD.TEST.1D"), conv)
        self.assertEqual(reg.get("Usd.Test.1D"), conv)

    def test_missing_key_raises(self):
        reg = self._fresh_registry()
        with self.assertRaises(KeyError):
            reg.family("EUR.EURIBOR.3M")
        with self.assertRaises(KeyError):
            reg.get("EUR.EURIBOR.3M")

    def test_duplicate_raises_without_overwrite(self):
        reg = self._fresh_registry()
        conv = _make_market()
        reg.register_family(conv.family)
        with self.assertRaises(ValueError):
            reg.register_family(conv.family)
        reg.register("USD", "TEST", conv)
        with self.assertRaises(ValueError):
            reg.register("USD", "TEST", conv)

    def test_overwrite_succeeds(self):
        reg = self._fresh_registry()
        c1 = _make_market()
        c2 = replace(c1, deposit=replace(c1.deposit, calendar="LON"))
        reg.register_family(c1.family)
        reg.register("USD", "TEST", c1)
        reg.register("USD", "TEST", c2, overwrite=True)
        self.assertEqual(reg.get("USD.TEST.1D").deposit.calendar, "LON")

    def test_bundled_usd_sofr_definition(self):
        from quant_toolkit.finance.conventions import default_registry
        m = default_registry.get("USD.SOFR.1D")
        self.assertEqual(m.index().tenor, Term.from_str("1D"))
        self.assertTrue(m.family.is_overnight)
        self.assertEqual(m.float_leg_day_count, DayCountMethod.Actual360)
        self.assertEqual(m.swap.float_leg.coupon_type, CouponType.GeometricAveraged)

    def test_index_lookup_by_key(self):
        from quant_toolkit.finance.conventions import default_registry as reg
        sofr = reg.index("usd.sofr.1d")
        self.assertEqual((sofr.family.name, sofr.tenor), ("SOFR", Term.from_str("1D")))
        three = reg.index(CurveKey.parse("USD.CME-TERM-SOFR.3M"))
        self.assertEqual((three.family.name, three.tenor), ("CME-TERM-SOFR", Term.from_str("3M")))
        self.assertEqual(reg.family("USD.CME-TERM-SOFR.3M").name, "CME-TERM-SOFR")
        with self.assertRaises(KeyError):
            reg.index("USD.CME-TERM-SOFR.2M")  # the family does not publish 2M
        with self.assertRaises(KeyError):
            reg.index("USD.SOFR.3M")  # overnight family publishes 1D only
        with self.assertRaises(ValueError):
            reg.index("USD.STDCSA")  # a discount key names no index

    def test_validate_key(self):
        from quant_toolkit.finance.conventions import default_registry as reg
        self.assertEqual(reg.validate("USD.STDCSA"), CurveKey.parse("USD.STDCSA"))  # no conventions needed
        self.assertEqual(reg.validate("USD.SOFR.1D"), CurveKey.parse("USD.SOFR.1D"))
        with self.assertRaises(KeyError):
            reg.validate("USD.SOFR.3M")
        with self.assertRaises(KeyError):
            reg.validate("USD.NOTANINDEX.1D")

    def test_bundled_cme_term_sofr(self):
        from quant_toolkit.finance.conventions import default_registry
        m = default_registry.get("USD.CME-TERM-SOFR.3M")
        self.assertEqual(m.family.tenor_labels, ("1M", "3M", "6M", "12M"))
        self.assertIs(m.swap.float_leg.payment_frequency, MATCH_TENOR)
        self.assertEqual(m.swap.float_leg.coupon_type, CouponType.Floating)
        self.assertEqual(m.float_leg_payment_frequency(m.index("3M")), Frequency.Quarterly)


class TestBundledFixingConventions(UnitTest):
    """Each bundled USD family fixes on its own calendar, and every projection basis is Act/360."""

    def test_fixing_calendars_and_day_counts(self):
        from quant_toolkit.finance.conventions import default_registry
        from quant_toolkit.finance.dates import Calendars, DayCountMethod

        expected = {
            "USD.SOFR": "us_sifma",
            "USD.CME-TERM-SOFR": "us_sifma",
            "USD.FEDFUND": "us_fed",
        }
        for key, calendar in expected.items():
            with self.subTest(family=key):
                family = default_registry.family(key)
                self.assertEqual(family.fixing_calendar, calendar)
                self.assertEqual(family.day_count_method, DayCountMethod.Actual360)
                self.assertIn(calendar, Calendars._calendars)  # the name is a registered calendar

    def test_swap_float_leg_reads_the_family_fixing_calendar(self):
        from quant_toolkit.finance.dates import Date
        from quant_toolkit.finance.products import FixedFloatSwap

        swap = FixedFloatSwap(
            notional=1e6, rate_index="USD.SOFR.1D", fixed_rate=0.04, tenor="2Y", as_of=Date(2026, 6, 1)
        )
        floating = next(leg for leg in swap if leg.is_floating)
        self.assertEqual(floating.observation.calendar, "us_sifma")
