"""CommonInstrument validation tests (moved from the deleted test_interfaces.py)."""

from quant_toolkit.common.object import ValidationException, ValidationLevel
from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.dates import Date, Frequency
from quant_toolkit.finance.instruments import CommonInstrument
from quant_toolkit.finance.instruments.enums import CouponType


class TestCommonInstrumentValidation(UnitTest):
    def _make(self, **overrides):
        defaults = dict(
            effective=Date(2025, 1, 15),
            maturity=Date(2030, 1, 15),
            currency="USD",
            notional=1_000_000.0,
            payment_frequency=Frequency.SemiAnnually,
            coupon_type=CouponType.Fixed,
        )
        defaults.update(overrides)
        return CommonInstrument(**defaults)

    def test_valid_instrument_has_no_failures(self):
        ci = self._make()
        result = ci.validate(None)
        self.assertFalse(result.has_failures)

    def test_maturity_before_effective_fails_at_construction(self):
        with self.assertRaises(ValidationException):
            self._make(effective=Date(2030, 1, 15), maturity=Date(2025, 1, 15))

    def test_missing_dates_and_unrelated_errors_are_reported_together(self):
        with self.assertRaises(ValidationException) as exc:
            self._make(effective=None, maturity=None, notional=-1, cap=0.01, floor=0.05)
        self.assertCountEqual([m.path for m in exc.exception.triggering_messages], ["effective", "maturity", "cap"])
        self.assertEqual(exc.exception.result.warnings[0].path, "notional")

    def test_negative_notional_adds_warning(self):
        ci = self._make(notional=-1_000_000.0)
        result = ci.validate(None)
        with self.assertRaises(ValidationException) as exc:
            ci.validate(ValidationLevel.Warning)
        self.assertEqual(exc.exception.triggering_messages, result.warnings)
        self.assertTrue(result.has_warnings)
        self.assertFalse(result.has_failures)

    def test_floating_without_rate_index_fails_at_construction(self):
        with self.assertRaises(ValidationException):
            self._make(coupon_type=CouponType.Floating, rate_index=None)

    def test_cap_below_floor_fails_at_construction(self):
        with self.assertRaises(ValidationException):
            self._make(cap=0.01, floor=0.05)

    def test_valid_cap_and_floor_no_failure(self):
        ci = self._make(cap=0.08, floor=0.02)
        result = ci.validate(None)
        self.assertFalse(result.has_failures)
