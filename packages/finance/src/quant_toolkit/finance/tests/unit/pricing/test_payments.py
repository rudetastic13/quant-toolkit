"""Unconditional payments use the selected discount curve and no rate index."""

from dataclasses import replace

import numpy as np

from quant_toolkit.common.object import ValidationException
from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency
from quant_toolkit.finance.instruments import PrincipalExchange
from quant_toolkit.finance.instruments.leg import PaymentConvention, FixedCoupon, Leg, Principal
from quant_toolkit.finance.instruments.payment import Payment
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import YieldCurve
from quant_toolkit.finance.pricing.kernels import compile_portfolio
from quant_toolkit.finance.pricing.pricers.base import PricingProgram
from quant_toolkit.finance.pricing.pricers.legs import leg_spec
from quant_toolkit.finance.pricing.pricers.payments import payment_pvs

TODAY = Date(2026, 1, 15)
DUE = Date(2027, 1, 15)


def _market() -> MarketContext:
    dates = np.array([TODAY.to_numpy(), DUE.to_numpy()])
    curves = {
        key: YieldCurve.build(dates, np.array([1.0, df]), key=key)
        for key, df in (("USD.STDCSA", 0.95), ("USD.UST", 0.97))
    }
    return MarketContext(TODAY, curves)


class TestPayments(UnitTest):
    def test_signed_fees_follow_their_funding_curves_in_input_order(self):
        premium = Payment(amount=-100.0, currency="USD", payment_date=DUE)
        fee = replace(premium, amount=50.0, funding_id="UST")
        payments = [premium, fee, replace(premium, payment_date=TODAY), replace(fee, amount=-50.0)]
        self.assertEqual(premium.discount_curve, "USD.STDCSA")
        # These are exact pillar dates. Allow roundoff in exp(log(df)).
        np.testing.assert_allclose(payment_pvs(payments, _market()), [-95.0, 48.5, -100.0, -48.5], rtol=1e-14)

    def test_expired_and_empty_batches_need_no_curves(self):
        market = MarketContext(DUE)
        expired = Payment(amount=100.0, currency="USD", payment_date=TODAY)
        np.testing.assert_array_equal(payment_pvs([expired], market), [0.0])
        self.assertEqual(payment_pvs([], market).shape, (0,))
        with self.assertRaisesRegex(KeyError, "USD.STDCSA"):
            payment_pvs([replace(expired, payment_date=DUE)], market)

    def test_invalid_terms_fail_at_construction(self):
        payment = Payment(amount=100, currency="USD", payment_date=DUE)
        for edit in (dict(amount=np.nan), dict(funding_id="SOFR.1D"), dict(currency=""), dict(payment_date=None)):
            with self.subTest(edit=edit), self.assertRaises(ValidationException):
                replace(payment, **edit)

    def test_fee_matches_single_exchange_without_needing_an_accrual_start(self):
        market = _market()
        fee = Payment(amount=-250.0, currency="USD", payment_date=DUE, funding_id="UST")
        # A 0% coupon earns nothing under any day count; the final exchange carries the cash.
        equivalent = Leg(
            effective=TODAY,
            maturity=DUE,
            currency="USD",
            principal=Principal(250.0, exchange=PrincipalExchange.Final),
            payment=PaymentConvention(
                payment_frequency=Frequency.Once,
                day_count_method=DayCountMethod.Actual360,
            ),
            coupon=FixedCoupon(0.0),
        )
        equivalent.validate()
        spec = leg_spec(equivalent, -1.0, fee.discount_curve, "USD.SOFR.1D", 0)
        program = PricingProgram(compile_portfolio([spec]))
        result = program.price(market, ["pv", "cashflows"])
        # The equivalent leg creates an extra zero coupon row that a fee does not need. That row
        # also reports an annuity and PV01, which is why known cash belongs on the payment path.
        np.testing.assert_array_equal(result.cashflows.is_principal, [False, True])
        np.testing.assert_allclose(payment_pvs([fee], market), [result.pv], rtol=1e-14)
