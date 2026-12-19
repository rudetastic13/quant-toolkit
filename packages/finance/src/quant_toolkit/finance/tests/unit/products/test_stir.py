"""SOFR futures in ``products.stir``: parity with the retiring month-based class, then ticker rules."""

from dataclasses import fields

import numpy as np

from quant_toolkit.common.object import ValidationException
from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.instruments.enums import RateKind
from quant_toolkit.finance.instruments.resolution import SofrFuture as LegacyFuture
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import YieldCurve
from quant_toolkit.finance.pricing.kernels import KernelInputs
from quant_toolkit.finance.pricing.pricers import FuturesPricer
from quant_toolkit.finance.products import CONTRACTS, SofrFuture, parse_ticker

AS_OF = Date(2026, 6, 1)
SOFR = "USD.SOFR.1D"


def _market() -> MarketContext:
    origin = AS_OF.to_numpy()
    dates = np.array([origin + np.timedelta64(d, "D") for d in (0, 365, 3 * 365, 7 * 365)])
    t = (dates.astype(np.int64) - dates[0].astype(np.int64)) / 365.0
    sofr = YieldCurve.build(dates, np.exp(-np.array([0.0, 0.035, 0.04, 0.045]) * t), key=SOFR)
    return MarketContext(AS_OF, {SOFR: sofr, "USD.STDCSA": sofr})


# (ticker, legacy contract code and month, position terms)
TRADES = [
    ("SFRU26", ("SR3", "U26"), dict(contracts=3.0, entry_price=95.75)),
    ("SFRZ26", ("SR3", "Z26"), dict(convexity=0.0002)),
    ("SERN26", ("SR1", "2026-07"), dict(entry_price=96.1)),
    ("SERJ27", ("SR1", "J27"), dict(contracts=-2.0, entry_price=96.4)),
]


class TestParityWithTheMonthBasedFuture(UnitTest):
    def _pairs(self):
        for ticker, (code, month), terms in TRADES:
            yield (
                ticker,
                LegacyFuture.from_contract_month(contract=code, month=month, as_of=AS_OF, **terms),
                SofrFuture.from_ticker(ticker, as_of=AS_OF, **terms),
            )

    def test_same_reference_leg_and_terms(self):
        for ticker, old, new in self._pairs():
            with self.subTest(ticker=ticker):
                self.assertEqual(new.legs, old.legs)
                self.assertEqual((new.ref_start, new.ref_end), (old.ref_start, old.ref_end))
                self.assertEqual(new.point_value, old.point_value)
                self.assertEqual((new.currency, new.index_name), (old.currency, old.index_name))

    def test_same_columns_prices_pnl_and_risk(self):
        olds, news = zip(*((old, new) for _, old, new in self._pairs()))
        expected, actual = FuturesPricer().compile(list(olds)), FuturesPricer().compile(list(news))
        for field in fields(KernelInputs):
            np.testing.assert_array_equal(
                getattr(actual.program.inputs, field.name),
                getattr(expected.program.inputs, field.name),
                err_msg=field.name,
            )
        market = _market()
        a, e = actual.price(market), expected.price(market)
        for measure in ("model_rate", "model_price", "pnl", "forward_rate", "convexity"):
            np.testing.assert_array_equal(getattr(a, measure), getattr(e, measure), err_msg=measure)
        np.testing.assert_array_equal(actual.risk(market, SOFR).pnl_gradient, expected.risk(market, SOFR).pnl_gradient)


class TestTickers(UnitTest):
    def test_the_root_names_the_contract(self):
        three_month, one_month = SofrFuture(ticker="SFRU26"), SofrFuture(ticker="SERH26")
        self.assertEqual((three_month.ref_start, three_month.ref_end), (Date(2026, 9, 16), Date(2026, 12, 16)))
        self.assertIs(three_month.contract.rate_kind, RateKind.Compounded)
        self.assertEqual((one_month.ref_start, one_month.ref_end), (Date(2026, 3, 2), Date(2026, 4, 1)))
        self.assertIs(one_month.contract.rate_kind, RateKind.Averaged)
        self.assertEqual(three_month.point_value, 25.0)  # $1mm x 1/4 year x 1bp
        self.assertAlmostEqual(one_month.point_value, 5e6 / 12 * 1e-4, places=12)  # $5mm x 1/12 year x 1bp

    def test_exchange_codes_normalise_to_the_dealer_ticker(self):
        self.assertEqual(SofrFuture.from_ticker("SR3U26").ticker, "SFRU26")
        self.assertEqual(SofrFuture.from_ticker("sr1h26").ticker, "SERH26")
        self.assertEqual(set(CONTRACTS), {"SFR", "SER"})

    def test_single_digit_year_resolves_to_the_earliest_live_contract(self):
        cases = (
            ("SFRU6", Date(2026, 6, 1), 2026),
            ("SFRU6", Date(2026, 12, 17), 2036),  # Sep 2026 has ended: next decade
            ("SFRZ9", Date(2030, 1, 5), 2029),  # Dec 2029 still fixing into March 2030
            ("SFRZ9", Date(2030, 3, 21), 2039),
            ("SERF0", Date(2029, 12, 20), 2030),
        )
        for ticker, as_of, year in cases:
            with self.subTest(ticker=ticker, as_of=str(as_of)):
                self.assertEqual(parse_ticker(ticker, as_of)[1], year)

    def test_single_digit_year_needs_a_date(self):
        with self.assertRaises(ValueError):
            parse_ticker("SFRU6")

    def test_rejected_tickers(self):
        for ticker in ("SFRF26", "XYZU26", "SFR26", "SFRU2026"):
            with self.subTest(ticker=ticker), self.assertRaises(ValueError):
                parse_ticker(ticker)

    def test_stored_ticker_must_be_canonical(self):
        for ticker in ("SR3U26", "SFRU6", "SFRF26"):
            with self.subTest(ticker=ticker), self.assertRaises(ValidationException) as raised:
                SofrFuture(ticker=ticker)
            self.assertEqual([failure.path for failure in raised.exception.result.failures], ["ticker"])

    def test_an_ended_contract_is_refused_as_of_a_later_date(self):
        with self.assertRaises(ValueError):
            SofrFuture.from_ticker("SFRH26", as_of=Date(2026, 6, 18))
        self.assertEqual(SofrFuture(ticker="SFRH26").ref_end, Date(2026, 6, 17))  # a book may still hold it

    def test_documents_round_trip(self):
        future = SofrFuture.from_ticker("SERN26", contracts=-4.0, entry_price=96.0)
        self.assertEqual(SofrFuture.from_json(future.to_json()), future)
