"""SOFR ticker resolution and static contract terms."""

from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.instruments.enums import RateKind
from quant_toolkit.finance.products import SofrFuture, parse_ticker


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
        self.assertEqual(SofrFuture("SR3U26").ticker, "SFRU26")
        self.assertEqual(SofrFuture("sr1h26").ticker, "SERH26")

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

    def test_an_ended_contract_is_refused_as_of_a_later_date(self):
        with self.assertRaises(ValueError):
            SofrFuture("SFRH26", as_of=Date(2026, 6, 18))
        self.assertEqual(SofrFuture(ticker="SFRH26").ref_end, Date(2026, 6, 17))  # a book may still hold it

    def test_contract_leg_is_resolved_once(self):
        future = SofrFuture("SR3U6", as_of=Date(2026, 6, 1))
        self.assertEqual(future.ticker, "SFRU26")
        self.assertIs(future.legs[0][0], future.legs[0][0])
        self.assertEqual(SofrFuture.from_json(future.to_json()).leg, future.leg)
