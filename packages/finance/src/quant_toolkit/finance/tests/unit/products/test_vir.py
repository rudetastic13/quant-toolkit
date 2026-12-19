"""Vanilla swaps in ``products.vir``: parity with the retiring ``Swap`` factory, then the products' own rules."""

from dataclasses import fields
from importlib.util import find_spec

import numpy as np

from quant_toolkit.common.object import ValidationException
from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency, Term
from quant_toolkit.finance.instruments.enums import CouponType, InstrumentValidationType, RateKind
from quant_toolkit.finance.instruments.leg import CouponEvent, CouponSchedule, FixedCoupon, FloatingCoupon
from quant_toolkit.finance.instruments.resolution import Swap
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import YieldCurve
from quant_toolkit.finance.pricing.kernels import KernelInputs
from quant_toolkit.finance.pricing.pricers import LegPricer
from quant_toolkit.finance.pricing.types import Backend
from quant_toolkit.finance.products import FixedFloatSwap, OISSwap

AS_OF = Date(2026, 6, 1)
SOFR, TERM = "USD.SOFR.1D", "USD.CME-TERM-SOFR.3M"
REQUESTS = ["pv", "leg_pvs", "pv01", "annuity", "par_coupon"]


def _market() -> MarketContext:
    origin = AS_OF.to_numpy()
    dates = np.array([origin + np.timedelta64(d, "D") for d in (0, 365, 3 * 365, 7 * 365, 12 * 365)])
    t = (dates.astype(np.int64) - dates[0].astype(np.int64)) / 365.0
    sofr = YieldCurve.build(dates, np.exp(-np.array([0.0, 0.035, 0.04, 0.045, 0.047]) * t), key=SOFR)
    term = YieldCurve.build(dates, np.exp(-np.array([0.0, 0.037, 0.042, 0.046, 0.048]) * t), key=TERM)
    return MarketContext(AS_OF, {SOFR: sofr, TERM: term, "USD.STDCSA": sofr})


# (label, terms shared by both APIs, old-only terms, new-only terms, new class)
CASES = [
    ("OIS receive 5Y", dict(fixed_rate=0.04, tenor="5Y"), {}, {}, OISSwap),
    ("OIS pay 10Y, spread and floor", dict(fixed_rate=0.041, tenor="10Y", spread=0.001, floor=0.0), {}, {}, OISSwap),
    (
        "OIS forward start with overrides",
        dict(
            fixed_rate=0.042,
            tenor="7Y",
            effective=Term.from_str("1Y"),
            fixed_frequency=Frequency.Quarterly,
            payment_delay=Term.from_str("2BD"),
            fixed_day_count=DayCountMethod.Actual365,
        ),
        {},
        {},
        OISSwap,
    ),
    ("term SOFR with cap", dict(fixed_rate=0.039, tenor="3Y", rate_index=TERM, cap=0.07), {}, {}, FixedFloatSwap),
    (
        "averaged SOFR",
        dict(fixed_rate=0.04, tenor="2Y", rate_index=SOFR),
        dict(float_coupon_type=CouponType.ArithmeticAveraged),
        dict(float_rate_kind=RateKind.Averaged),
        FixedFloatSwap,
    ),
]
NOTIONALS = (10e6, -5e6)  # receive fixed, pay fixed


def _pairs():
    """(label, old Swap, new product) for every case in both directions."""
    for label, shared, old_only, new_only, product in CASES:
        for notional in NOTIONALS:
            old_terms = dict(rate_index=SOFR) | shared | old_only
            old = Swap.fixed_float_swap(notional=notional, as_of=AS_OF, **old_terms)
            build = product.receive if notional > 0 else product.pay
            new = build(notional=abs(notional), as_of=AS_OF, **shared, **new_only)
            yield f"{label}, {'receive' if notional > 0 else 'pay'}", old, new


class TestParityWithTheSwapFactory(UnitTest):
    def test_every_trade_compiles_to_the_same_columns(self):
        for label, old, new in _pairs():
            with self.subTest(trade=label):
                expected = LegPricer().compile([old]).inputs
                actual = LegPricer().compile([new]).inputs
                for field in fields(KernelInputs):
                    a, e = getattr(actual, field.name), getattr(expected, field.name)
                    np.testing.assert_array_equal(a, e, err_msg=field.name)
                    if isinstance(e, np.ndarray):
                        self.assertEqual(a.dtype, e.dtype, field.name)

    def test_every_trade_prices_and_risks_identically(self):
        market = _market()
        olds, news = zip(*((old, new) for _, old, new in _pairs()))
        expected, actual = LegPricer().compile(list(olds)), LegPricer().compile(list(news))
        backends = [Backend.Numpy, Backend.Numba] if find_spec("numba") else [Backend.Numpy]
        for backend in backends:
            with self.subTest(backend=backend.name):
                a, e = actual.reprice(market, backend=backend), expected.reprice(market, backend=backend)
                np.testing.assert_array_equal(a.flow_pv, e.flow_pv)
                np.testing.assert_array_equal(a.instrument_pv, e.instrument_pv)
        if Backend.Numba in backends:
            np.testing.assert_array_equal(
                actual.pillar_gradient(market).values, expected.pillar_gradient(market).values
            )
        for label, old, new in _pairs():
            with self.subTest(trade=label):
                a, e = new(market, REQUESTS), old(market, REQUESTS)
                for measure in REQUESTS:
                    np.testing.assert_array_equal(a.get(measure), e.get(measure), err_msg=measure)


class TestFixedFloatSwap(UnitTest):
    def _swap(self, **terms) -> FixedFloatSwap:
        return FixedFloatSwap.receive(fixed_rate=0.04, notional=1e6, rate_index=TERM, tenor="3Y", as_of=AS_OF, **terms)

    def test_reads_its_terms_from_the_legs(self):
        swap = self._swap()
        self.assertEqual(swap.currency, "USD")
        self.assertEqual(swap.rate_index, CurveKey.parse(TERM))
        self.assertEqual(swap.fixed_rate, 0.04)
        self.assertFalse(swap.payer)
        self.assertEqual(list(swap), [swap.fixed_leg, swap.floating_leg])
        paid = FixedFloatSwap.pay(fixed_rate=0.04, notional=1e6, rate_index=TERM, tenor="3Y", as_of=AS_OF)
        self.assertTrue(paid.payer)
        self.assertEqual([sign for _, sign in paid.legs], [1.0, -1.0])
        self.assertIs(paid.receive_leg, paid.floating_leg)

    def test_with_fixed_coupon_replaces_the_whole_fixed_rule(self):
        swap = self._swap()
        start, step = swap.fixed_leg.effective, swap.fixed_leg.effective + Term.from_str("1Y")
        step_up = swap.replace(
            fixed_leg=swap.fixed_leg.replace(
                coupon=CouponSchedule((CouponEvent(start, FixedCoupon(0.04)), CouponEvent(step, FixedCoupon(0.05))))
            )
        )
        unit = step_up.with_fixed_coupon(1.0)
        self.assertEqual(unit.fixed_leg.coupon, FixedCoupon(1.0))
        self.assertEqual(unit.floating_leg, swap.floating_leg)

    def test_documents_round_trip(self):
        for swap in (self._swap(), OISSwap.pay(fixed_rate=0.03, notional=5e6, tenor="2Y", as_of=AS_OF)):
            with self.subTest(product=type(swap).__name__):
                self.assertEqual(type(swap).from_json(swap.to_json()), swap)

    def test_ticket_repr(self):
        self.assertEqual(
            repr(OISSwap.receive(fixed_rate=0.04, notional=100e6, tenor="5Y", as_of=AS_OF)),
            "OISSwap(rec 4.000% vs USD.SOFR.1D, 100mm USD, 2026-06-03 -> 2031-06-03)",
        )

    def test_pairing_is_validated_with_paths(self):
        swap = self._swap()
        start = swap.fixed_leg.effective
        mixed = CouponSchedule(
            (
                CouponEvent(start, FixedCoupon(0.04)),
                CouponEvent(start + Term.from_str("1Y"), FloatingCoupon(swap.rate_index)),
            )
        )
        cases = (
            (dict(fixed_leg=swap.fixed_leg.replace(coupon=mixed)), "fixed_leg.coupon"),
            (dict(floating_leg=swap.floating_leg.replace(coupon=FixedCoupon(0.01))), "floating_leg.coupon"),
            (dict(floating_leg=swap.floating_leg.replace(currency="EUR")), "floating_leg.currency"),
        )
        for changes, path in cases:
            with self.subTest(path=path), self.assertRaises(ValidationException) as raised:
                swap.replace(**changes)
            pairing = raised.exception.result.by_category(InstrumentValidationType.InvalidPairing)
            self.assertIn(path, [issue.path for issue in pairing])

    def test_notional_is_unsigned(self):
        with self.assertRaises(ValueError):  # direction comes from receive/pay, not the sign
            FixedFloatSwap.receive(fixed_rate=0.04, notional=-1e6, rate_index=TERM, tenor="3Y", as_of=AS_OF)


class TestOISSwap(UnitTest):
    def test_defaults_to_compounded_sofr(self):
        swap = OISSwap.receive(fixed_rate=0.04, notional=1e6, tenor="5Y", as_of=AS_OF)
        self.assertEqual(swap.rate_index, CurveKey.parse(SOFR))
        self.assertIs(swap.floating_leg.coupon.rate_kind, RateKind.Compounded)
        self.assertIsInstance(swap, FixedFloatSwap)  # prices and options treat it as a fixed-float swap

    def test_floating_leg_must_compound_an_overnight_index(self):
        cases = (
            (dict(rate_index=TERM), ["floating_leg.coupon.rate_index", "floating_leg.coupon.rate_kind"]),
            (dict(float_rate_kind=RateKind.Averaged), ["floating_leg.coupon.rate_kind"]),
        )
        for terms, paths in cases:
            with (
                self.subTest(**{k: str(v) for k, v in terms.items()}),
                self.assertRaises(ValidationException) as raised,
            ):
                OISSwap.receive(fixed_rate=0.04, notional=1e6, tenor="2Y", as_of=AS_OF, **terms)
            self.assertEqual([issue.path for issue in raised.exception.result.failures], paths)
