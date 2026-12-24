"""``QuantToolkit.IRProducts.*`` worksheet functions (xlOil): instruments, returned as handles.

One function per product type, so each shows only the arguments that product has. All of them
build through the rate index's conventions: an optional argument left out, or pointed at an
empty cell, takes the convention's value.

Dating is the same everywhere: ``Effective`` is a date, or a term from ``AsOf`` (``"2BD"``);
``Maturity`` is a date, or a term from the effective date (``"5Y"``). ``AsOf`` is only read when
``Effective`` is a term, and is today if left out.

The sign of the size is the direction. A positive swap or FRA receives fixed, a positive basis swap
receives ``ReceiveIndex``, a positive deposit lends, and a positive future or swaption is bought.
"""
from __future__ import annotations

from quant_toolkit.finance import products as lib
from quant_toolkit.finance.conventions.keys import CurveKey
from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency
from quant_toolkit.finance.dates.enums import FixingType
from quant_toolkit.finance.instruments.enums import CouponType, RateKind

from quant_toolkit.xl.core import handles
from quant_toolkit.xl.core.convert import date_or_term, enum_member, given, term
from quant_toolkit.xl.core.register import xl_func


def _store(tag: str, instrument) -> str:
    """Store an instrument and return its handle.

    Parameters
    ----------
    tag : str
        The handle tag, ``"Swap"`` and so on.
    instrument : Priceable
        The library product to store.

    Returns
    -------
    str
        ``<tag>;;;<digest>``. The digest is taken over the contract's own JSON, so the same contract
        always gives the same handle however it was specified (dates or terms), and a term resolved
        on a different day gives a different one.
    """
    return handles.store(tag, instrument, instrument.to_json(indent=None))


def _as_of(value) -> Date | None:
    """An optional ``AsOf`` cell as a ``Date``, or ``None`` if it was left out."""
    return Date.from_excel(value) if given(value) else None


def _rate_kind(value) -> RateKind:
    """A ``FloatCouponType`` cell as the library's ``RateKind``.

    Parameters
    ----------
    value : str or int
        A ``RateKind`` name (``"Compounded"``), or a ``CouponType`` name or number
        (``"GeometricAveraged"``), which saved workbooks use.

    Returns
    -------
    RateKind
    """
    if isinstance(value, str) and value.strip() in RateKind.__members__:
        return RateKind[value.strip()]
    return enum_member(CouponType, value).rate_kind


def _fixed_float_swap(
    product,
    Notional,
    RateIndex,
    FixedRate,
    Effective,
    Maturity,
    AsOf=None,
    FixedPayFrequency=None,
    FloatPayFrequency=None,
    PaymentDelay=None,
    FixedDayCount=None,
    FloatDayCount=None,
    FloatResetFrequency=None,
    FloatFixingCalendar=None,
    FloatFixingType=None,
    FloatCouponType=None,
    FloatRateLookback=None,
    FloatRateLockout=None,
    FloatSpread=None,
    FloatCap=None,
    FloatFloor=None,
    FloatIndexFloor=None,
):
    """Convert cell values, build the swap and store it.

    The shared body of the fixed-float worksheet functions. ``product`` is the library class to
    build (``FixedFloatSwap`` or ``OISSwap``); the other arguments are theirs, documented on
    :func:`FixedFloatSwap`. Each one is passed to the library by name, and one that is ``None``
    or an empty string is passed as ``None`` so the rate index's convention applies.

    Returns
    -------
    str
        A ``Swap;;;<digest>`` handle.
    """
    swap = product(
        notional=float(Notional),
        rate_index=str(RateIndex).strip(),
        fixed_rate=float(FixedRate),
        effective=date_or_term(Effective),
        maturity=date_or_term(Maturity),
        as_of=_as_of(AsOf),
        fixed_frequency=enum_member(Frequency, FixedPayFrequency) if given(FixedPayFrequency) else None,
        float_frequency=enum_member(Frequency, FloatPayFrequency) if given(FloatPayFrequency) else None,
        payment_delay=term(PaymentDelay) if given(PaymentDelay) else None,
        fixed_day_count=enum_member(DayCountMethod, FixedDayCount) if given(FixedDayCount) else None,
        float_day_count=enum_member(DayCountMethod, FloatDayCount) if given(FloatDayCount) else None,
        reset_frequency=enum_member(Frequency, FloatResetFrequency) if given(FloatResetFrequency) else None,
        fixing_calendar=str(FloatFixingCalendar).strip().lower() if given(FloatFixingCalendar) else None,
        fixing_type=enum_member(FixingType, FloatFixingType) if given(FloatFixingType) else None,
        float_rate_kind=_rate_kind(FloatCouponType) if given(FloatCouponType) else None,
        rate_lookback=term(FloatRateLookback) if given(FloatRateLookback) else None,
        rate_lockout=term(FloatRateLockout) if given(FloatRateLockout) else None,
        spread=float(FloatSpread) if given(FloatSpread) else None,
        cap=float(FloatCap) if given(FloatCap) else None,
        floor=float(FloatFloor) if given(FloatFloor) else None,
        index_floor=float(FloatIndexFloor) if given(FloatIndexFloor) else None,
    )
    return _store("Swap", swap)


@xl_func("IRProducts")
def FixedFloatSwap(  # noqa: N802
    Notional,
    RateIndex,
    FixedRate,
    Effective,
    Maturity,
    AsOf=None,
    FixedPayFrequency=None,
    FloatPayFrequency=None,
    PaymentDelay=None,
    FixedDayCount=None,
    FloatDayCount=None,
    FloatResetFrequency=None,
    FloatFixingCalendar=None,
    FloatFixingType=None,
    FloatCouponType=None,
    FloatRateLookback=None,
    FloatRateLockout=None,
    FloatSpread=None,
    FloatCap=None,
    FloatFloor=None,
    FloatIndexFloor=None,
):
    """Fixed-float swap built from the rate index's conventions, with every leg term overridable.

    Returns a Swap handle. Positive Notional receives fixed, negative pays fixed.

    Parameters
    ----------
    Notional : float
        Size and direction: positive receives fixed, negative pays fixed.
    RateIndex : str
        The floating index as a curve key, e.g. "USD.SOFR.1D" or "USD.CME-TERM-SOFR.3M". Supplies the conventions.
    FixedRate : float
        Fixed coupon as a decimal (0.0385 for 3.85%).
    Effective : date or str
        Start date, or a term from AsOf such as "2BD".
    Maturity : date or str
        End date, or a term from the effective date such as "5Y".
    AsOf : date, optional
        Date a term Effective is counted from. Today if omitted; not used when Effective is a date.
    FixedPayFrequency : str, optional
        Fixed leg payment frequency: "Monthly", "Quarterly", "SemiAnnually", "Annually". Convention if omitted.
    FloatPayFrequency : str, optional
        Floating leg payment frequency. Convention if omitted.
    PaymentDelay : str or int, optional
        Lag from period end to payment, e.g. "2BD"; a number is days. Convention if omitted.
    FixedDayCount : str, optional
        Fixed leg day count: "Actual360", "Actual365", "ActualActual", "Thirty360", "ThirtyE360". Convention if omitted.
    FloatDayCount : str, optional
        Floating leg day count. Convention if omitted.
    FloatResetFrequency : str, optional
        How often the floating rate resets within a payment period. Convention if omitted.
    FloatFixingCalendar : str, optional
        Calendar the fixings are observed on, e.g. "US_SIFMA". Convention if omitted.
    FloatFixingType : str, optional
        "Arrears" (fixing known at period end) or "Advance" (at period start). Convention if omitted.
    FloatCouponType : str, optional
        How fixings make a coupon: "Float" (one fixing), "Compounded" or "Averaged". The older names "Floating",
        "GeometricAveraged" and "ArithmeticAveraged" also work. Convention if omitted.
    FloatRateLookback : str or int, optional
        Observation shift back from each accrual day, e.g. "2BD". Convention if omitted.
    FloatRateLockout : str or int, optional
        Days before period end over which the last fixing is repeated, e.g. "2BD". Convention if omitted.
    FloatSpread : float, optional
        Spread added to the floating rate, as a decimal. Zero if omitted.
    FloatCap : float, optional
        Cap on the floating coupon rate, as a decimal. None if omitted.
    FloatFloor : float, optional
        Floor on the floating coupon rate, as a decimal. None if omitted.
    FloatIndexFloor : float, optional
        Floor on each index fixing before compounding or averaging, as a decimal. None if omitted.

    Returns
    -------
    str
        A Swap handle ("Swap;;;74086109689f") for the Pricing and Risk functions. The same
        contract always gives the same handle.

    Raises
    ------
    ValidationException
        If the terms do not make a valid swap, e.g. Maturity is not after Effective, or a term index
        resets at a frequency other than its tenor.
    KeyError
        If RateIndex is not a known index.

    Notes
    -----
    The swap discounts on the currency's standard CSA key (``USD.STDCSA``). Leg-level business
    day conventions, rolls, calendars and stubs are not exposed and take the convention.

    Examples
    --------
    ``=QuantToolkit.IRProducts.FixedFloatSwap(-250000000, "USD.SOFR.1D", 0.0385, "2BD", "5Y")``
    """
    return _fixed_float_swap(
        lib.FixedFloatSwap,
        Notional, RateIndex, FixedRate, Effective, Maturity, AsOf,
        FixedPayFrequency, FloatPayFrequency, PaymentDelay, FixedDayCount, FloatDayCount,
        FloatResetFrequency, FloatFixingCalendar, FloatFixingType, FloatCouponType,
        FloatRateLookback, FloatRateLockout, FloatSpread, FloatCap, FloatFloor, FloatIndexFloor,
    )


@xl_func("IRProducts")
def OvernightIndexSwap(  # noqa: N802
    Notional,
    RateIndex,
    FixedRate,
    Effective,
    Maturity,
    AsOf=None,
    FixedPayFrequency=None,
    FloatPayFrequency=None,
    PaymentDelay=None,
    FixedDayCount=None,
    FloatDayCount=None,
    FloatRateLookback=None,
    FloatRateLockout=None,
    FloatSpread=None,
):
    """Overnight index swap: fixed against the compounded overnight rate.

    Returns a Swap handle. Positive Notional receives fixed, negative pays fixed.

    Parameters
    ----------
    Notional : float
        Size and direction: positive receives fixed, negative pays fixed.
    RateIndex : str
        An overnight index as a curve key, e.g. "USD.SOFR.1D". Supplies the conventions.
    FixedRate : float
        Fixed coupon as a decimal (0.0385 for 3.85%).
    Effective : date or str
        Start date, or a term from AsOf such as "2BD".
    Maturity : date or str
        End date, or a term from the effective date such as "5Y".
    AsOf : date, optional
        Date a term Effective is counted from. Today if omitted; not used when Effective is a date.
    FixedPayFrequency : str, optional
        Fixed leg payment frequency: "Monthly", "Quarterly", "SemiAnnually", "Annually". Convention if omitted.
    FloatPayFrequency : str, optional
        Floating leg payment frequency. Convention if omitted.
    PaymentDelay : str or int, optional
        Lag from period end to payment, e.g. "2BD"; a number is days. Convention if omitted.
    FixedDayCount : str, optional
        Fixed leg day count: "Actual360", "Actual365", "ActualActual", "Thirty360", "ThirtyE360". Convention if omitted.
    FloatDayCount : str, optional
        Floating leg day count. Convention if omitted.
    FloatRateLookback : str or int, optional
        Observation shift back from each accrual day, e.g. "2BD". Convention if omitted.
    FloatRateLockout : str or int, optional
        Days before period end over which the last fixing is repeated, e.g. "2BD". Convention if omitted.
    FloatSpread : float, optional
        Spread added to the compounded rate, as a decimal. Zero if omitted.

    Returns
    -------
    str
        A Swap handle ("Swap;;;74086109689f") for the Pricing and Risk functions. The same
        contract always gives the same handle.

    Raises
    ------
    ValueError
        If RateIndex is not an overnight index (use FixedFloatSwap for a term index).
    ValidationException
        If Maturity is not after Effective.

    Notes
    -----
    The reset frequency, fixing calendar, fixing type, coupon type, caps and floors are fixed
    by the index's conventions here; FixedFloatSwap exposes them.

    Examples
    --------
    ``=QuantToolkit.IRProducts.OvernightIndexSwap(100000000, "USD.SOFR.1D", 0.038, "2BD", "5Y", $B$1)``
    """
    if not CurveKey.parse(str(RateIndex)).is_overnight:
        raise ValueError(f"{RateIndex!r} is not an overnight index; use FixedFloatSwap for a term index")
    return _fixed_float_swap(
        lib.OISSwap,
        Notional, RateIndex, FixedRate, Effective, Maturity, AsOf,
        FixedPayFrequency, FloatPayFrequency, PaymentDelay, FixedDayCount, FloatDayCount,
        FloatRateLookback=FloatRateLookback, FloatRateLockout=FloatRateLockout, FloatSpread=FloatSpread,
    )


@xl_func("IRProducts")
def BasisSwap(  # noqa: N802
    Notional,
    ReceiveIndex,
    PayIndex,
    Spread,
    Effective,
    Maturity,
    AsOf=None,
    SpreadOn=None,
):
    """Basis swap: one floating index against another in the same currency, plus a spread.

    Returns a BasisSwap handle. Positive Notional receives ReceiveIndex, negative pays it.

    Parameters
    ----------
    Notional : float
        Size and direction: positive receives ReceiveIndex and pays PayIndex, negative the reverse.
    ReceiveIndex : str
        An index as a curve key, e.g. "USD.FEDFUND.1D". Also supplies the spot convention.
    PayIndex : str
        The other index as a curve key, e.g. "USD.SOFR.1D".
    Spread : float
        Spread as a decimal (0.0005 for 5bp), added after compounding to the leg SpreadOn names.
    Effective : date or str
        Start date, or a term from AsOf such as "2BD".
    Maturity : date or str
        End date, or a term from the effective date such as "5Y".
    AsOf : date, optional
        Date a term Effective is counted from. Today if omitted; not used when Effective is a date.
    SpreadOn : str, optional
        "Receive" or "Pay": the index that carries the spread. If omitted, the shorter tenor of one index family,
        otherwise PayIndex.

    Returns
    -------
    str
        A BasisSwap handle ("BasisSwap;;;74086109689f") for the Pricing and Risk functions.

    Raises
    ------
    ValidationException
        If the two indices are the same or in different currencies, or Maturity is not after Effective.

    Notes
    -----
    A negative Notional reverses both cashflows and leaves the spread on the same index. Leg
    terms are each index's conventions.

    Examples
    --------
    ``=QuantToolkit.IRProducts.BasisSwap(100000000, "USD.FEDFUND.1D", "USD.SOFR.1D", 0.0002, "2BD", "5Y", $B$1)``
    """
    return _store("BasisSwap", lib.BasisSwap(
        notional=float(Notional),
        receive_index=str(ReceiveIndex).strip(),
        pay_index=str(PayIndex).strip(),
        spread=float(Spread) if given(Spread) else None,
        effective=date_or_term(Effective),
        maturity=date_or_term(Maturity),
        as_of=_as_of(AsOf),
        spread_on=str(SpreadOn).strip().lower() if given(SpreadOn) else None,
    ))


@xl_func("IRProducts")
def Deposit(Notional, RateIndex, Rate, Effective, Maturity, AsOf=None, DayCount=None):  # noqa: N802, N803
    """Cash deposit at a simple rate: principal out on the start date, back with interest at maturity.

    Returns a Deposit handle. Positive Notional lends, negative borrows.

    Parameters
    ----------
    Notional : float
        Size and direction: positive lends, negative borrows.
    RateIndex : str
        The index whose deposit conventions apply, as a curve key, e.g. "USD.SOFR.1D".
    Rate : float
        Simple rate as a decimal (0.043 for 4.30%).
    Effective : date or str
        Start date, or a term from AsOf such as "2BD".
    Maturity : date or str
        End date, or a term from the effective date such as "3M".
    AsOf : date, optional
        Date a term Effective is counted from. Today if omitted; not used when Effective is a date.
    DayCount : str, optional
        "Actual360", "Actual365", "ActualActual", "Thirty360", "ThirtyE360". Convention if omitted.

    Returns
    -------
    str
        A Deposit handle ("Deposit;;;74086109689f") for the Pricing and Risk functions.

    Raises
    ------
    ValueError
        If Maturity is not after Effective.

    Notes
    -----
    To calibrate to a deposit rate use QuantToolkit.Solver.DepositQuote instead.

    Examples
    --------
    ``=QuantToolkit.IRProducts.Deposit(10000000, "USD.SOFR.1D", 0.043, "2BD", "3M", $B$1)``
    """
    return _store("Deposit", _money_market(lib.Deposit, Notional, RateIndex, Rate, Effective, Maturity, AsOf, DayCount))


@xl_func("IRProducts")
def Fra(Notional, RateIndex, Rate, Effective, Maturity, AsOf=None, DayCount=None):  # noqa: N802, N803
    """Forward rate agreement: a fixed simple rate against the index over one forward period.

    Returns a Fra handle. Positive Notional receives fixed, negative pays fixed.

    Parameters
    ----------
    Notional : float
        Size and direction: positive receives fixed, negative pays fixed.
    RateIndex : str
        The index the FRA settles on, as a curve key, e.g. "USD.SOFR.1D".
    Rate : float
        Agreed rate as a decimal (0.0418 for 4.18%).
    Effective : date or str
        Start of the forward period: a date, or a term from AsOf such as "6M".
    Maturity : date or str
        End of the forward period: a date, or a term from the effective date such as "3M".
    AsOf : date, optional
        Date a term Effective is counted from. Today if omitted; not used when Effective is a date.
    DayCount : str, optional
        "Actual360", "Actual365", "ActualActual", "Thirty360", "ThirtyE360". Convention if omitted.

    Returns
    -------
    str
        A Fra handle ("Fra;;;74086109689f") for the Pricing and Risk functions.

    Raises
    ------
    ValueError
        If Maturity is not after Effective.

    Notes
    -----
    To calibrate to a FRA rate use QuantToolkit.Solver.FraQuote instead.

    Examples
    --------
    ``=QuantToolkit.IRProducts.Fra(50000000, "USD.SOFR.1D", 0.0418, "6M", "3M", $B$1)`` is a 6x9 FRA.
    """
    return _store("Fra", _money_market(lib.Fra, Notional, RateIndex, Rate, Effective, Maturity, AsOf, DayCount))


def _money_market(product, Notional, RateIndex, Rate, Effective, Maturity, AsOf, DayCount):  # noqa: N803
    """Build a ``Deposit`` or ``Fra`` from the cell values the two functions share."""
    return product(
        notional=float(Notional),
        rate_index=str(RateIndex).strip(),
        rate=float(Rate),
        effective=date_or_term(Effective),
        maturity=date_or_term(Maturity),
        as_of=_as_of(AsOf),
        day_count_method=enum_member(DayCountMethod, DayCount) if given(DayCount) else None,
    )


@xl_func("IRProducts")
def SofrFuture(Contracts, Ticker, EntryPrice=None, AsOf=None, Convexity=None):  # noqa: N802, N803
    """Position in a one-month or three-month SOFR future.

    Returns a SofrFuture handle. Positive Contracts is long, negative is short.

    Parameters
    ----------
    Contracts : float
        Number of contracts: positive is long, negative is short.
    Ticker : str
        Dealer ticker or exchange code: "SFRU26" or "SR3U26" (three-month), "SERU26" or "SR1U26" (one-month).
    EntryPrice : float, optional
        Price the position was opened at, e.g. 96.25. Without it the position has risk but no P&L.
    AsOf : date, optional
        Rejects a contract that has already ended. Required for a one-digit year such as "SFRU6".
    Convexity : float, optional
        Amount added to the curve's forward rate to give the futures rate, as a decimal. Zero if omitted.

    Returns
    -------
    str
        A SofrFuture handle ("SofrFuture;;;74086109689f") for the Pricing and Risk functions.

    Raises
    ------
    ValueError
        If Ticker is not a known contract, or has ended by AsOf.

    Notes
    -----
    A future is margined daily, so its PV is the P&L since EntryPrice and is not discounted. To
    calibrate to a futures price use QuantToolkit.Solver.FuturesQuote instead.

    Examples
    --------
    ``=QuantToolkit.IRProducts.SofrFuture(-250, "SFRZ26", 96.25, $B$1)``
    """
    return _store("SofrFuture", lib.SofrFuture(
        str(Ticker).strip(),
        contracts=float(Contracts),
        entry_price=float(EntryPrice) if given(EntryPrice) else None,
        convexity=float(Convexity) if given(Convexity) else 0.0,
        as_of=_as_of(AsOf),
    ))


_IS_PAYER = {"payer": True, "receiver": False}


@xl_func("IRProducts")
def Swaption(  # noqa: N802
    Notional,
    RateIndex,
    Strike,
    Expiry,
    SwapTenor,
    OptionType,
    AsOf=None,
    VolName=None,
):
    """European option to enter a fixed-float swap that starts spot from expiry.

    Returns a Swaption handle. Positive Notional buys the option, negative sells it.

    Parameters
    ----------
    Notional : float
        Swap size and option direction: positive buys the option, negative sells it. OptionType says which way
        the swap goes.
    RateIndex : str
        The swap's floating index as a curve key, e.g. "USD.SOFR.1D". Supplies the swap's conventions.
    Strike : float
        The swap's fixed rate as a decimal (0.04 for 4%).
    Expiry : date or str
        Expiry date, or a term from AsOf such as "1Y".
    SwapTenor : str
        Length of the underlying swap, e.g. "5Y".
    OptionType : str
        "Payer" (right to pay fixed) or "Receiver" (right to receive fixed).
    AsOf : date, optional
        Date a term Expiry is counted from. Today if omitted; not used when Expiry is a date.
    VolName : str, optional
        Name of the vols to price with, as given to SwaptionVols. RateIndex if omitted.

    Returns
    -------
    str
        A Swaption handle ("Swaption;;;74086109689f") for the Pricing and Risk functions.

    Raises
    ------
    ValueError
        If OptionType is not "Payer" or "Receiver", or Notional is zero.

    Notes
    -----
    Pricing needs vols in the market: pass the Calibration handle through
    QuantToolkit.Solver.SwaptionVols first.

    Examples
    --------
    ``=QuantToolkit.IRProducts.Swaption(100000000, "USD.SOFR.1D", 0.04, "1Y", "5Y", "Payer", $B$1)``
    """
    kind = str(OptionType).strip().lower()
    if kind not in _IS_PAYER:
        raise ValueError(f"unknown option type {OptionType!r}: use Payer or Receiver")
    notional = float(Notional)
    expiry = date_or_term(Expiry)
    if not isinstance(expiry, Date):
        expiry = (_as_of(AsOf) or Date.today()) + expiry
    return _store("Swaption", lib.Swaption(
        notional=abs(notional),
        position=1.0 if notional >= 0 else -1.0,
        rate_index=str(RateIndex).strip(),
        strike=float(Strike),
        expiry=expiry,
        swap_tenor=str(SwapTenor).strip(),
        payer=_IS_PAYER[kind],
        vol_name=str(VolName).strip() if given(VolName) else None,
    ))
