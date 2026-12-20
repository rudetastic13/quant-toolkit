"""European exercise terms and admissible underlyings."""

from dataclasses import replace

import pytest

from quant_toolkit.common.object import ValidationException
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.instruments.enums import PrincipalExchange
from quant_toolkit.finance.instruments.leg import Principal
from quant_toolkit.finance.products import OISSwap, Swaption

pytestmark = pytest.mark.unit
EXPIRY = Date(2027, 6, 1)


def test_sold_payer_matches_an_explicit_pay_fixed_swap():
    swap = OISSwap(notional=-1e6, fixed_rate=0.04, tenor="5Y", as_of=EXPIRY)
    option = Swaption(underlying=swap, expiry=EXPIRY, position=-1)
    assert option.payer and option.strike == 0.04
    quoted = Swaption(notional=1e6, strike=0.04, swap_tenor="5Y", expiry="1Y", as_of=Date(2026, 6, 1), position=-1)
    assert option.underlying.legs == quoted.underlying.legs
    with pytest.raises(ValidationException, match="expiry"):
        replace(option, expiry=swap.fixed_leg.maturity)


def test_explicit_underlying_also_requires_positive_size():
    swap = OISSwap(notional=0.0, fixed_rate=0.04, tenor="5Y", as_of=EXPIRY)
    with pytest.raises(ValidationException, match="annuity"):
        Swaption(underlying=swap, expiry=EXPIRY)


def test_principal_cannot_enter_unit_coupon_annuity():
    swap = OISSwap(notional=-1e6, fixed_rate=0.04, tenor="5Y", as_of=EXPIRY)
    principal = Principal(1e6, exchange=PrincipalExchange.Final)
    exchanged = replace(
        swap,
        fixed_leg=swap.fixed_leg.replace(principal=principal),
        floating_leg=swap.floating_leg.replace(principal=principal),
    )
    with pytest.raises(ValidationException) as exc:
        Swaption(underlying=exchanged, expiry=EXPIRY)
    assert {issue.path for issue in exc.value.result.failures} == {
        "underlying.fixed_leg.principal.exchange",
        "underlying.floating_leg.principal.exchange",
    }
