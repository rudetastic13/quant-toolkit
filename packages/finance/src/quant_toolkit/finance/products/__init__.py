"""Tradable products built from composed legs.

Grouped by desk: ``vir`` holds vanilla interest-rate swaps, ``stir`` short-term rate products
and ``iro`` interest-rate options. Products store contractual terms only and validate on
construction; pricers are registered in ``quant_toolkit.finance.pricing.pricers``.
"""

from .iro import Swaption
from .stir import CONTRACTS, FuturesContract, SofrFuture, parse_ticker
from .vir import FixedFloatSwap, OISSwap

__all__ = ["CONTRACTS", "FixedFloatSwap", "FuturesContract", "OISSwap", "SofrFuture", "Swaption", "parse_ticker"]
