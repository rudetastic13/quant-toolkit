"""Rates products built directly from trader terms."""

from .iro import Swaption
from .money_market import Deposit, Fra
from .stir import CONTRACTS, FuturesContract, SofrFuture, parse_ticker
from .vir import BasisSwap, FixedFloatSwap, OISSwap

__all__ = [
    "BasisSwap",
    "CONTRACTS",
    "Deposit",
    "FixedFloatSwap",
    "Fra",
    "FuturesContract",
    "OISSwap",
    "SofrFuture",
    "Swaption",
    "parse_ticker",
]
