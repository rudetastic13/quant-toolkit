"""Scalar checks shared by low-level contract validators."""

from math import isfinite


def finite_amount(value: object) -> bool:
    """Accept finite numeric amounts, excluding booleans and enum codes."""
    return (isinstance(value, float) or type(value) is int) and isfinite(value)
