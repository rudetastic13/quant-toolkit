"""Curve-level enums: the coordinate space a curve interpolates in, its extrapolation, and
the named ``(space, scheme)`` pairs used by config / Excel."""

from __future__ import annotations

from enum import Enum, IntEnum, auto

from quant_toolkit.common.math.interpolation import Cubic, Interpolator, Linear, Quadratic


class CurveSpace(Enum):
    """Coordinate the interpolator works in.  The curve owns the transform to and from DF."""

    LogDF = auto()  # y = ln DF(x)
    ZeroRate = auto()  # y = r(x), DF = exp(-r * x / 365): continuously compounded, Act/365


class RateExtrapolator(IntEnum):
    """Behaviour beyond the last pillar.  Queries before the origin are always rejected."""

    FlatForward = 1  # continue the terminal instantaneous forward
    NotAllowed = 2


class CurveInterpolator(IntEnum):
    """Named ``(space, scheme)`` pairs: a parse table for config and Excel.

    ``resolve()`` returns the objects the curve is actually built from; code that constructs
    curves directly should pass a :class:`CurveSpace` and an interpolator instance instead.
    """

    LogLinearDF = 1
    LogCubicDF = 2
    RateLinear = 3
    RateQuadratic = 4
    RateCubic = 5

    def resolve(self) -> tuple[CurveSpace, Interpolator]:
        return _SCHEMES[self]

    @property
    def is_local(self) -> bool:
        """Whether changing a node value can affect only its adjacent intervals."""
        return self.resolve()[1].is_local


_SCHEMES: dict[CurveInterpolator, tuple[CurveSpace, Interpolator]] = {
    CurveInterpolator.LogLinearDF: (CurveSpace.LogDF, Linear()),
    CurveInterpolator.LogCubicDF: (CurveSpace.LogDF, Cubic()),
    CurveInterpolator.RateLinear: (CurveSpace.ZeroRate, Linear()),
    CurveInterpolator.RateQuadratic: (CurveSpace.ZeroRate, Quadratic()),
    CurveInterpolator.RateCubic: (CurveSpace.ZeroRate, Cubic()),
}

__all__ = ["CurveInterpolator", "CurveSpace", "RateExtrapolator"]
