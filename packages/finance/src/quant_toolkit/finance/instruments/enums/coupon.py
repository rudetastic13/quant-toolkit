from quant_toolkit.common.containers.enums import SupportedIntEnum

from .rate_kind import RateKind


class CouponType(SupportedIntEnum):
    """Coupon style named by conventions and factory arguments.

    Contracts store a ``RateKind`` on their coupon rule. ``rate_kind`` translates a
    convention's coupon style when a factory builds a leg.
    """

    Unused = -2
    Custom = -1
    Zero = 0
    Fixed = 1
    Floating = 2
    ArithmeticAveraged = 3
    GeometricAveraged = 4

    @property
    def is_floating(self) -> bool:
        """True for index-linked coupons (simple float, arithmetic-averaged, compounded)."""
        return self in (CouponType.Floating, CouponType.ArithmeticAveraged, CouponType.GeometricAveraged)

    @property
    def needs_observation_grid(self) -> bool:
        """True for coupons that compound/average daily fixings (Tier-2 grid required)."""
        return self in (CouponType.ArithmeticAveraged, CouponType.GeometricAveraged)

    @property
    def rate_kind(self) -> RateKind:
        """How a period's rate is determined.

        Raises
        ------
        ValueError
            For ``Unused`` and ``Custom``, which name no single coupon rule.
        """
        try:
            return _RATE_KIND[self]
        except KeyError:
            raise ValueError(f"CouponType.{self.name} has no rate kind") from None


_RATE_KIND = {
    CouponType.Zero: RateKind.Fixed,
    CouponType.Fixed: RateKind.Fixed,
    CouponType.Floating: RateKind.Float,
    CouponType.ArithmeticAveraged: RateKind.Averaged,
    CouponType.GeometricAveraged: RateKind.Compounded,
}
