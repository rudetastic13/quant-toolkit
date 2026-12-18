"""Rate calculations shared by coupon contracts and per-period pricing columns."""

from quant_toolkit.common.containers.enums import SupportedIntEnum


class RateKind(SupportedIntEnum):
    """How one period's coupon rate is determined.

    The integer values are also the engine codes in the compiled rate_kind column.
    A schedule may use several codes over its life.
    """

    Fixed = 0
    Float = 1
    Compounded = 2
    Averaged = 3

    @property
    def is_floating(self) -> bool:
        """Whether a period needs an index fixing or projection."""
        return self is not RateKind.Fixed

    @property
    def needs_observation_grid(self) -> bool:
        """Whether the rate aggregates multiple observations within a period."""
        return self in (RateKind.Compounded, RateKind.Averaged)
