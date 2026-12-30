"""Resolve aliases and parameter ownership across all registered currencies."""

from collections.abc import Iterator, Mapping
from typing import NamedTuple

from quant_toolkit.finance.markets.curves import DiscountCurve, YieldCurve


def components(curve: DiscountCurve) -> tuple[DiscountCurve, ...]:
    """A composite's components; an atom has none."""
    return tuple(getattr(curve, "components", ()))


def _atoms(curve: DiscountCurve, depth: int = 0) -> Iterator[tuple[DiscountCurve, int]]:
    """Every atom under ``curve`` with its depth (composite levels below ``curve``), in parameter order."""
    parts = components(curve)
    if not parts:
        yield curve, depth
        return
    for part in parts:
        yield from _atoms(part, depth + 1)


def contains_curve(curve: DiscountCurve, target: DiscountCurve) -> bool:
    """Whether ``target`` appears anywhere under ``curve`` (by identity), ``curve`` itself included."""
    if curve is target:
        return True
    return any(contains_curve(part, target) for part in components(curve))


class CurveOwnership(NamedTuple):
    """Owners by object identity and distinct atoms in each owner's parameter order."""

    roots: dict[int, str]
    leaves: dict[int, str]
    blocks: dict[str, tuple[DiscountCurve, ...]]


def resolve_ownership(views: Mapping[str, YieldCurve]) -> CurveOwnership:
    """Prefer direct registrations, then shorter paths, projection keys and registration order.

    Two distinct composites tied for the same unregistered atom are ambiguous.
    Aliases of a single composite count as one path.
    """
    roots: dict[int, str] = {}
    for name, view in views.items():
        key = id(view.zero_curve)
        previous = roots.get(key)
        if previous is None or (view.key.is_projection and not views[previous].key.is_projection):
            roots[key] = name

    paths: dict[int, list[tuple[int, bool, str]]] = {}
    ordered: dict[str, dict[int, DiscountCurve]] = {name: {} for name in views}
    for name in roots.values():
        view = views[name]
        for atom, depth in _atoms(view.zero_curve):
            ordered[name][id(atom)] = atom
            paths.setdefault(id(atom), []).append((depth, not view.key.is_projection, name))

    leaves: dict[int, str] = {}
    for key, candidates in paths.items():
        depth, discount, owner = min(candidates, key=lambda path: path[:2])
        if len(candidates) > 1:
            rivals = {name for d, kind, name in candidates if d == depth and kind == discount and name != owner}
            if rivals:
                raise ValueError(
                    f"{ordered[owner][key]!r} is reached at the same depth by {owner!r} and "
                    f"{sorted(rivals)!r}; register it under its own key"
                )
        leaves[key] = owner

    blocks = {
        name: tuple(atom for key, atom in atoms.items() if leaves[key] == name) for name, atoms in ordered.items()
    }
    return CurveOwnership(roots, leaves, blocks)
