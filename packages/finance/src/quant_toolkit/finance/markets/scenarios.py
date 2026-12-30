"""Pure curve substitutions for market scenarios, preserving shared components."""

from collections.abc import Iterable, Mapping

import numpy as np

from quant_toolkit.finance.markets.curves import CompositeCurve, DiscountCurve, YieldCurve
from quant_toolkit.finance.markets.ownership import components, contains_curve


def _rebind_views(views: Mapping[str, YieldCurve], replacements: dict[int, DiscountCurve]) -> dict[str, YieldCurve]:
    """Replace curves by identity in one traversal of the registered views."""
    memo: dict[int, DiscountCurve] = {}

    def bind(curve: DiscountCurve) -> DiscountCurve:
        key = id(curve)
        if key in memo:
            return memo[key]
        if key in replacements:
            new = replacements.pop(key)
        elif isinstance(curve, CompositeCurve):
            new = curve.map_components(bind)
        else:
            # Other DiscountCurve implementations can expose components and implement replace().
            new = curve
            for part in components(curve):
                moved = bind(part)
                if moved is not part:
                    new = new.replace(part, moved)
        memo[key] = new
        return new

    result = {}
    for name, view in views.items():
        curve = bind(view.zero_curve)
        result[name] = view if curve is view.zero_curve else view.with_zero_curve(curve)
    if replacements:
        raise ValueError("parameter update refers to an atom outside this market")
    return result


def with_curve(views: Mapping[str, YieldCurve], view: YieldCurve, *, move_aliases: bool) -> dict[str, YieldCurve]:
    """Replace the named view, carrying its existing fixings when none were supplied."""
    previous = views.get(view.name)
    if previous is not None and view.historical_fixings is None and previous.historical_fixings is not None:
        view = view.with_historical_fixings(previous.historical_fixings)
    if previous is not None and previous.zero_curve is not view.zero_curve:
        if contains_curve(view.zero_curve, previous.zero_curve):
            raise ValueError(
                f"'{view.name}' would be redefined in terms of the curve it holds; that is an assembly step "
                "(market[key] = ...), not a scenario"
            )
        if move_aliases:
            result = _rebind_views(views, {id(previous.zero_curve): view.zero_curve})
            result[view.name] = view
            return result
    return {**views, view.name: view}


def with_atom_params(
    views: Mapping[str, YieldCurve], updates: Iterable[tuple[DiscountCurve, np.ndarray]]
) -> dict[str, YieldCurve]:
    """Replace each distinct atomic parameter block once, including shared bases."""
    replacements = {}
    for atom, params in updates:
        if components(atom) or id(atom) in replacements:
            raise ValueError("expected distinct curve atoms")
        replacements[id(atom)] = atom.with_params(params)
    return _rebind_views(views, replacements)


def parameter_updates(
    name: str, atoms: tuple[DiscountCurve, ...], values: float | np.ndarray, *, bump: bool
) -> Iterable[tuple[DiscountCurve, np.ndarray]]:
    """Split an absolute vector or scalar/vector bump in the owner's parameter order."""
    if not atoms:
        raise ValueError(f"'{name}' owns no parameters: every atom it reaches belongs to another key")
    vector = np.asarray(values, dtype=np.float64)
    if bump and vector.ndim == 0:
        for atom in atoms:
            yield atom, atom.params + vector
        return
    size = sum(atom.n_params for atom in atoms)
    if vector.shape != (size,):
        description = "a bump of shape" if bump else "shape"
        raise ValueError(f"'{name}' owns {size} parameters; got {description} {vector.shape}")
    start = 0
    for atom in atoms:
        stop = start + atom.n_params
        block = vector[start:stop]
        yield atom, atom.params + block if bump else block
        start = stop
