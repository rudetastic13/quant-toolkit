"""Render the registered curve structure for inspection."""

from collections.abc import Mapping

from quant_toolkit.finance.markets.curves import DiscountCurve, YieldCurve
from quant_toolkit.finance.markets.ownership import components


def to_mermaid(views: Mapping[str, YieldCurve], owners: Mapping[int, str]) -> str:
    """The registered curves as a Mermaid flowchart.

    Registered keys are boxes; an alias key points (dotted) at the key owning its object;
    a composite points at its components with the component label and weight on the edge;
    unregistered curves are rounded nodes labelled by the component label that reaches them.
    """
    curves = {name: view.zero_curve for name, view in views.items()}
    lines = ["flowchart LR"]
    nodes = {name: f"K{index}" for index, name in enumerate(curves)}
    node_of = {key: nodes[owner] for key, owner in owners.items()}
    for index, (name, curve) in enumerate(curves.items()):
        lines.append(f'    K{index}["{name}"]')
        if node_of[id(curve)] != f"K{index}":
            lines.append(f"    K{index} -.->|same object| {node_of[id(curve)]}")
    drawn: set[int] = set()
    counter = 0

    def node(curve: DiscountCurve, label: str) -> str:
        nonlocal counter
        ident = node_of.get(id(curve))
        if ident is None:
            ident = f"L{counter}"
            counter += 1
            node_of[id(curve)] = ident
            lines.append(f'    {ident}(["{label}: {type(curve).__name__}, {curve.n_params} params"])')
        return ident

    def edges(curve: DiscountCurve, parent: str) -> None:
        if id(curve) in drawn:
            return
        drawn.add(id(curve))
        parts = components(curve)
        labels = getattr(curve, "labels", None) or tuple(str(i) for i in range(len(parts)))
        weights = getattr(curve, "weights", (1.0,) * len(parts))
        for label, weight, part in zip(labels, weights, parts):
            child = node(part, label)
            lines.append(f"    {parent} -->|{label} w={weight:g}| {child}")
            edges(part, child)

    for index, curve in enumerate(curves.values()):
        if node_of[id(curve)] == f"K{index}":
            edges(curve, node_of[id(curve)])
    return "\n".join(lines)
