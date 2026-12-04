"""Validate single-source affine dependencies and lower them to CAD arithmetic."""

from copy import deepcopy
import re

from .hybrid_native import require
from .placement import STOCK, dimensions


def plan(request, edit=None):
    """Return independent and derived values, with dependencies in source-first order."""
    p = request["parameters"]
    dimensions(p)
    relations = request.get("relations", {})
    require(
        isinstance(relations, dict) and len(p) + len(relations) <= 64,
        "Expected at most 64 independent and derived parameters.",
    )
    dimensions(dict.fromkeys(relations, 0))
    require(
        not set(relations) & (p.keys() | STOCK),
        "Derived names must be separate from stock and independent parameters.",
    )
    if edit is not None:
        dimensions(edit)
        require(edit.keys() <= p.keys(), "Edit independent parameters only.")
    values = p | (edit or {})
    pending = set(relations)
    ordered = {}
    for link in relations.values():
        require(
            isinstance(link, dict)
            and set(link) == {"source", "scale", "offset"}
            and isinstance(link["source"], str),
            "Expected source, scale and offset for each relation.",
        )
        dimensions({k: link[k] for k in ("scale", "offset")})
        require(link["scale"] != 0, "An affine relation needs a nonzero scale.")
        require(link["source"] in p or link["source"] in relations, "Unknown relation source.")
    while pending:
        ready = sorted(k for k in pending if relations[k]["source"] in values)
        require(ready, "Cyclic dimension relations.")
        for k in ready:
            link = ordered[k] = relations[k].copy()
            values[k] = values[link["source"]] * link["scale"] + link["offset"]
            dimensions({k: values[k]})
            pending.remove(k)
    return values, ordered


def expand_parameters(request, edit=None):
    return plan(request, edit)[0]


def drivers(used, ordered):
    """Collect dependencies, including intermediate parameters without direct geometry."""
    names = set(used)
    for k in reversed(ordered):
        if k in names:
            names.add(ordered[k]["source"])
    return names


def lower(graph, ordered):
    """Inline typed arithmetic only in dimension fields. Preserve labels, IDs and operators."""
    expr = {}
    for k, d in ordered.items():
        source = expr.get(d["source"], d["source"])
        expr[k] = f"(({source})*({d['scale']!r})+({d['offset']!r}))"

    def sub(v):
        if isinstance(v, list):
            return [sub(x) for x in v]
        if isinstance(v, str):
            return re.sub(r"\b[a-z][a-z0-9_]*\b", lambda m: expr.get(m[0], m[0]), v)
        return v

    for node in graph["nodes"]:
        for key in node.keys() - {"id", "op", "a", "b", "axis", "plane"}:
            node[key] = sub(node[key])
    for guard in graph["metadata"]["guards"]:
        if guard["type"] == "positive":
            guard["expression"] = sub(guard["expression"])
        else:
            guard["profiles"] = [[kind, *sub(fields)] for kind, *fields in guard["profiles"]]
    graph["metadata"]["relations"] = deepcopy(ordered)
