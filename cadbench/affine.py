"""Validate affine dependencies and lower them to CAD arithmetic."""

from copy import deepcopy
import re

from .hybrid_native import require
from .placement import STOCK, dimensions


def terms(link):
    if "terms" in link:
        return link["terms"]
    return [dict(source=link["source"], scale=link["scale"])]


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
            and set(link) in ({"source", "scale", "offset"}, {"terms", "offset"}),
            "Expected source, scale and offset or weighted terms and offset.",
        )
        dimensions({"offset": link["offset"]})
        if "terms" in link:
            require(
                isinstance(link["terms"], list) and 2 <= len(link["terms"]) <= 8,
                "Use two to eight source terms.",
            )
        seen = set()
        for term in terms(link):
            require(
                isinstance(term, dict)
                and set(term) == {"source", "scale"}
                and isinstance(term["source"], str),
                "Expected a named source and scale.",
            )
            source = term["source"]
            dimensions({"scale": term["scale"]})
            require(term["scale"] != 0, "An affine relation needs a nonzero scale.")
            require(source in p or source in relations, "Unknown relation source.")
            require(source not in seen, "Combine repeated sources into one term.")
            seen.add(source)
    while pending:
        ready = sorted(
            k for k in pending if all(t["source"] in values for t in terms(relations[k]))
        )
        require(ready, "Cyclic dimension relations.")
        for k in ready:
            link = ordered[k] = deepcopy(relations[k])
            values[k] = sum(values[t["source"]] * t["scale"] for t in terms(link)) + link["offset"]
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
            names.update(t["source"] for t in terms(ordered[k]))
    return names


def lower(graph, ordered):
    """Inline typed arithmetic only in dimension fields. Preserve labels, IDs and operators."""
    expr = {}
    for k, d in ordered.items():
        parts = []
        for t in terms(d):
            source = expr.get(t["source"], t["source"])
            parts.append(f"({source})*({t['scale']!r})")
        expr[k] = "(" + "+".join(parts) + f"+({d['offset']!r}))"
        # Bound expansion here, before another relation can duplicate the expression.
        require(len(expr[k]) <= 4096, "Expanded dimension expression too long.")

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
