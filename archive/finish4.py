"""Recognize one explicit outside finish and attach it to an editable plate request."""

from copy import deepcopy
from decimal import Decimal
import math
import re

from .hybrid_native import require

SELECTORS = {"vertical": "|Z", "top": ">Z", "bottom": "<Z"}
SIZE = r"(?P<size>(?:\d+(?:\.\d+)?|\.\d+))\s*(?P<unit>mm|millimet(?:re|er)s?|cm|centimet(?:re|er)s?|in|inch(?:es)?)"
EDGE = r"(?:(?:all|the|four|4|of|outside|outer|external|exterior|plate|stock) )*(?P<edge>vertical|upright|top|upper|bottom|lower)(?: (?:outside|outer|external|exterior|plate|stock))* (?:edges|rim|perimeter|corners)(?: of the (?:plate|stock))?"
VALUE = (
    rf"(?:(?:a|an) )?(?:(?:radius|size|setback|r)\s*(?:of |[=:] )?)?{SIZE}(?: (?:radius|setback))?"
)
ACTION = r"(?P<action>round(?: over)?|fillet|chamfer|bevel)"
PATTERNS = [
    re.compile(rf"{ACTION} {EDGE} (?:to |by |with |using |at )?{VALUE}"),
    re.compile(
        rf"(?:add |use |apply )?(?:a |an )?{VALUE} {ACTION}s? (?:to|on|along|around) {EDGE}"
    ),
    re.compile(
        rf"(?:add |use |apply )?(?:a |an )?{ACTION}s? (?:of |with )?{VALUE} (?:to|on|along|around) {EDGE}"
    ),
]
CUE = re.compile(
    r"\b(?:fillets?|chamfers?|bevels?|roundovers?|rounding)\b|\b(?:round|rounded)\s+(?:(?:over|all|the|four|4|of|outside|outer|external|exterior|vertical|upright|top|upper|bottom|lower|plate|stock)\s+)*(?:edges?|rim|perimeter|corners?)\b",
    re.I,
)
AMBIGUOUS = "Specify one exterior edge group and size, for example 'Fillet the four outside vertical edges to radius 2 mm.'"


def parse(text):
    s = " ".join(text.lower().split()).strip(" ,")
    for pattern in PATTERNS:
        if m := pattern.fullmatch(s):
            kind = "fillet" if m["action"].startswith(("round", "fillet")) else "chamfer"
            require(
                not (kind == "chamfer" and re.search(r"\b(?:radius\b|r(?=\s*\d))", s)), AMBIGUOUS
            )
            require(not (kind == "fillet" and "setback" in s), AMBIGUOUS)
            edge = {"upright": "vertical", "upper": "top", "lower": "bottom"}.get(
                m["edge"], m["edge"]
            )
            require(not (edge == "vertical" and re.search(r"\b(?:rim|perimeter)\b", s)), AMBIGUOUS)
            require(not (edge != "vertical" and "corners" in s), AMBIGUOUS)
            unit = m["unit"]
            scale = 25.4 if unit.startswith("in") else 10 if unit.startswith("c") else 1
            size = float(Decimal(m["size"]) * Decimal(str(scale)))
            require(math.isfinite(size) and 0.01 < size <= 1000, "Invalid finish size.")
            return dict(kind=kind, edges=edge, size=size, text=text, source=m["size"] + " " + unit)
    raise ValueError(AMBIGUOUS)


def split(prompt):
    """Strip a separate finish sentence. Keep all other operation and link text."""
    from . import gen

    require(isinstance(prompt, str) and 0 < len(prompt) <= 6000, "Supply a short CAD description.")
    parts = gen.SENTENCE.split(prompt.strip().removesuffix("."))
    matches = [i for i, s in enumerate(parts) if CUE.search(s)]
    if not matches:
        return prompt, None
    require(len(matches) == 1, AMBIGUOUS)
    i = matches[0]
    spec = parse(parts[i].strip())
    del parts[i]
    body = ". ".join(s.strip() for s in parts)
    _, commands = gen.split(body)
    require(i >= len(parts) - len(commands), "Put the finish after all operation measurements.")
    return body + ".", spec


def validate(finish):
    require(
        isinstance(finish, dict)
        and set(finish) == {"kind", "edges", "size"}
        and finish["kind"] in ("fillet", "chamfer")
        and isinstance(finish["edges"], str)
        and finish["edges"] in SELECTORS
        and finish["size"] == "finish_size",
        "Invalid plate finish.",
    )


def apply(proposal, spec):
    from .unified_geometry import compile_graph

    if spec is None:
        return proposal
    a = deepcopy(proposal)
    r = a["request"]
    require(
        "finish" not in r and "finish_size" not in r["parameters"],
        "Only one outside finish is supported.",
    )
    r["finish"] = dict(kind=spec["kind"], edges=spec["edges"], size="finish_size")
    validate(r["finish"])
    r["parameters"]["finish_size"] = spec["size"]
    compile_graph(r)
    a.setdefault("bindings", []).append(
        dict(parameter="finish_size", field="finish_size", source=spec["source"])
    )
    a.setdefault("questions", []).append(
        f"Apply the {spec['size']:g} mm {spec['kind']} to all four {spec['edges']} exterior plate edges, leaving cut rims and bosses untouched?"
    )
    a["finish_spec"] = deepcopy(spec)
    return a


def clearance(finish, width, depth, thickness, size, profiles):
    """Conservatively enclose each feature footprint, including tilted cuts, in the finished stock."""
    validate(finish)
    require(
        size > 0.01 and 2 * size + 0.01 < min(width, depth),
        "Finish must leave straight plate edges.",
    )
    vertical = finish["edges"] == "vertical"
    require(vertical or size + 0.01 < thickness, "Rim finish must leave a side wall.")
    for _, x, y, a, b in profiles:
        dx = width / 2 - abs(x) - a
        dy = depth / 2 - abs(y) - b
        if not vertical:
            ok = min(dx, dy) > size
        elif finish["kind"] == "chamfer":
            ok = dx + dy > size
        else:
            ok = math.hypot(max(size - dx, 0), max(size - dy, 0)) < size
        require(
            ok, "Feature envelope reaches the exterior finish. Move it inward or reduce the finish."
        )


def removed_volume(finish, width, depth, thickness, size):
    """Integrate the area lost from each horizontal rectangular section."""
    rounded = finish["kind"] == "fillet"
    if finish["edges"] == "vertical":
        return thickness * size**2 * ((4 - math.pi) if rounded else 2)
    first = size**2 * (1 - math.pi / 4 if rounded else 1 / 2)
    second = size**3 * (5 / 3 - math.pi / 2 if rounded else 1 / 3)
    return 2 * (width + depth) * first - 4 * second
