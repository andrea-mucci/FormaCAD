"""Controlled English multi-source dimensions and independent edit probes."""

from copy import deepcopy
from fractions import Fraction
import math
import re

from .dimension_links import FIELDS
from .gen_data import ORDINAL
from .hybrid_native import require
from .unified_geometry import compile_graph, expand_parameters

NUM = r"(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+)?"
OWNER = rf"(?:(?:feature|operation)\s*#?\s*\d+|(?:{'|'.join(ORDINAL)}) (?:feature|operation)|plate|parent(?: boss)?)"
FIELD = r"(?:recess depth|pocket depth|x offset|y offset|x coordinate|y coordinate|diameter|height|recess|x|y|bore|mouth|length|width|depth|thickness|side|angle|tilt)"
REF = re.compile(
    rf"(?:(?:the|its) )?(?:({OWNER})(?:'s)? ({FIELD})|({FIELD}) (?:of|on|for) (?:(?:the|its) )?({OWNER}))"
)
OFFSET = re.compile(rf" (plus|minus|[+-]) ({NUM})\s*(mm|cm|in|degrees?|deg|°)$")
FACTOR = re.compile(
    rf"(?:(half|twice|double|a quarter|one quarter|one third)(?: of)?|([+-]?{NUM})(?: times|\s*\*)) "
)
ANGLES = {"angle", "tilt"}


def number(text):
    try:
        return float(Fraction(text))
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("Use a finite decimal or integer fraction.") from exc


def reference(text):
    m = REF.fullmatch(text)
    require(m, "Name a dimension such as feature 2 diameter, parent height or plate thickness.")
    owner = m[1] or m[4]
    field = m[2] or m[3]
    field = {"recess depth": "recess", "pocket depth": "recess"}.get(field, field.split()[0])
    if field == "depth" and owner != "plate":
        field = "recess"
    if owner.startswith("parent"):
        return "parent", field
    if owner == "plate":
        return "plate", field
    if owner.split()[0] in ORDINAL:
        return ORDINAL.index(owner.split()[0]) + 1, field
    return int(re.search(r"\d+", owner)[0]), field


def parse(text):
    """Return None for ordinary single-source sentences handled by Gen-1."""
    require(isinstance(text, str) and 0 < len(text) <= 600, "Supply one short relationship.")
    s = " ".join(
        text.lower()
        .strip()
        .removesuffix(".")
        .replace("×", "*")
        .replace("−", "-")
        .replace("’", "'")
        .split()
    )
    # Match only a multi-source operation. Three dimension mentions are a
    # target and at least two sources. Never silently drop an unparsed term.
    if len(REF.findall(s)) < 3 and not re.search(
        r"\b(midpoint|average|mean|sum|difference|halfway)\b", s
    ):
        return None
    m = re.fullmatch(
        r"(?:(?:set|make|keep|link|place) )?(.+?) (?:equal to|equal|equals|to|at|be|=|is) (.+)", s
    )
    require(m, "Use 'Set feature N field to ...' for a multi-source relationship.")
    i, field = reference(m[1])
    require(isinstance(i, int), "Target an existing feature dimension.")
    rhs = m[2]
    offset = 0.0
    if suffix := OFFSET.search(rhs):
        sign, n, unit = suffix.groups()
        require(
            (unit in ("deg", "degree", "degrees", "°")) == (field in ANGLES),
            "Offset units must match the target dimension.",
        )
        offset = (
            number(n) * {"cm": 10, "in": 25.4}.get(unit, 1) * (-1 if sign in ("minus", "-") else 1)
        )
        rhs = rhs[: suffix.start()]
    terms = []

    def add(part, scale):
        owner, key = reference(part)
        terms.append(dict(source=owner, source_field=key, scale=scale))

    pair = re.fullmatch(
        r"(?:the )?(midpoint|average|mean|sum|difference|halfway) (?:of|between) (.+?) and (.+)",
        rhs,
    )
    if pair:
        factor = 1 if pair[1] in ("sum", "difference") else 0.5
        add(pair[2], factor)
        add(pair[3], -factor if pair[1] == "difference" else factor)
    else:
        chunks = re.split(r" (plus|minus|[+-]) ", rhs)
        sign = 1
        for j, part in enumerate(chunks):
            if j % 2:
                sign = -1 if part in ("minus", "-") else 1
                continue
            scale = 1
            if f := FACTOR.match(part):
                scale = (
                    number(f[2])
                    if f[2]
                    else {
                        "half": 0.5,
                        "twice": 2,
                        "double": 2,
                        "a quarter": 0.25,
                        "one quarter": 0.25,
                        "one third": 1 / 3,
                    }[f[1]]
                )
                part = part[f.end() :]
            add(part, sign * scale)
    require(2 <= len(terms) <= 8, "Name two to eight source dimensions.")
    return dict(target=i, field=field, terms=terms, offset=offset, text=text, kind="linear")


def apply(a, link):
    """Attach a checked relationship atomically. Preserve earlier shared parameters."""
    r = deepcopy(a["request"])
    fs = r["features"]
    i, field = link["target"], link["field"]
    require(
        type(i) is int and 1 <= i <= len(fs) and field in FIELDS and field in fs[i - 1],
        "Unknown target dimension.",
    )
    f = fs[i - 1]
    target = f[field]
    values = expand_parameters(r)
    require(
        target == f"f{i}_{field}" and target in r["parameters"],
        "Target must have an independent starting value.",
    )
    terms = []
    for t in link["terms"]:
        owner, key = t["source"], t["source_field"]
        require((key in ANGLES) == (field in ANGLES), "Angle and length units must agree.")
        if owner == "plate":
            require(key in ("width", "depth", "thickness"), "Unknown plate dimension.")
            name = key
        else:
            j = f.get("parent") if owner == "parent" else owner
            require(
                type(j) is int and 1 <= j < i, "Name an earlier feature or the attached parent."
            )
            require(key in FIELDS and key in fs[j - 1], "Unknown source dimension.")
            name = fs[j - 1][key]
        require(isinstance(name, str), "Use a named dimension as the source.")
        scale = t["scale"]
        require(type(scale) in (int, float), "Expected a numeric scale.")
        if name.startswith("-"):
            name, scale = name[1:], -scale
        terms.append(dict(source=name, scale=scale))
    del r["parameters"][target]
    r.setdefault("relations", {})[target] = dict(terms=terms, offset=link["offset"])
    actual = expand_parameters(r)[target]
    require(
        math.isclose(actual, values[target], rel_tol=1e-10, abs_tol=1e-9),
        f"The relationship for {target} disagrees with its nominal measurement.",
    )
    compile_graph(r)
    pieces = [f"{t['scale']:+g} × {t['source']}" for t in terms]
    link["formula"] = " ".join(pieces).lstrip("+") + f" {link['offset']:+g}"
    a["request"] = r
    a["questions"].append(f"Should {target} follow {link['formula']} after edits?")


def cases():
    from .constraints2_eval import cases as generate

    yield from generate()


if __name__ == "__main__":
    from .constraints2_eval import main

    main()
