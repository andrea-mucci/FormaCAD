"""Small, independently checked conventions. No implicit user measurements."""

import re
from fractions import Fraction

from .decision import FAIL
from .evidence_check import marks
from .fusion import numeric
from .obligations import HINT
from .spec import TERM, require
from .witness import has


def alternatives(k, spans):
    rows = []
    for p in spans:
        s = p.quote.lower().replace("’", "'").replace("-", " ")
        if not (
            has(HINT[k], s)
            and has(
                r"between|or|choos\w*|options?|either|versus|weighing|torn|considering",
                s,
            )
        ):
            continue
        ns = [
            m
            for m in marks(s)
            if not (m.raw == "two" and re.match(" +(?:options|choices|values)", s[m.end :]))
        ]
        if len(ns) != 2:
            continue
        require(
            not has("radius|radii|per side|each side", s) or not has("diameter|total|diametral", s)
        )
        pair = tuple(Fraction(numeric(k, m, s, s)[0]) for m in ns)
        require(pair[0] != pair[1])
        rows.append((pair, p.index))
    (result,) = rows
    return result


def direction(k, value, p):
    """Allow a minority edge only if both endpoints and the operator are explicit."""
    t = TERM.fullmatch(value)
    require(t and t[1] != k)
    s = p.quote.lower()
    parent, op, offset = t.groups()
    if (
        k == "depth"
        and parent == "thickness"
        and op == "-"
        and has("beneath|remaining|underneath|left under|uncut|residual", s)
    ):
        require(not has("depth|deep", s))
        return
    if op in ("+", "-"):
        rx = (
            r"plus|more than|larger than|thicker than|greater than|wider than|longer than"
            if op == "+"
            else r"minus|less than|smaller than|thinner than|shorter than|narrower than"
        )
        require(len(marks(s)) == 1)
    else:
        rx = {
            "*": "twice|double",
            "/": "half",
            None: "equal to|same as|match|matches|follow|follows",
        }[op]
    m = has(rx, s)
    require(
        m
        and has(HINT[k], s[: m.start()])
        and has(
            HINT[parent],
            s if op in ("+", "-") and has("plus|minus", s) else s[m.end() :],
        )
    )


def unambiguous_expression(k, value, p):
    try:
        direction(k, value, p)
        return True
    except FAIL:
        return False
