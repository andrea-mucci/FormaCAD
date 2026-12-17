"""Read-only verifier with explicit source scope and directional dependency checks."""

import re
from fractions import Fraction

from .spec import TERM, require

INCOMPATIBLE = re.compile(
    r"\b(?:per (?:turn|side per|edge|face|pitch|end|revolution|wall)|each (?:end gap|face|flank)|"
    r"from (?:the )?(?:side|back|midpoint|underside)|measured (?:normally|along the normal)|"
    r"between (?:the )?(?:teeth|crests|peaks)|(?:minor|major|root|pitch|inside|inner) diameters?|"
    r"(?:clearance|gap|play) (?:along|in|on) (?:the )?(?:axis|end|axial)|"
    r"axial (?:allowance|clearance|gap|play)|(?:per|for each) (?:cycle|rib|band|flute)|"
    r"times|percent|quarter|at least|at most|up to|around (?:about|roughly)|approximately)\b"
)


def dependencies(design):
    out = {}
    values = design.resolve()
    for k, v in design.items:
        t = TERM.fullmatch(v)
        if t:
            driver, op, c = t.groups()
            scale = Fraction(2) if op == "*" else Fraction(1, 2) if op == "/" else Fraction(1)
            shift = Fraction(c) if op == "+" else -Fraction(c) if op == "-" else Fraction(0)
            require(values[k] == scale * values[driver] + shift)
            out[k] = dict(
                driver=driver,
                scale=str(scale),
                offset_mm=str(shift),
                resolved_mm=str(values[k]),
            )
    return out
