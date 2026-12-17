"""Optional explicit acceptance checks on a complete proposal, in the original units."""

import re
from fractions import Fraction

from .ground import segment
from .obligations import Issue
from .spec import NUM, require

NAMES = {
    "remaining stock": "floor",
    "pocket floor thickness": "floor",
    "x edge margin": "edge_x",
    "y edge margin": "edge_y",
    "gear centre distance": "centre_distance",
    "gear center distance": "centre_distance",
    "driver pitch diameter": "driver_pitch_diameter",
    "driven pitch diameter": "driven_pitch_diameter",
    "common keyway width": "keyway_width",
    "keyway width": "keyway_width",
    "bearing bore diameter": "bearing_bore",
    "journal step": "journal_step",
    "radial clearance": "radial_clearance",
    "cavity depth": "cavity_depth",
    "rim inside diameter": "rim_inside_diameter",
    "mean rim inside diameter": "rim_inside_mean_diameter",
    "rib spacing": "rib_pitch_angle",
    "flute spacing": "flute_pitch_angle",
}

CLAIM = re.compile(
    r"(?i:(?:check|verify) (?:that )?(?:the )?("
    + "|".join(NAMES)
    + r") (?:is |equals )?)("
    + NUM
    + r")\s*(mm|cm|deg|degrees|°)"
)


def split(text):
    spans = segment(text)
    checks = []
    for p in spans:
        if m := CLAIM.fullmatch(p.quote):
            require(p.index > 1)
            label = m[1].lower()
            key = NAMES[label]
            unit = "mm" if m[3] in ("mm", "cm") else "deg"
            n = Fraction(m[2]) * (10 if m[3] == "cm" else 1)
            require(n > 0 and all(row[1] != key for row in checks))
            checks.append((p, key, n, unit))
        elif checks or re.match("(?i)(check|verify)\\b", p.quote):
            raise Issue("unsupported check", p.index, p.quote)
    return (text[: checks[0][0].start] if checks else text), checks


def confirm(checks, nominal):
    rows = []
    for p, key, n, unit in checks:
        info = nominal["derived"].get(key)
        if not info or unit != info["unit"] or Fraction(info["value"]) != n:
            raise Issue("derived measurement mismatch", p.index, p.quote)
        rows.append(dict(source=vars(p), quantity=key, **info))
    return rows
