"""Worst-case diametral gaps in mm. Negative gaps denote possible interference.

ISO 286-2:2010, hole H7 and shaft classes h6, g6, k6. Table data cross-checked
against the following published limit tables (consulted 2026-12-23).
"""

from dataclasses import dataclass
from fractions import Fraction

from formacad.fdl.expr import amount, number

SOURCE = "https://calibr.pro/tables/iso-tolerance-chart/"
CROSS_CHECK = (
    "https://iteraio.com/en/hole-tolerance-fits/",
    "https://www.roymech.co.uk/Useful_Tables/ISO_Tolerances/ISO_286_2H.html",
    "https://www.roymech.co.uk/Useful_Tables/ISO_Tolerances/ISO_286_2s.html",
)

# Inclusive upper diameter (mm), IT7, IT6, g6 upper, k6 lower (µm).
_BANDS = (
    (3, 10, 6, -2, 0),
    (6, 12, 8, -4, 1),
    (10, 15, 9, -5, 1),
    (18, 18, 11, -6, 1),
    (30, 21, 13, -7, 2),
    (50, 25, 16, -9, 2),
    (80, 30, 19, -10, 2),
    (120, 35, 22, -12, 3),
    (180, 40, 25, -14, 3),
    (250, 46, 29, -15, 4),
    (315, 52, 32, -17, 4),
    (400, 57, 36, -18, 4),
    (500, 63, 40, -20, 5),
)


@dataclass(frozen=True)
class Fits:
    hole_mm: tuple[float, float]
    shaft_mm: tuple[float, float]
    clearance_mm: tuple[float, float]
    source: str = SOURCE


def limits(nominal_mm, iso: str, resolved=None) -> Fits:
    """Physical size ranges, independent of manufacturing method or inspection."""
    d = amount(nominal_mm, resolved or {})
    if not 0 < d <= 500:
        raise ValueError("ISO table only covers nominal diameters above 0 to 500 mm")
    if iso not in ("H7/h6", "H7/g6", "H7/k6"):
        raise ValueError("expected H7/h6, H7/g6 or H7/k6")
    _, it7, it6, g, k = next(row for row in _BANDS if d <= row[0])
    low = {"H7/h6": -it6, "H7/g6": g - it6, "H7/k6": k}[iso]
    high = low + it6
    if d + Fraction(low, 1000) <= 0:
        raise ValueError("shaft tolerance includes a nonpositive diameter")
    return Fits(
        (float(d), float(d + Fraction(it7, 1000))),
        (float(d + Fraction(low, 1000)), float(d + Fraction(high, 1000))),
        (-high / 1000, (it7 - low) / 1000),
    )


def clearance(spec: dict, resolved=None) -> tuple[float, float]:
    """Accept an ISO fit or one explicit nonnegative clearance with a declared basis."""
    if type(spec) is not dict:
        raise ValueError("expected fit object")
    if spec.keys() == {"nominal", "iso"}:
        return limits(spec["nominal"], spec["iso"], resolved).clearance_mm
    if spec.keys() != {"basis", "clearance"} or spec["basis"] not in ("per_side", "total"):
        raise ValueError("specify an ISO fit or clearance with per_side or total basis")
    gap = number(spec["clearance"], resolved or {})
    if gap < 0:
        raise ValueError("clearance cannot be negative")
    total = gap * 2 if spec["basis"] == "per_side" else gap
    return total, total
