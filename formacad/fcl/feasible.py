"""One private, in-memory review session. Read-only and independent of all answer keys."""

from fractions import Fraction

from .spec import FIELDS, TERM, UNITS, require

CONVENTIONS = {
    "transmission": "Two keyed spur gears, bearing envelopes, split retaining clips. Diametral and total keyway clearance. Backlash is total circumferential. No force or lifetime assessment.",
    "spindle": "Five solids. Bearing envelopes only. The diameter gap is total clearance. A square key sits under the hub. No threads, load or life calculation.",
    "ornament": "Interlaced ribs on a hollow curved body. Relief is outward and wall thickness is radial. Positive twist is CCW from above.",
    "vase": "The four outside diameters describe the mean profile before relief. A crest adds the amplitude to the radius. The radial taper runs from the cavity floor to the rim. Twist is counterclockwise from above.",
    "gears": "20 degree external spur gears. Both wheels turn freely on fixed centred shafts. Backlash is the total circular value. This does not model a keyed drive, force or tooth strength.",
    "plate": "The plate has one centered circular blind pocket on the top face. Length follows X and width follows Y.",
}

BOUNDS = {
    "transmission": [
        (1.75, 2.5),
        (18, 36),
        (18, 36),
        (10, 18),
        (12, 16),
        (3, 4.5),
        ("0.06", "0.20"),
        ("0.18", "0.34"),
    ],
    "spindle": [(20, 40), (14, 36), (36, 80), (24, 64), (5, 10), ("0.06", "0.20")],
    "ornament": [
        (50, 90),
        (45, 85),
        (8, 24),
        (110, 170),
        (3, 6),
        (4, 12),
        (5, 10),
        (2, 4),
        (2, 7),
        (15, 60),
    ],
    "gears": [(1, 3), (18, 48), (18, 48), (4, 18), (5, 16), (3, 15), ("0.15", "0.35")],
    "vase": [
        (55, 90),
        (45, 75),
        (75, 110),
        (50, 85),
        (110, 170),
        (2, 6),
        (2, 6),
        (4, 12),
        (5, 12),
        (1, 3),
        (30, 150),
    ],
    "plate": [("0.1", 500), ("0.1", 500), ("0.1", 100), ("0.1", 500), ("0.1", 100)],
}


def possible(r):
    # With one missing quantity every supported dependency is affine in that quantity.
    # Compare exact open/closed intervals, including constraints with a common driver.
    if not r.missing:
        return
    f = r.family
    facts = r.factmap()

    def values(x):
        known = {r.missing: Fraction(x)}

        def evaluate(k):
            if k not in known:
                s = facts[k]
                t = TERM.fullmatch(s)
                if not t:
                    known[k] = Fraction(s)
                else:
                    v = evaluate(t[1])
                    n = Fraction(t[3] or 1)
                    known[k] = {
                        "+": v + n,
                        "-": v - n,
                        "*": v * n,
                        "/": v / n,
                        None: v,
                    }[t[2]]
            return known[k]

        v = {k: evaluate(k) for k in FIELDS[f]}
        for k, (a, z) in zip(v, BOUNDS[f], strict=True):
            yield v[k] - Fraction(a), False
            yield Fraction(z) - v[k], False
        if f == "transmission":
            yield 10 * v["key"] - 2 * v["shaft"], False
            yield 3 * v["shaft"] - 10 * v["key"], False
        elif f == "spindle":
            yield v["shaft"] - v["seat"] - 3, False
            yield v["seat"] + 8 - v["shaft"], False
            yield v["hub"] - v["shaft"] - 16, False
            yield v["key"] * 10 - v["shaft"] * 2, False
            yield v["shaft"] * 3 - v["key"] * 10, False
        elif f == "ornament":
            return
        elif f == "gears":
            yield v["bore"] - v["shaft"] - Fraction(1, 5), False
            yield v["module"] * Fraction(22, 100) - v["backlash"], False
            for k in ("driver", "driven"):
                # Tooth counts can never appear in a length binding.
                yield (v[k] - Fraction(5, 2)) * v["module"] - v["bore"] - 4, False
        else:
            checks = (
                [("length", "width"), ("width", "diameter"), ("thickness", "depth")]
                if f == "plate"
                else [(k, "waist") for k in ("foot", "mouth")]
                + [("shoulder", k) for k in ("foot", "mouth")]
            )
            for larger, smaller in checks:
                yield v[larger] - v[smaller], True

    lo, hi = (Fraction(0), True), (Fraction(1000000), True)
    for (offset, strict), (one, _) in zip(values(0), values(1), strict=True):
        slope = one - offset
        if slope > 0:
            lo = max(lo, (-offset / slope, strict))
        elif slope < 0:
            hi = max(hi, (offset / -slope, strict))
        else:
            require(offset > 0 if strict else offset >= 0)
    # Literal precision is six decimal places, counts are integers.
    scale = 1 if UNITS[r.missing] == "count" else 1000000
    import math

    bottom, top = lo[0] * scale, hi[0] * scale
    require(
        math.ceil(bottom) + int(lo[1] and bottom.denominator == 1)
        <= math.floor(top) - int(hi[1] and top.denominator == 1)
    )
