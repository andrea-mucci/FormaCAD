"""Exact nominal geometry checks and single-field constraint projection.

No CAD imports, benchmark labels, model votes or search over suggested values.
The formulae describe the nominal construction. The checker for the generated
solids is still required, especially for polygon chords, motion and splines."""

from fractions import Fraction
from math import ceil, floor

from .feasible import BOUNDS
from .ground import Reading
from .spec import FIELDS, TERM, UNITS, Design, envelope, expr, require, wire

BASIS = {
    "plate": "One centered circular blind cut from the top of rectangular stock.",
    "gears": "External spur pair on fixed shafts. Root radius uses 1.25 modules of dedendum.",
    "spindle": "Five bodies. The total clearance applies to diameters and keyway widths.",
    "transmission": "Keyed external spur pair. Includes bearing envelopes and split clips.",
    "vase": "Four mean outside diameters before fluting. The radial wall tapers from floor to lip.",
    "ornament": "Outside profile before outward ribs. A smooth cavity follows the base radial profile.",
}

LIMITS = (
    "Nominal arithmetic only. Requires independent checks on built and reopened solids. "
    "Does not establish motion clearance, spline extrema, normal wall thickness or strength."
)


def _exact(value):
    """Emit a finite decimal when possible, otherwise an exact ratio."""
    n = Fraction(value)
    den = n.denominator
    digits = 0
    while den > 1:
        if den % 2 == 0:
            den //= 2
        elif den % 5 == 0:
            den //= 5
        else:
            return str(n)
        digits += 1
    whole, part = divmod(abs(n.numerator) * 10**digits // n.denominator, 10**digits)
    suffix = f".{part:0{digits}d}".rstrip("0") if part else ""
    return ("-" if n < 0 else "") + str(whole) + suffix


def _constraints(family, v):
    """Yield named signed margins. Positive is feasible, zero only for weak tests.

    Each term is affine in a single missing field. Tooth counts never depend on
    any length, so even the module times count term has this property.
    """
    for k, (low, high) in zip(FIELDS[family], BOUNDS[family], strict=True):
        yield k + " lower bound", v[k] - Fraction(str(low)), False, UNITS[k]
        yield k + " upper bound", Fraction(str(high)) - v[k], False, UNITS[k]
    if family == "plate":
        yield "stock length exceeds width", v["length"] - v["width"], True, "mm"
        yield "side material per edge", (v["width"] - v["diameter"]) / 2, True, "mm"
        yield "material under pocket", v["thickness"] - v["depth"], True, "mm"
    if family in ("spindle", "transmission"):
        yield "key at least 20% of shaft", v["key"] - v["shaft"] / 5, False, "mm"
        yield "key at most 30% of shaft", 3 * v["shaft"] / 10 - v["key"], False, "mm"
        yield "fit above 0.02 mm per side", v["gap"] / 2 - Fraction(1, 50), True, "mm"
    if family == "spindle":
        step = (v["shaft"] - v["seat"]) / 2
        yield "journal step at least 1.5 mm", step - Fraction(3, 2), False, "mm"
        yield "journal step at most 4 mm", 4 - step, False, "mm"
        yield (
            "hub OD exceeds shaft OD by at least 16 mm",
            v["hub"] - v["shaft"] - 16,
            False,
            "mm",
        )
    if family == "gears":
        yield (
            "diametral fit at least 0.2 mm",
            v["bore"] - v["shaft"] - Fraction(1, 5),
            False,
            "mm",
        )
        yield (
            "backlash limit",
            Fraction(11, 50) * v["module"] - v["backlash"],
            False,
            "mm",
        )
        for k in ("driver", "driven"):
            root = (v[k] - Fraction(5, 2)) * v["module"] / 2
            yield (
                k + " nominal root web at least 2 mm",
                root - v["bore"] / 2 - 2,
                False,
                "mm",
            )
    if family in ("ornament", "vase"):
        yield "cavity height", v["height"] - v["floor"], True, "mm"
    if family == "vase":
        for k in ("foot", "mouth"):
            yield k + " wider than waist", v[k] - v["waist"], True, "mm"
            yield "shoulder wider than " + k, v["shoulder"] - v[k], True, "mm"
        for wall in ("lower", "upper"):
            yield (
                wall + " wall leaves cavity even at waist trough",
                v["waist"] / 2 - v["amplitude"] - v[wall],
                True,
                "mm",
            )
    if family == "ornament":
        for k in ("foot", "mouth"):
            yield k + " section radius exceeds wall", v[k] / 2 - v["wall"], True, "mm"


def _derived(f, v):
    result = {}

    def add(name, value, formula, unit="mm"):
        result[name] = dict(value=_exact(value), unit=unit, formula=formula)
        return value

    if f == "plate":
        add("floor", v["thickness"] - v["depth"], "thickness - depth")
        for axis, k in (("x", "length"), ("y", "width")):
            add("edge_" + axis, (v[k] - v["diameter"]) / 2, f"({k} - diameter) / 2")
    if f in ("spindle", "transmission"):
        add("bore", v["shaft"] + v["gap"], "shaft + gap")
        add("keyway_width", v["key"] + v["gap"], "key + gap")
        add("key_length", v["face"] - 4, "face - 4")
        add("radial_clearance", v["gap"] / 2, "gap / 2")
        add("flank_clearance", v["gap"] / 2, "gap / 2")
        if f == "spindle":
            add("shaft_length", v["face"] + 38, "face + 2 * (3 + 16)")
            add("bearing_bore", v["seat"] + v["gap"], "seat + gap")
            add(
                "hub_wall_away_from_keyway",
                (v["hub"] - v["shaft"] - v["gap"]) / 2,
                "(hub - shaft - gap) / 2",
            )
            add("journal_step", (v["shaft"] - v["seat"]) / 2, "(shaft - seat) / 2")
        else:
            add("shaft_length", v["face"] + Fraction(253, 10), "face + 2 * 12.65")
            add("clip_overlap", 2 - v["gap"] / 2, "2 - gap / 2")
        # A squared-radius test handles the slot corners without approximating
        # sqrt or treating an axial thickness as a radial web. The transmission
        # root circles are nominal. Chord clearance is checked in the kernel.
        roof = (v["shaft"] + v["key"]) / 2 + v["gap"]
        corner_sq = roof**2 + ((v["key"] + v["gap"]) / 2) ** 2
        add(
            "keyway_corner_squared",
            corner_sq,
            "((shaft + key) / 2 + gap)^2 + ((key + gap) / 2)^2",
            "mm²",
        )
        if f == "spindle":
            require((v["hub"] / 2) ** 2 > corner_sq)
    if f in ("gears", "transmission"):
        add(
            "centre_distance",
            v["module"] * (v["driver"] + v["driven"]) / 2,
            "module * (driver + driven) / 2",
        )
        add(
            "output_per_input_turn",
            -v["driver"] / v["driven"],
            "-driver / driven",
            "ratio",
        )
        add("pitch_tooth_thinning", v["backlash"] / 2, "backlash / 2")
        if f == "gears":
            add("radial_clearance", (v["bore"] - v["shaft"]) / 2, "(bore - shaft) / 2")
            add("shaft_length", v["face"] + 4, "face + 2 * 2")
        for k in ("driver", "driven"):
            add(k + "_pitch_diameter", v[k] * v["module"], f"{k} * module")
            root = add(
                k + "_root_radius",
                (v[k] - Fraction(5, 2)) * v["module"] / 2,
                f"({k} - 2.5) * module / 2",
            )
            if f == "transmission":
                require(root > 2 and (root - 2) ** 2 >= corner_sq)
    if f in ("vase", "ornament"):
        height = add("cavity_depth", v["height"] - v["floor"], "height - floor")
        add("twist_rate", v["twist"] / v["height"], "twist / height", "deg/mm")
        if f == "vase":
            add(
                "radial_wall_gradient",
                (v["upper"] - v["lower"]) / height,
                "(upper - lower) / cavity_depth",
                "mm/mm",
            )
            for k in ("foot", "shoulder"):
                add(
                    k + "_crest_radius",
                    v[k] / 2 + v["amplitude"],
                    f"{k} / 2 + amplitude",
                )
            add(
                "rim_inside_mean_diameter",
                v["mouth"] - 2 * v["upper"],
                "mouth - 2 * upper",
            )
            add(
                "cavity_radius_lower_bound",
                v["waist"] / 2 - v["amplitude"] - max(v["lower"], v["upper"]),
                "waist / 2 - amplitude - max(lower, upper)",
            )
            add("flute_pitch_angle", 360 / v["flutes"], "360 / flutes", "deg")
        else:
            add("rim_inside_diameter", v["mouth"] - 2 * v["wall"], "mouth - 2 * wall")
            base = add(
                "mid_height_profile_radius",
                (v["foot"] + v["mouth"]) / 4 + v["swell"],
                "(foot + mouth) / 4 + swell",
            )
            add(
                "mid_height_peak_radius",
                base + v["relief"],
                "mid_height_profile_radius + relief",
            )
            add("axial_period", v["height"] / v["bands"], "height / bands")
            add("rib_pitch_angle", 360 / v["ribs"], "360 / ribs", "deg")
    return result


def inspect_design(d: Design) -> dict:
    """Check all nominal inequalities and preserve the original expression DAG."""
    require(isinstance(d, Design))
    v = d.resolve()
    margins = {}
    for name, margin, strict, unit in _constraints(d.family, v):
        require(margin > 0 if strict else margin >= 0)
        if not name.endswith((" lower bound", " upper bound")):
            margins[name] = dict(
                value=_exact(margin), unit=unit, condition="> 0" if strict else ">= 0"
            )
    envelope(d)
    return dict(
        family=d.family,
        inputs={k: dict(value=_exact(v[k]), unit=UNITS[k], expression=b) for k, b in d.items},
        derived=_derived(d.family, v),
        margins=margins,
        basis=BASIS[d.family],
        limits=LIMITS,
    )


def guidance(plan: Reading) -> dict:
    """Tight inclusive literal bounds for an open question, or effects of both menu choices.

    Interval endpoints enforce the FCL envelope only. Existing menus are never
    extended, reordered or pruned, and a forced singleton still needs consent.
    """
    f, k = plan.family, plan.missing
    require(f in FIELDS and k in FIELDS[f])
    facts = plan.factmap()
    require(len(facts) == len(plan.facts) and set(facts) == set(FIELDS[f]) - {k})
    for field, term in facts.items():
        require(expr(field, term) == term)

    def evaluate(x):
        values = {k: Fraction(x)}
        active = set()

        def value(field):
            if field in values:
                return values[field]
            require(field in facts and field not in active)
            active.add(field)
            raw = facts[field]
            t = TERM.fullmatch(raw)
            if t:
                parent = value(t[1])
                n = Fraction(t[3] or 1)
                result = {
                    None: parent,
                    "+": parent + n,
                    "-": parent - n,
                    "*": parent * n,
                    "/": parent / n,
                }[t[2]]
            else:
                result = Fraction(raw)
            active.remove(field)
            values[field] = result
            return result

        return {field: value(field) for field in FIELDS[f]}

    zero, one = evaluate(0), evaluate(1)
    scale = 1 if UNITS[k] == "count" else 10**6
    lower, upper = {}, {}
    for (name, intercept, strict, _), (_, y, _, _) in zip(
        _constraints(f, zero), _constraints(f, one), strict=True
    ):
        slope = y - intercept
        if slope == 0:
            require(intercept > 0 if strict else intercept >= 0)
            continue
        endpoint = -intercept * scale / slope
        if slope > 0:
            lower[name] = floor(endpoint) + 1 if strict else ceil(endpoint)
        else:
            upper[name] = ceil(endpoint) - 1 if strict else floor(endpoint)
    low, high = max(lower.values()), min(upper.values())
    require(low <= high)

    def complete(n):
        return Design.parse(wire(f, facts | {k: _exact(n)}))

    minimum, maximum = Fraction(low, scale), Fraction(high, scale)
    for endpoint in (minimum, maximum):
        envelope(complete(endpoint))

    options = plan.options
    require(isinstance(options, (tuple, list)))
    require(not options or len(options) == len(set(options)) == 2)
    previews = []
    for n in options:
        require(type(n) in (Fraction, int) and minimum <= n <= maximum)
        previews.append(inspect_design(complete(n))["derived"])
    # Show consequences only for quantities that actually differ.
    contrasts = []
    for n, preview in zip(options, previews, strict=True):
        contrasts.append(
            dict(
                value=_exact(n),
                derived={
                    key: row for key, row in preview.items() if previews[0][key] != previews[1][key]
                },
            )
        )
    unit = {"count": " (whole numbers)", "deg": " degrees", "mm": " mm"}[UNITS[k]]
    hint = f"Nominal range {_exact(minimum)} to {_exact(maximum)}{unit}, inclusive."
    if options:
        hint = "Only the two stated choices are available."
    return dict(
        field=k,
        unit=UNITS[k],
        affected=[i for i in zero if i != k and zero[i] != one[i]],
        minimum=_exact(minimum),
        maximum=_exact(maximum),
        lower_reasons=[r for r in lower if lower[r] == low],
        upper_reasons=[r for r in upper if upper[r] == high],
        hint=hint,
        alternatives=contrasts,
        limits=LIMITS,
    )
