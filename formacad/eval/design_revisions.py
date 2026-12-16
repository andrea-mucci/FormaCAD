"""Fixed synthetic revision pairs. No training examples or model outputs are inputs."""

from random import Random

from formacad.data.design_schema import ASSEMBLY_PROGRAMS, Program, required


_SIZES = {"shaft": 96, "planter": 48, "plate": 24, "ring": 24}
_KINDS = ("retained", "corrected", "ordinary")
_NEGATIVES = ("withdrawn", "ambiguous", "conflict", "unsupported")
_ISSUES = {"withdrawn": "omission", "ambiguous": "omission",
           "conflict": "conflict", "unsupported": "unsupported"}

# Each entry gives the range and two interchangeable ways to specify a value.
# The first measurement of each part carries four decimal places.
_FIELDS = {
    "shaft": {
        "diameter": (16, 29, "a shaft diameter of {} mm", "a shaft {} mm in diameter"),
        "length": (104, 136, "a full shaft length of {} mm", "a shaft {} mm long end to end"),
        "wall": (2.8, 4, "a bushing wall {} mm thick", "a barrel wall thickness of {} mm"),
        "height": (12, 21, "an insertion depth of {} mm per bushing",
                   "an inserted bushing length of {} mm excluding the flange"),
        "flange": (1.7, 3.8, "an axial flange thickness of {} mm",
                   "a flange {} mm thick on each bushing"),
        "clearance": (0.18, 0.37, "a diametral clearance of {} mm at each fit",
                      "a shared diametral gap of {} mm at both interfaces"),
        "tolerance": (0.02, 0.055, "a symmetric tolerance of {} mm on each mating diameter",
                      "a tolerance of {} mm each way per fit diameter"),
        "span": (56, 86, "a housing length of {} mm", "an axial span of {} mm for the housing"),
        "shell": (3.21, 6.45, "a housing wall {} mm thick", "a housing shell thickness of {} mm"),
    },
    "planter": {
        "diameter": (99, 168, "a body outside diameter of {} mm", "a pot body {} mm across the outside"),
        "height": (84, 161, "an overall pot height of {} mm", "a base to rim height of {} mm"),
        "wall": (2.6, 4.2, "a pot wall {} mm thick", "a side wall thickness of {} mm"),
        "floor": (3.2, 6.75, "a floor thickness of {} mm", "a bottom {} mm thick"),
        "ribs": (10, 17, "{} raised spiral ribs", "a spiral rib count of {}"),
        "twist": (35, 108, "a total rib twist of {} degrees", "a rotation of {} degrees per rib"),
        "drains": (4, 9, "{} drain holes", "a pattern of {} drains"),
        "bore": (3, 6, "a drain diameter of {} mm", "a bore of {} mm for each drain"),
        "clearance": (1, 3.05, "a radial saucer clearance of {} mm",
                      "a radial gap of {} mm to the saucer"),
    },
    "plate": {
        "length": (110, 149, "a plate length of {} mm", "a length of {} mm along the plate"),
        "width": (68, 96, "a plate width of {} mm", "a width of {} mm across the plate"),
        "thickness": (9, 14, "a stock thickness of {} mm", "a plate {} mm thick"),
        "bore": (4, 8, "a hole diameter of {} mm", "a through bore of {} mm at each corner"),
        "inset": (10, 18, "a hole centre inset of {} mm from both edges",
                  "an offset of {} mm from each adjacent edge to the drill centre"),
        "diameter": (21, 40, "a pocket diameter of {} mm", "a pocket {} mm across"),
        "depth": (2, 7, "a pocket depth of {} mm", "a recess {} mm deep"),
    },
    "ring": {
        "diameter": (38, 68, "a ring outside diameter of {} mm", "an outer ring diameter of {} mm"),
        "height": (6, 15, "a common height of {} mm", "an axial height of {} mm for both parts"),
        "bore": (10, 17, "a ring bore of {} mm", "an inner ring diameter of {} mm"),
        "clearance": (0.16, 0.33, "a diametral fit clearance of {} mm",
                      "a diametral gap of {} mm between the ring and seat"),
        "wall": (2.9, 5.17, "a seat wall {} mm thick", "a seat wall thickness of {} mm"),
        "tolerance": (0.018, 0.056, "a symmetric tolerance of {} mm per mating diameter",
                      "a tolerance of {} mm each way on each fit diameter"),
    },
}

_AMBIGUOUS = {
    "shaft": {
        "height": ("a bushing length of {} mm", "It is unclear whether this includes the flange."),
        "clearance": ("a shared clearance of {} mm", "The note omits whether this is radial or diametral."),
    },
    "planter": {
        "height": ("a pot height of {} mm", "The starting face could be the inner floor or the underside."),
        "diameter": ("a body diameter of {} mm", "There is no indication of inside or outside."),
        "clearance": ("a saucer gap of {} mm", "The gap could be radial or diametral."),
    },
    "plate": {
        "width": ("a width callout of {} mm", "It could mean full width or centreline to edge."),
        "inset": ("an inset of {} mm", "It is unclear whether this locates the hole centre or its edge."),
        "diameter": ("a pocket size of {} mm", "I cannot tell if this is radius or diameter."),
    },
    "ring": {
        "clearance": ("a fit gap of {} mm", "It could be radial or diametral."),
        "tolerance": ("a tolerance of {} mm per diameter", "The value could be per side or the entire band."),
    },
}

_EXTRA = {
    "shaft": ("Cut a keyway along the shaft.", "Put an oil groove inside each bushing."),
    "planter": ("Add a pair of loop handles.", "Give the rim a rolled edge."),
    "plate": ("Round the outside corners.", "Engrave the maker's initials on top."),
    "ring": ("Add a retaining lug to the seat.", "Cut a narrow split through the ring wall."),
}


def _intro(ops, rng):
    first = ops[0]
    if first == "shaft":
        lead = rng.choice((
            "Draw a shaft in a housing with opposed flanged bushings.",
            "Fit a flanged bushing at each end of the housing and run a shaft through both.",
        ))
        return lead + (" Put a spacer between the bushings." if "spacer" in ops else "")
    if first == "ring":
        return rng.choice(("Model a ring with its matching seat.", "Nest a ring in a cylindrical seat."))
    if first == "plate":
        lead = "Make a rectangular plate."
        if "drill" in ops:
            lead += " Drill through at every corner."
        if "pocket" in ops:
            lead += " Sink a round pocket centrally into the top."
        return lead
    lead = "Draw a cylindrical planter."
    if "spiral" in ops:
        lead += " Twist the ribs counterclockwise going up, as seen from above."
    if "drain" in ops:
        lead += " Space the drains evenly around the floor."
    if "saucer" in ops:
        lead += " Include a saucer sized to the outermost profile."
    return lead


def _ops(family, i):
    choices = [ops for ops in ASSEMBLY_PROGRAMS if ops[0] == family]
    if family == "shaft":
        return choices[(i // 12 + i // 3) % 2]
    # Two passes per program with a shift to cover all four negative types.
    turn, kind = divmod(i, 3)
    count = len(choices)
    return choices[(turn + 2 * kind + 2 * (turn // count)) % count]


def _focus(family, keys, i):
    if i % 4 == 1:
        choices = [key for key in _AMBIGUOUS[family] if key in keys]
        return choices[(i // 4) % len(choices)]
    # Rotate through all nine shaft operands once in each block of 12 pairs.
    offset = 3 * (i % 3) + (0, 0, 1, 2)[i % 4]
    return keys[(offset + i // 12) % len(keys)]


def _draw(rng, fields, key, used):
    low, high, *_ = fields[key]
    places = 0 if key in {"ribs", "drains"} else 3 if key == "tolerance" else 2
    if key == next(iter(fields)):
        places = 4
    scale = 10 ** places
    while True:
        units = rng.randint(round(low * scale), round(high * scale))
        value = units / scale
        if places > 0 and units % 10 == 0:
            continue
        if value in used.values():
            continue
        if key in used and abs(value - used[key]) < (high - low) / 5:
            continue
        return value


def _focal(kind, active, old, old_first, style):
    if kind == "retained":
        return ("After review, keep {} unchanged.", "We reconfirmed {}.")[style].format(active)
    if kind == "ordinary":
        return ("Use {}.", "I need {}.")[style].format(active)
    if old_first:
        return ("Replace {} with {}.", "Drop {} and go with {}.")[style].format(old, active)
    return ("Adopt {} in place of {}.", "Use {} and discard the earlier call for {}.")[style].format(
        active, old
    )


def _pair(family, i, pair):
    rng = Random(720000 + pair)
    ops = _ops(family, i)
    keys = required(ops)
    kind, negative = _KINDS[i % 3], _NEGATIVES[i % 4]
    field = _focus(family, keys, i)
    fields = _FIELDS[family]
    values = {}
    phrases = {}
    for key in keys:
        values[key] = _draw(rng, fields, key, values)
        template = rng.choice(fields[key][2:])
        phrases[key] = template.format(str(values[key]).removesuffix(".0"))
        if key == field:
            focus_template = template
    program = Program(ops, values)
    active = phrases[field]
    obsolete = None
    old = None
    if kind == "corrected" or negative == "conflict":
        alternative = _draw(rng, fields, field, values)
        old = focus_template.format(str(alternative).removesuffix(".0"))
        if kind == "corrected":
            obsolete = alternative
    old_first = (i // 12 + i // 6 + i // 24) % 2 == 0
    style = rng.randrange(2)
    positive = _focal(kind, active, old, old_first, style)
    both = active if old is None else " and ".join((old, active) if old_first else (active, old))
    if negative == "withdrawn":
        changed = rng.choice(("Withdraw the call for {}. Leave that dimension open.",
                              "We retracted the specification for {}. No new value has been set.")).format(both)
    elif negative == "ambiguous":
        vague, note = _AMBIGUOUS[family][field]
        changed = _focal(kind, vague.format(values[field]), old, old_first, style) + " " + note
    elif negative == "conflict":
        changed = rng.choice(("The drawing must simultaneously specify {}.",
                              "Both {} are mandatory for the same feature.")).format(both)
    else:
        changed = positive + " " + rng.choice(_EXTRA[family])

    rest = [phrase for key, phrase in phrases.items() if key != field]
    rng.shuffle(rest)
    leads = ["Specify", "Allow for", "I want", "The drawing should show"]
    rng.shuffle(leads)
    sentences = []
    while rest:
        group, rest = rest[:3], rest[3:]
        content = ", ".join(group[:-1]) + " and " + group[-1] if len(group) > 1 else group[0]
        sentences.append(f"{leads.pop()} {content}.")
    sentences.insert(rng.randrange(len(sentences) + 1), "{}")
    brief = " ".join([_intro(ops, rng), *sentences])
    base = dict(pair=pair, cluster=pair, family=family)
    issue = _ISSUES[negative]
    complete = dict(base, text=brief.format(positive), issue="complete", target=program, missing=None)
    other = dict(base, text=brief.format(changed), issue=issue, target=None,
                 missing=field if issue == "omission" else None)
    meta = dict(kind=kind, negative=negative, field=field, obsolete=obsolete,
                withdrawn=values[field] if negative == "withdrawn" else None)
    return complete, other, meta, phrases


_PANEL = tuple(
    _pair(family, i, pair)
    for pair, (family, i) in enumerate(
        (family, i) for family, count in _SIZES.items() for i in range(count)
    )
)


def records():
    """Return each complete brief immediately followed by its negative."""
    return [dict(row) for entry in _PANEL for row in entry[:2]]


def metadata(pair):
    return dict(_PANEL[pair][2])


def spans(pair):
    """Exact active phrases from the complete brief, keyed by operand."""
    return dict(_PANEL[pair][3])


def omitted_fields():
    return {row["pair"]: row["missing"] for _, row, _, _ in _PANEL if row["issue"] == "omission"}
