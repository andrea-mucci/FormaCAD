"""Matched drawing amendments with the original measurements still visible.

Each quartet has one target. Retention and withdrawal share a numeric stream.
Correction and conflict share a second stream with one extra, plausible value.
Only the corrected request has a supervised number to ignore. Both questions
withhold the entire graph, as in the earlier training releases.
"""

from functools import lru_cache
from random import Random

from formacad.data import design_bindings, design_diverse, design_requests
from formacad.data import design_grounding as previous
from formacad.data.design_requests import Example
from formacad.data.design_schema import Program

GROUPS = 24_000
TRAIN_SIZE = previous.TRAIN_SIZE + 4 * GROUPS
_FAMILIES = ("plate", "ring", "planter", "shaft", "shaft", "shaft")

# Qualify similar dimensions, including the flange datum and the convention
# for a fit. The same qualification applies to both values in a correction.
_LABELS = {
    ("shaft", "height"): (
        "bushing insertion depth",
        "insertion length of each bush",
        "bush length excluding the flange",
        "barrel length without the flange",
        "depth of each bush inside the housing",
        "length of each bushing inside the housing",
        "distance each barrel extends into the tube",
        "penetration of each bushing into the housing",
    ),
    ("ring", "wall"): ("seat wall thickness", "sleeve wall", "radial wall of the seat"),
    ("planter", "diameter"): ("pot OD", "outside diameter of the body", "outer diameter"),
}
_GAPS = {
    "radial": ("radial clearance", "clearance per side", "radial gap", "play on each side"),
    "diametral": ("diametral clearance", "gap on diameter", "diametral play", "diametral gap"),
}
_SCOPE = {
    "shaft": (" at both fits", " at each interface", " for both mating pairs"),
    "ring": (" between ring and seat", " at the sleeve", " at the fit"),
    "planter": (" for the saucer", " in the tray", " between pot and saucer"),
}
_SINGLE = (
    ("keep {x}", "withdraw {x}"),
    ("retain {x}", "disregard {x}"),
    ("{x} still applies", "{x} no longer applies"),
    ("{x} stays on the drawing", "{x} is struck off the drawing"),
    ("{x} stands as written", "{x} is withdrawn"),
    ("{x} is valid", "{x} is void"),
    ("{x} is confirmed", "{x} is cancelled"),
    ("{x} remains in force", "{x} is no longer in force"),
    ("{x} was checked and approved", "{x} was checked and rejected"),
    ("{x} is final", "{x} is obsolete"),
    ("accept this entry: {x}", "strike this entry: {x}"),
    ("use this value: {x}", "ignore this value: {x}"),
    ("confirmed: {x}", "retracted: {x}"),
    ("leave {x} unchanged", "remove {x} from the spec"),
    ("do not cross out {x}", "cross out {x}"),
    ("I stand by {x}", "I take back {x}"),
    ("{x} is correct", "{x} is wrong, replacement pending"),
    ("{x} is the current figure", "{x} is an old figure, do not use it"),
)
# In each pair the correction and contradiction place both quantities in
# identical positions in the number stream. Alternate which end is current.
_OLD_FIRST = (
    ("replace {a} with {b}", "require {a} as well as {b}"),
    ("change {a} to {b}", "specify {a} and also {b}"),
    ("strike {a} and use {b}", "keep {a} and also use {b}"),
    ("{a} is superseded by {b}", "{a} is required together with {b}"),
    ("{a} was wrong. Correction: {b}", "{a} is correct. Also required: {b}"),
    ("{a} was withdrawn. Use {b}", "{a} still applies. Also use {b}"),
    ("{a} was a typo, I meant {b}", "{a} is mandatory, so is {b}"),
    ("old value: {a}. New value: {b}", "required value: {a}. Another requirement: {b}"),
)
_ACTIVE_FIRST = (
    ("use {a} instead of {b}", "use {a} and at the same time {b}"),
    ("{a} replaces {b}", "{a} and {b} must both hold"),
    ("{a} supersedes {b}", "{a} and {b} are both mandatory"),
    ("keep {a}, not {b}", "keep {a} and {b} simultaneously"),
    ("{a} is final. Disregard {b}", "{a} is final. Also enforce {b}"),
    ("{a} is correct. Cancel {b}", "{a} is correct. Keep {b} as well"),
    ("{a} takes the place of {b}", "{a} must hold alongside {b}"),
    ("current spec: {a}. Obsolete: {b}", "current spec: {a}. Also required: {b}"),
)


def _drawing(ops, rank, rng):
    family = ops[0]
    if family == "shaft":
        graph = design_diverse.shaft_dimensions(ops, rank, design_diverse.SHAFT_ANCHORS, rng)
        key = "length"
    else:
        graph = design_requests.dimensions(ops, rank, design_requests.TRAIN_ANCHORS[family], rng)
        key = "width" if family == "plate" else "diameter"
    # Preserve the anchor split and the one-to-one (anchor, secondary) map.
    # Three hundredths above the tenths grid is unused by earlier releases.
    value = (round(graph.values[key] * 100) + 3) / 100
    return Program(ops, {**graph.values, key: value})


def _other_value(graph, key, rng):
    # All fields in the base generators have compatible independent ranges.
    # Draw from the same range, including the same grid and anchor exclusions.
    # For a twist the stated direction stays fixed and only the magnitude changes.
    while True:
        other = _drawing(graph.ops, rng.randrange(GROUPS // 2), rng).values[key]
        if abs(other) != abs(graph.values[key]):
            return other


def _label(key, family, basis, rng):
    if key == "clearance":
        return rng.choice(_GAPS[basis]) + rng.choice(_SCOPE[family])
    if (family, key) in _LABELS:
        return rng.choice(_LABELS[family, key])
    return design_bindings._label(key, family, basis, rng)


def _phrase(key, label, amount, direction, amended, rng):
    # Keep a word before each amended value. Otherwise e.g. "6 ribs" can
    # occur twice in a correction containing both "16 ribs" and "6 ribs".
    if amended:
        form = rng.choice(("{l} {q}", "{l} of {q}", "{l} = {q}", "{l} at {q}"))
    else:
        form = rng.choice(
            (
                "{l} {q}",
                "{l} should be {q}",
                "hold the {l} at {q}",
                "use {q} for the {l}",
                "set the {l} to {q}",
                "make the {l} {q}",
            )
        )
    phrase = form.format(l=label, q=amount)
    if key == "twist":
        phrase += f" {direction} " + rng.choice(
            (
                "from base to rim viewed from above",
                "looking down as the ribs rise",
                "from bottom to top as seen from above",
            )
        )
    return phrase


@lru_cache(maxsize=1)
def _quartet(group):
    cycle, slot = divmod(group, len(_FAMILIES))
    family = _FAMILIES[slot]
    rank = cycle * _FAMILIES.count(family) + slot - _FAMILIES.index(family)
    if family == "shaft":
        ops = ("shaft", "bushings", "housing") + (("spacer",) if rank % 2 else ())
    else:
        variants = design_requests.VARIANTS[family]
        ops = variants[rank % len(variants)]
    rng = Random(72_000_000 + group)
    graph = _drawing(ops, rank, rng)
    direction = basis = None
    if "twist" in graph.values:
        direction = "clockwise" if graph.values["twist"] < 0 else "counterclockwise"
    if "clearance" in graph.values:
        basis = rng.choice(("radial", "diametral"))

    if family in previous._START:
        intro = rng.choice(previous._START[family])
    else:
        intro = rng.choice(("Draw ", "Make me ", "I need ", "Please design "))
        intro += rng.choice(design_bindings._SUBJECTS[family])
    for op in ops:
        if op in design_bindings._FEATURES:
            intro += ". Add " + rng.choice(design_bindings._FEATURES[op])

    keys = list(graph.values)
    rng.shuffle(keys)
    changed = rng.choice(keys)
    labels = {key: _label(key, family, basis, rng) for key in keys}

    def describe(key, value):
        amount = design_bindings._quantity(key, value, family, basis, direction, rng)
        return _phrase(key, labels[key], amount, direction, key == changed, rng)

    sources = {key: describe(key, graph.values[key]) for key in keys}
    active = sources[changed]
    obsolete = describe(changed, _other_value(graph, changed, rng))
    keep, withdraw = rng.choice(_SINGLE)
    old_first = bool(rng.randrange(2))
    correct, conflict = rng.choice(_OLD_FIRST if old_first else _ACTIVE_FIRST)
    a, b = (obsolete, active) if old_first else (active, obsolete)
    pos = keys.index(changed)
    sep = rng.choice((", ", "; ", ". ", "\n"))

    def text(form):
        clauses = list(sources.values())
        clauses[pos] = form.format(x=active, a=a, b=b)
        return intro + ". " + sep.join(clauses) + "."

    revised = keys.copy()
    revised.insert(pos if old_first else pos + 1, "ignore")
    retained = Example(text(keep), graph, tuple(keys))
    corrected = Example(text(correct), graph, tuple(revised))
    withdrawn = Example(text(withdraw), None, ("ignore",) * len(keys))
    conflicting = Example(text(conflict), None, ("ignore",) * len(revised))
    return (
        (retained, None, direction, basis, "complete", sources),
        (corrected, None, direction, basis, "complete", sources),
        (withdrawn, changed, None, None, "omission", None),
        (conflicting, None, None, None, "conflict", None),
    )


def annotated(i: int):
    """Return example, missing field, turn, clearance basis, issue and source phrases."""
    if type(i) is not int or not 0 <= i < TRAIN_SIZE:
        raise ValueError("invalid training index")
    if i < previous.TRAIN_SIZE:
        return previous.annotated(i)
    group, offset = divmod(i - previous.TRAIN_SIZE, 4)
    *fields, sources = _quartet(group)[offset]
    return *fields, (sources.copy() if sources else None)


def example(i: int) -> Example:
    return annotated(i)[0]
