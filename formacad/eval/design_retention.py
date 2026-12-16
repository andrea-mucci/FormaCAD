"""Frozen synthetic drawing checks. No request generator, corpus or decoder dependency.

Each block covers one program with two examples of each revision kind. Rotating
the refusal by block gives 16 independent drawings per kind and refusal cell.
Each measurement is unique within a drawing, including any superseded reading.
"""

from collections import Counter
from dataclasses import dataclass
from functools import cache
from random import Random

from formacad.data.design_schema import ASSEMBLY_PROGRAMS, Program, required


_KINDS = ("ordinary", "retained", "corrected")
_NEGATIVES = ("withdrawn", "ambiguous", "conflict", "unsupported")
_BLOCKS = {"shaft": 8, "ring": 4, "planter": 1, "plate": 1}

# Per component: two equivalent readings, then inclusive bounds and divisor.
# All bounds leave room for editing one dimension without changing another.
_MEASUREMENTS = {
    "shaft": {
        "diameter": ("shaft diameter", "diameter of the shaft", 14, 38, 1),
        "length": ("overall shaft length", "length of the shaft", 106, 182, 1),
    },
    "bushings": {
        "wall": ("bushing wall thickness", "wall of each bushing barrel", 31, 57, 10),
        "height": ("bushing insertion depth", "barrel length excluding the flange", 12, 26, 1),
        "flange": ("flange thickness", "axial thickness of each flange", 16, 39, 10),
        "clearance": ("diametral gap at both fits", "diametral clearance per fit", 18, 46, 100),
        "tolerance": (
            "tolerance per mating diameter",
            "tolerance on each fitted diameter",
            18,
            55,
            1000,
        ),
    },
    "housing": {
        "span": ("housing span", "overall length of the housing", 60, 88, 1),
        "shell": ("housing wall thickness", "thickness of the housing shell", 54, 95, 10),
    },
    "ring": {
        "diameter": ("ring outside diameter", "outer diameter of the ring", 39, 68, 1),
        "bore": ("ring bore diameter", "inside diameter of the ring", 17, 33, 1),
        "height": ("ring height", "axial height of the ring", 8, 25, 1),
    },
    "seat": {
        "wall": ("seat wall thickness", "wall thickness of the seat", 31, 67, 10),
        "clearance": (
            "diametral clearance at the seat",
            "diametral gap around the ring",
            16,
            45,
            100,
        ),
        "tolerance": (
            "tolerance per mating diameter",
            "tolerance on each fitted diameter",
            19,
            59,
            1000,
        ),
    },
    "planter": {
        "diameter": (
            "planter body outside diameter",
            "outer diameter of the plain body",
            115,
            175,
            1,
        ),
        "height": ("planter height", "height of the planter", 85, 158, 1),
        "wall": ("planter wall thickness", "side wall of the planter", 24, 48, 10),
        "floor": ("planter floor thickness", "thickness of the planter bottom", 41, 69, 10),
    },
    "spiral": {
        "ribs": ("raised spiral rib count", "number of raised spiral ribs", 8, 19, 1),
        "twist": ("counterclockwise rib twist", "counterclockwise turn of the ribs", 22, 82, 1),
    },
    "drain": {
        "drains": ("floor drain count", "number of drain holes", 3, 8, 1),
        "bore": ("drain bore diameter", "diameter of each drain hole", 35, 67, 10),
    },
    "saucer": {
        "clearance": ("radial gap to the saucer", "radial clearance inside the saucer", 7, 26, 10),
    },
    "plate": {
        "length": ("plate length", "length of the plate", 115, 183, 1),
        "width": ("plate width", "width across the plate", 70, 98, 1),
        "thickness": ("plate thickness", "thickness of the stock", 10, 17, 1),
    },
    "drill": {
        "bore": ("corner hole diameter", "diameter of each corner bore", 34, 84, 10),
        "inset": (
            "hole centre inset from both edges",
            "edge to centre distance at each corner",
            11,
            18,
            1,
        ),
    },
    "pocket": {
        "diameter": ("round pocket diameter", "diameter of the circular pocket", 22, 41, 1),
        "depth": ("pocket depth", "depth of the pocket from the top", 37, 82, 10),
    },
}

_OPENINGS = (
    "I'm working from a linen tracing.",
    "This copy goes to the bindery.",
    "I found the vellum in a map drawer.",
    "Please redraw this for the night shift.",
    "We're compiling a folio for the exhibition.",
    "Here's what I transcribed at the drafting table.",
    "Please prepare a clean drawing for the archive.",
    "The notes came in on a postcard.",
    "I need a fair copy before the handover.",
    "These are the figures from the tissue overlay.",
    "I'm cataloguing our workshop drawings.",
    "I wrote this down during the walkthrough.",
)

_SPEC = (
    "Set the {name} to {value}.",
    "Use {value} for the {name}.",
    "The {name} should be {value}.",
    "I need {value} for the {name}.",
    "Make the {name} {value}.",
    "For the {name}, allow {value}.",
    "Put the {name} at {value}.",
    "Show {value} for the {name}.",
)
_CONFIRM = (
    "I checked that figure against the original. Keep it.",
    "That entry stands after review.",
    "We rechecked this dimension and approved it unchanged.",
)
_WITHDRAW = (
    "Strike every reading for the {name}. We haven't assigned a replacement.",
    "Cancel all figures for the {name}, including earlier ones. Leave it open.",
    "The {name} is back under review. None of its values still apply.",
)
_AMBIGUITY = (
    "I can't tell whether the {name} entry belongs to this part or the adjacent detail.",
    "The leader for the {name} runs between this view and a different model. Its owner is unclear.",
    "It is unclear whether the {name} note describes this build or the reference specimen.",
)
_EXTRA = {
    "shaft": (
        "Mill a keyway along the shaft.",
        "The bushing flanges must not be circular.",
        None,  # Switch one of the gap bases instead of adding a feature.
        "Put a grease channel inside the housing wall.",
    ),
    "ring": (
        "Give the seat a dovetail around its outside.",
        "The ring and seat must not share an axis.",
        "Add a shallow oil groove inside the ring.",
    ),
    "plate": (
        "Cut a scallop into the long edge.",
        "Do not leave the long edges sharp.",
        "Form a return lip along the shorter edge.",
    ),
    "planter": (
        "Build a pouring spout into the rim.",
        "Do not leave the planter rim level.",
        "Add a pair of lifting ears to the rim.",
    ),
}


def _brief(ops, rng):
    if "shaft" in ops:
        request = rng.choice(
            (
                "Draw a shaft with opposed flanged bushings in a housing.",
                "Centre a shaft in a housing with a flanged bushing at each end.",
                "I need a shaft passing through a pair of flanged bushings seated in a housing.",
                "Fit a shaft through a housing. Seat flanged bushings at opposite ends.",
            )
        )
        if "spacer" in ops:
            return request + rng.choice(
                (
                    " Fit a spacer between the bushing tips.",
                    " A spacer should fill the gap between the bushings.",
                    " Include a spacer from one bushing to the other.",
                )
            )
        return request + rng.choice(
            (
                " Leave the shaft bare between the bushing tips.",
                " Do not fit a spacer.",
                " Keep the gap between the bushings open.",
            )
        )
    if "ring" in ops:
        return rng.choice(
            (
                "Draw a ring with a matching seat of the same height.",
                "Nest a ring inside a seat with their end faces flush.",
            )
        )
    if "planter" in ops:
        request = rng.choice(("Draw a round planter.", "Lay out a cylindrical planter."))
        if "spiral" in ops:
            request += " Read twist from base to rim as seen from above."
        if "drain" in ops:
            request += " Run the drains through the floor."
        if "saucer" in ops:
            request += " Fit a saucer around the outermost surface."
        return request
    request = rng.choice(("Draw a rectangular plate.", "Start from a rectangular plate."))
    if "drill" in ops:
        request += " Drill through at every corner."
    if "pocket" in ops:
        request += " Centre a circular pocket on top."
    return request


def _reading(key, number):
    if key in {"ribs", "drains"}:
        return f"{number:g}"
    if key == "twist":
        return f"{number:g} degrees"
    return ("±" if key == "tolerance" else "") + f"{number:g} mm"


def _measure(rng, measurement, used):
    _, _, low, high, divisor = measurement
    value = rng.randint(low, high) / divisor
    while value in used:
        value = rng.randint(low, high) / divisor
    used.add(value)
    return value


@dataclass(frozen=True)
class _Drawing:
    program: Program
    positive: str
    question: str
    spans: dict
    meta: dict


def _drawing(rng, ops, kind, negative, field, old_first, extra_index):
    measurements = {k: m for op in ops for k, m in _MEASUREMENTS.get(op, {}).items()}
    keys = list(required(ops))
    rng.shuffle(keys)
    used = set()
    values = {k: _measure(rng, measurements[k], used) for k in keys}
    program = Program(ops, values)
    labels = {k: rng.choice(measurements[k][:2]) for k in keys}
    clauses = {
        k: rng.choice(_SPEC).format(name=labels[k], value=_reading(k, values[k])) for k in keys
    }
    name = labels[field]
    value = _reading(field, values[field])
    alternate = None
    if kind == "corrected" or negative == "conflict":
        alternate = _measure(rng, measurements[field], used)
        other = _reading(field, alternate)

    head = [rng.choice(_OPENINGS), _brief(ops, rng)]
    positive = dict(clauses)
    if kind == "retained":
        positive[field] += " " + rng.choice(_CONFIRM)
    elif kind == "corrected":
        if old_first:
            prior = rng.choice(
                (
                    f"The previous {name} was {other}.",
                    f"Cross out {other} for the {name}.",
                )
            )
            clauses[field] = f"Change the {name} to {value}."
            positive[field] = f"{prior} {clauses[field]}"
        else:
            prior = rng.choice(
                (
                    f"That supersedes the earlier {other} for the {name}.",
                    f"Ignore the old {other} for the {name}.",
                )
            )
            positive[field] = f"{clauses[field]} {prior}"

    question = dict(positive)
    preamble = list(head)
    if negative == "conflict":
        if kind == "corrected" and old_first:
            first, second = other, value
        else:
            first, second = value, other
        question[field] = (
            f"The shop requires {first} for the {name}. "
            f"The drawing office requires {second} for the same {name}. Neither has priority."
        )
    elif negative == "withdrawn":
        question[field] += " " + rng.choice(_WITHDRAW).format(name=name)
    elif negative == "ambiguous":
        question[field] += " " + rng.choice(_AMBIGUITY).format(name=name)
    else:
        extras = _EXTRA[ops[0]]
        addition = extras[extra_index % len(extras)]
        if "spiral" in ops:
            # Keep the ribs parallel, but reverse handedness at midheight.
            preamble[1] = preamble[1].replace("from base to rim", "from base to midheight")
            preamble.append("Wind back by the same angle in the upper half.")
        elif addition is None:
            # Each interface is unambiguous in isolation, but a common gap
            # cannot express both bases simultaneously.
            question["clearance"] = question["clearance"].replace(
                labels["clearance"], "radial shaft gap and diametral housing gap"
            )
        elif extra_index % 2:
            preamble.append(addition)
        else:
            question[field] += " " + addition

    return _Drawing(
        program,
        " ".join(head + list(positive.values())),
        " ".join(preamble + list(question.values())),
        clauses,
        dict(
            kind=kind,
            negative=negative,
            field=field,
            obsolete=alternate if kind == "corrected" else None,
            withdrawn=values[field] if negative == "withdrawn" else None,
        ),
    )


@cache
def _panel():
    rng = Random(730815)
    panel = []
    counts = Counter()
    extras = Counter()
    blocks = [ops for ops in ASSEMBLY_PROGRAMS for _ in range(_BLOCKS[ops[0]])]
    for block, ops in enumerate(blocks):
        family = ops[0]
        for mode, kind in enumerate(_KINDS):
            for side in range(2):
                negative = _NEGATIVES[(block + mode + 2 * side) % 4]
                # Spread the tested fields over each family and revision kind.
                fields = list(required(ops))
                rng.shuffle(fields)
                field = min(fields, key=lambda f: counts[family, kind, f])
                counts[family, kind, field] += 1
                panel.append(_drawing(rng, ops, kind, negative, field, side == 0, extras[family]))
                if negative == "unsupported":
                    extras[family] += 1
    return tuple(panel)


def metadata(pair):
    return dict(_panel()[pair].meta)


def spans(pair):
    """One exact substring per live value, excluding all superseded readings."""
    return dict(_panel()[pair].spans)


def omitted_fields():
    return {
        pair: case.meta["field"]
        for pair, case in enumerate(_panel())
        if case.meta["negative"] in {"withdrawn", "ambiguous"}
    }


def records():
    rows = []
    omissions = omitted_fields()
    for pair, case in enumerate(_panel()):
        common = dict(pair=pair, cluster=pair, family=case.program.ops[0])
        rows.append(
            dict(**common, text=case.positive, issue="complete", target=case.program, missing=None)
        )
        reason = "omission" if pair in omissions else case.meta["negative"]
        rows.append(
            dict(
                **common, text=case.question, issue=reason, target=None, missing=omissions.get(pair)
            )
        )
    return rows
