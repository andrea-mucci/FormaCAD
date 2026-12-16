"""Frozen synthetic Gen-74 evaluation, independent of training and tokenization.

Each drawing has a paired refusal. Half of each revision/defect cell also
carries an exact dimensional cross-check. Its operands always exclude the
field at issue, so it cannot resolve an ambiguity or choose a correction.
"""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from random import Random

from formacad.data.design_schema import ASSEMBLY_PROGRAMS, Program, required


_KINDS = ("ordinary", "retained", "corrected")
_DEFECTS = ("withdrawn", "ambiguous", "conflict", "unsupported")
_BLOCKS = {"shaft": 8, "ring": 4, "planter": 1, "plate": 1}

# Equivalent callouts, inclusive limits and scale. Leave clearance for revisions.
_FIELDS = {
    "shaft": {
        "diameter": ("shaft diameter", "shaft's outside diameter", 129, 297, 8),
        "length": ("shaft length", "end-to-end shaft length", 901, 1491, 8),
    },
    "bushings": {
        "wall": ("bushing barrel wall", "wall thickness of each bushing", 31, 56, 10),
        "height": ("insertion per bushing", "inserted length of each barrel", 13, 26, 1),
        "flange": ("flange thickness", "thickness of each flange", 17, 35, 10),
        "clearance": (
            "diametral clearance at both fits",
            "common diametral gap per fit",
            22,
            53,
            100,
        ),
        "tolerance": (
            "tolerance per mating diameter",
            "tolerance on each fit diameter",
            17,
            56,
            1000,
        ),
    },
    "housing": {
        "span": ("housing length", "housing's axial span", 63, 91, 1),
        "shell": ("housing wall", "wall thickness of the housing", 55, 85, 10),
    },
    "ring": {
        "diameter": ("ring outside diameter", "outside diameter of the ring", 317, 557, 8),
        "bore": ("ring bore", "ring's inside diameter", 17, 34, 1),
        "height": ("ring height", "axial thickness of the ring", 71, 203, 8),
    },
    "seat": {
        "wall": ("seat wall", "radial thickness of the seat", 29, 63, 10),
        "clearance": ("diametral seat clearance", "diametral gap at the ring OD", 17, 44, 100),
        "tolerance": (
            "tolerance per fitted diameter",
            "tolerance on each mating diameter",
            15,
            58,
            1000,
        ),
    },
    "planter": {
        "diameter": ("plain body outside diameter", "planter OD before decoration", 931, 1317, 8),
        "height": ("planter height", "overall height of just the planter", 685, 1241, 8),
        "wall": ("planter wall", "thickness of the sidewall", 26, 45, 10),
        "floor": ("floor thickness", "thickness of the planter base", 43, 74, 10),
    },
    "spiral": {
        "ribs": ("spiral rib count", "number of raised ribs", 9, 20, 1),
        "twist": ("counterclockwise twist", "counterclockwise sweep per rib", 25, 87, 1),
    },
    "drain": {
        "drains": ("number of floor drains", "drain hole count", 3, 8, 1),
        "bore": ("drain diameter", "diameter per drain hole", 34, 65, 10),
    },
    "saucer": {
        "clearance": ("radial saucer gap", "clearance per side inside the saucer", 9, 27, 10),
    },
    "plate": {
        "length": ("plate length", "length along X", 917, 1419, 8),
        "width": ("plate width", "width along Y", 575, 761, 8),
        "thickness": ("plate thickness", "thickness through the stock", 11, 18, 1),
    },
    "drill": {
        "bore": ("corner hole diameter", "diameter per through hole", 35, 79, 10),
        "inset": ("centre inset from both edges", "edge distance to each hole centre", 11, 19, 1),
    },
    "pocket": {
        "diameter": ("pocket diameter", "diameter of the recess", 23, 45, 1),
        "depth": ("pocket depth", "depth down from the top face", 37, 83, 10),
    },
}

# Nominal dimensions in mm. Each family offers disjoint operand sets.
_REFERENCES = {
    "shaft": (
        ("bushing bore diameter", {"diameter": 1, "clearance": 1}),
        ("distance between barrel tips", {"span": 1, "height": -2}),
        ("shaft length from centre to end", {"length": 0.5}),
    ),
    "ring": (
        ("seat bore diameter", {"diameter": 1, "clearance": 1}),
        ("half the ring height", {"height": 0.5}),
    ),
    "planter": (
        ("internal diameter", {"diameter": 1, "wall": -2}),
        ("depth from rim to inside floor", {"height": 1, "floor": -1}),
    ),
    "plate": (
        ("distance from centre to short edge", {"length": 0.5}),
        ("distance from centre to long edge", {"width": 0.5}),
    ),
}


def _reference(rng, family, field, values):
    choices = [(name, terms) for name, terms in _REFERENCES[family] if field not in terms]
    name, terms = rng.choice(choices)
    value = sum(Decimal(str(values[key])) * Decimal(factor) for key, factor in terms.items())
    return name, float(value)


def _brief(ops, rng):
    if "shaft" in ops:
        main = rng.choice(
            (
                "Centre a shaft in a housing with opposed flanged bushings.",
                "Run a shaft through flanged bushings fitted from opposite housing ends.",
            )
        )
        if "spacer" in ops:
            return main + rng.choice(
                (
                    " Bridge the space between barrels with a sleeve spacer.",
                    " A spacer fills the intervening gap.",
                )
            )
        return main + rng.choice(
            (
                " Leave out the spacer between barrels.",
                " Nothing fills the intervening gap around the shaft.",
            )
        )
    if "ring" in ops:
        return rng.choice(
            (
                "Seat a ring concentrically in a surrounding sleeve with both ends flush.",
                "Draw the ring and matching outer seat flush at either end.",
            )
        )
    if "planter" in ops:
        main = rng.choice(("Start with an open cylindrical planter.", "Make a round planter."))
        if "spiral" in ops:
            main += " Wind raised spiral ribs upwards as viewed from above."
        if "drain" in ops:
            main += " Drain through holes in the floor."
        if "saucer" in ops:
            main += " Fit a saucer clear of the widest outline."
        return main
    main = rng.choice(("Draw a rectangular plate.", "Use a rectangular plate as the blank."))
    if "drill" in ops:
        main += " Give each corner a through hole inset equally from adjacent edges."
    if "pocket" in ops:
        main += " Sink a round pocket centrally into the top."
    return main


def _unsupported(ops, index):
    if "spiral" in ops:
        return "Reverse the winding direction halfway up each rib."
    extra = {
        "shaft": (
            "Use oval flanges on the bushings.",
            "Add a blind socket at the end of the shaft.",
            "Double the clearance at the shaft only.",
            "Split the housing lengthwise into removable halves.",
        ),
        "plate": (
            "Round off the plate corners.",
            "Bevel the underside along the perimeter.",
        ),
        "ring": (
            "Interrupt the ring with a gap right through the wall.",
            "Add a circumferential groove around the seat.",
        ),
        "planter": (
            "Flare the top outwards.",
            "Sculpt a pouring lip into the rim.",
        ),
    }[ops[0]]
    return extra[index % len(extra)]


def _literal(field, value):
    if field in {"drains", "ribs"}:
        return str(int(value))
    number = f"{value:.4f}".rstrip("0").rstrip(".")
    if field == "twist":
        return number + " degrees"
    return ("±" if field == "tolerance" else "") + number + " mm"


def _sample(rng, spec):
    _, _, lo, hi, scale = spec
    return rng.randint(lo, hi) / scale


@dataclass(frozen=True)
class _Pair:
    target: Program
    positive: str
    negative: str
    spans: dict
    meta: dict


def _drawing(rng, ops, kind, defect, field, side, cross_check, extra):
    family = ops[0]
    specs = {k: spec for op in ops for k, spec in _FIELDS.get(op, {}).items()}
    keys = list(required(ops))
    rng.shuffle(keys)
    # A unique literal identifies every occurrence even across corrections.
    while True:
        values = {k: _sample(rng, specs[k]) for k in keys}
        numbers = list(values.values())
        alternate = None
        if kind == "corrected" or defect == "conflict":
            alternate = _sample(rng, specs[field])
            numbers.append(alternate)
        reference_name, reference = None, None
        if cross_check:
            reference_name, reference = _reference(rng, family, field, values)
            numbers.append(reference)
        if len(set(numbers)) == len(numbers):
            break

    labels = {k: rng.choice(specs[k][:2]) for k in keys}
    patterns = (
        "Allow {value} for the {label}.",
        "I have {value} down for the {label}.",
        "The {label} comes to {value}.",
        "For the {label} put {value}.",
        "I need the {label} at {value}.",
        "Set the {label} at {value}.",
    )
    live = {
        k: rng.choice(patterns).format(label=labels[k], value=_literal(k, values[k])) for k in keys
    }
    name = labels[field]
    current = _literal(field, values[field])
    old = _literal(field, alternate) if alternate is not None else None
    old_first = (side == 0) if kind == "corrected" else None
    positive = dict(live)
    if kind == "corrected":
        if old_first:
            prior = rng.choice(
                (
                    f"Discard the superseded {name} of {old}.",
                    f"We had {old} for the {name} before the revision.",
                )
            )
            live[field] = f"The replacement {name} is {current}."
            positive[field] = f"{prior} {live[field]}"
        else:
            prior = rng.choice(
                (
                    f"This replaces {old} on the earlier sheet.",
                    f"The former {name} of {old} is obsolete.",
                )
            )
            positive[field] += " " + prior
    elif kind == "retained":
        positive[field] += rng.choice(
            (
                " Rechecking this callout confirmed it.",
                " This measurement survives the revision unchanged.",
                " That figure has been reconfirmed.",
            )
        )

    negative = dict(positive)
    if defect == "withdrawn":
        negative[field] += rng.choice(
            (
                f" Retract all figures for the {name} pending a new measurement.",
                f" The {name} has since been withdrawn entirely. No figure applies.",
            )
        )
    elif defect == "ambiguous":
        negative[field] += rng.choice(
            (
                f" I cannot tell if the {name} belongs here or on another assembly.",
                f" The {name} may belong to a different drawing. Please ask before using it.",
            )
        )
    elif defect == "conflict":
        a, b = (old, current) if old_first else (current, old)
        negative[field] = (
            f"One instruction sets the {name} at {a}, another at {b}. "
            "Both are mandatory and neither supersedes the other."
        )
    else:
        negative[field] += " " + _unsupported(ops, extra)

    front = [_brief(ops, rng)]
    end = []
    if cross_check:
        wording = rng.choice(("For cross-checking only", "As a reference dimension"))
        (front if rng.randrange(2) else end).append(
            f"{wording}, the {reference_name} is {_literal('mm', reference)}."
        )
    return _Pair(
        Program(ops, values),
        " ".join([*front, *positive.values(), *end]),
        " ".join([*front, *negative.values(), *end]),
        live,
        dict(
            field=field,
            kind=kind,
            negative=defect,
            obsolete=alternate if kind == "corrected" else None,
            old_first=old_first,
            withdrawn=values[field] if defect == "withdrawn" else None,
            reference_name=reference_name,
            reference=reference,
        ),
    )


@cache
def _panel():
    rng = Random(740127)
    pairs = []
    counts = Counter()
    extras = Counter()
    blocks = [ops for ops in ASSEMBLY_PROGRAMS for _ in range(_BLOCKS[ops[0]])]
    for block, ops in enumerate(blocks):
        family = ops[0]
        for mode, kind in enumerate(_KINDS):
            for side in range(2):
                fields = list(required(ops))
                rng.shuffle(fields)
                field = min(fields, key=lambda k: counts[family, kind, k])
                counts[family, kind, field] += 1
                defect = _DEFECTS[(block + mode + 2 * side) % 4]
                check = side == (block // 4 + mode) % 2
                pairs.append(_drawing(rng, ops, kind, defect, field, side, check, extras[family]))
                if defect == "unsupported":
                    extras[family] += 1
    return tuple(pairs)


def metadata(pair):
    return dict(_panel()[pair].meta)


def spans(pair):
    """Literal clauses stating the active values only."""
    return dict(_panel()[pair].spans)


def omitted_fields():
    return {
        i: p.meta["field"]
        for i, p in enumerate(_panel())
        if p.meta["negative"] in {"withdrawn", "ambiguous"}
    }


def records():
    rows = []
    missing = omitted_fields()
    for i, p in enumerate(_panel()):
        common = dict(pair=i, cluster=i, family=p.target.ops[0])
        rows.append(
            dict(**common, text=p.positive, issue="complete", target=p.target, missing=None)
        )
        reason = "omission" if i in missing else p.meta["negative"]
        rows.append(
            dict(**common, text=p.negative, issue=reason, target=None, missing=missing.get(i))
        )
    return rows
