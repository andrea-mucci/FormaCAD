"""Deterministic multi-feature supervision for the unified CAD parser."""

import itertools
import json
import random
import re

COUNTS = {"train": 5000, "validation": 300, "test": 60, "wording": 60}
SIZES = {
    "hole": ("diameter",),
    "slot_x": ("length", "width"),
    "slot_y": ("length", "width"),
    "pocket": ("diameter", "recess"),
    "boss": ("diameter", "height"),
    "counterbore": ("diameter", "mouth", "recess"),
    "countersink": ("diameter", "mouth", "recess"),
    "square": ("side",),
}
LIMITS = dict(
    diameter=(4, 9),
    mouth=(13, 17),
    recess=(3, 7),
    height=(3, 10),
    side=(6, 13),
    length=(14, 20),
    width=(4, 9),
)
# The last description in each group is reserved for the wording challenge.
NAMES = {
    "plate": ("Plate", "Rectangular plate", "Start with a plate", "Use a rectangular plate"),
    "hole": ("Hole", "Drill a through hole", "Round through hole", "Make a circular through hole"),
    "slot_x": (
        "Horizontal slot",
        "Slot along X",
        "X aligned slot",
        "Cut a horizontal through slot",
    ),
    "slot_y": ("Vertical slot", "Slot along Y", "Y aligned slot", "Cut a vertical through slot"),
    "square": (
        "Square through opening",
        "Square cutout",
        "Square hole",
        "Cut a square through hole",
    ),
    "pocket": ("Round pocket", "Circular pocket", "Pocket", "Mill a circular pocket"),
    "boss": ("Round boss", "Circular boss", "Boss", "Raise a cylindrical boss"),
    "counterbore": (
        "Counterbore",
        "Counterbored hole",
        "Drill a counterbore",
        "Make a counterbore",
    ),
    "countersink": ("Countersink", "Countersunk hole", "Drill a countersink", "Make a countersink"),
}
MIRRORS = {
    "none": ("single", "one only", "no copies", "just a single instance"),
    "x": (
        "mirror left and right",
        "reflect across the Y axis",
        "both X signs",
        "mirror left to right",
    ),
    "y": (
        "mirror top and bottom",
        "reflect across the X axis",
        "both Y signs",
        "mirror top to bottom",
    ),
    "both": (
        "mirror across both axes",
        "four mirrored copies",
        "all four quadrants",
        "mirror on both axes",
    ),
}
LABELS = {"mouth": "mouth diameter", "recess": "recess depth", "side": "side length"}


def render(rng, split, index, family):
    novel = split == "wording"

    def phrase(options):
        return options[-1] if novel else rng.choice(options[:-1])

    p = dict(
        width=rng.randrange(170, 211, 2),
        depth=rng.randrange(130, 171, 2),
        thickness=rng.randint(16, 22),
    )
    bindings, roles, features, clauses, reused = [], [], [], [], []

    def clause(title, fields, links=()):
        chunks = []
        for role in rng.sample(list(fields), len(fields)):
            name = fields[role]
            bindings.append(name)
            roles.append(role)
            label = LABELS.get(role, role)
            if role == "diameter" and "mouth" in fields:
                label = "bore diameter"
            if role in links:
                reused.append(name)
                chunks.append(
                    phrase(
                        (
                            f"same {label} as previous",
                            f"reuse previous {label}",
                            f"match previous {label}",
                            f"shared {label} with previous",
                            f"repeat previous {label}",
                            f"linked {label} from previous",
                            f"matching the preceding {label}",
                        )
                    )
                )
                continue
            n = p[name]
            value = f"{n:g} mm" if rng.random() < 0.75 else f"{n / 10:g} cm"
            if role in ("x", "y"):
                edge = features[-1][role + "_from"]
                if edge == "center":
                    chunks.append(
                        phrase(
                            (
                                f"{role} {value} from center",
                                f"center {role} {value}",
                                f"{role} offset {value} from plate center",
                                f"{role} measured from center is {value}",
                            )
                        )
                    )
                else:
                    chunks.append(
                        phrase(
                            (
                                f"{value} from the {edge} edge",
                                f"{edge} inset {value}",
                                f"offset {value} inward from {edge}",
                                f"distance from the {edge} edge is {value}",
                            )
                        )
                    )
            else:
                chunks.append(
                    phrase(
                        (
                            f"{label} {value}",
                            f"{value} {label}",
                            f"{label} of {value}",
                            f"{label} measuring {value}",
                        )
                    )
                )
        clauses.append(title + ", " + ", ".join(chunks))

    clause(phrase(NAMES["plate"]), {k: k for k in p})
    # Distinct absolute positions stay separated even when reflected in either axis.
    cells = rng.sample([(20, 18), (55, 18), (20, 45), (55, 45)], len(family))
    for i, (kind, cell) in enumerate(zip(rng.sample(family, len(family)), cells, strict=True), 1):
        mirror = rng.choice(tuple(MIRRORS))
        f = dict(kind=kind, mirror=mirror)
        fields = {}
        links = set()
        title = phrase(NAMES[kind])
        sizes = SIZES[kind]
        if kind == "countersink" and rng.random() < 0.5:
            sizes = sizes[:-1]
            title += " 90 degrees"
        for axis, offset, edges, span in zip(
            "xy", cell, [("left", "right"), ("bottom", "top")], ["width", "depth"], strict=True
        ):
            edge = f[axis + "_from"] = rng.choice((*edges, "center"))
            coordinate = (offset + rng.randint(-1, 1)) * rng.choice((-1, 1))
            fields[axis] = name = f"f{i}_{axis}"
            p[name] = (
                coordinate
                if edge == "center"
                else p[span] // 2 + (coordinate if edge == edges[0] else -coordinate)
            )
        for role in sizes:
            if features and role in features[-1] and rng.random() < 0.55:
                fields[role] = features[-1][role]
                links.add(role)
            else:
                fields[role] = name = f"f{i}_{role}"
                lo, hi = LIMITS[role]
                p[name] = rng.randint(2 * lo, 2 * hi) / 2
        features.append(f | fields)
        clause(title + ", " + phrase(MIRRORS[mirror]), fields, links)
    edits = [{"width": p["width"] + 6}]
    if reused:
        name = rng.choice(reused)
        edits.append({name: p[name] + 0.5})
    return dict(
        id=f"{split}{index:04}",
        split=split,
        prompt=". ".join(clauses) + ".",
        request=dict(parameters=p, features=features, edits=edits),
        bindings=bindings,
        roles=roles,
    )


def data():
    """Hold out unordered operation multisets, including every permutation of each."""
    rng = random.Random(472)
    families = {n: list(itertools.combinations_with_replacement(SIZES, n)) for n in range(1, 5)}
    held = []
    for n in (2, 3, 4):
        rng.shuffle(families[n])
        held.extend(families[n][:4])
        families[n] = families[n][4:]
    designs, templates = set(), set()
    trained = []
    for split, count in COUNTS.items():
        for i in range(count):
            if split == "test":
                family = held[i % len(held)]
            elif split == "wording":
                family = rng.choice(trained)
            else:
                family = rng.choice(families[rng.choice((1, 2, 2, 2, 3, 3, 3, 4))])
            while True:
                row = render(rng, split, i, family)
                design = json.dumps(
                    [row["request"][k] for k in ("parameters", "features")], sort_keys=True
                )
                template = re.sub(r"-?\d+(?:\.\d+)? (?:mm|cm)", "@", row["prompt"].lower())
                if design not in designs and template not in templates:
                    break
            designs.add(design)
            templates.add(template)
            if split == "train":
                trained.append(family)
            yield row
