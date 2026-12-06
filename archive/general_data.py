"""Language supervision for inclined bores and dependent boss cuts."""

import random
import re
from .unified_data import SIZES as OLD

NEW = {
    "tilted_x": ("diameter", "angle"),
    "tilted_y": ("diameter", "angle"),
    "bored_boss": ("diameter", "height", "bore"),
    "recessed_boss": ("diameter", "height", "bore", "recess"),
}
SIZES = OLD | NEW
# The final phrase in each bank is reserved for the advanced evaluation.
NAMES = {
    "plate": (
        "Start with rectangular stock",
        "Plate",
        "Make a base plate",
        "Use a flat plate",
        "Prepare a rectangular base plate",
    ),
    "hole": (
        "Round hole",
        "Drill straight through",
        "Circular through hole",
        "Put a through hole",
        "Drill one through opening",
    ),
    "square": (
        "Square opening",
        "Square hole",
        "Cut a square through the stock",
        "Square cutout",
        "Make a square aperture",
    ),
    "pocket": (
        "Pocket",
        "Circular blind pocket",
        "Mill a round recess",
        "Round pocket",
        "Cut a circular flat bottom pocket",
    ),
    "boss": (
        "Add a boss",
        "Cylindrical boss",
        "Raise a round boss",
        "Solid boss",
        "Build up a round boss",
    ),
    "slot_x": (
        "Horizontal through slot",
        "Slot parallel to X",
        "Long slot along X",
        "Horizontal slot",
        "Through slot running parallel to X",
    ),
    "slot_y": (
        "Vertical through slot",
        "Slot parallel to Y",
        "Long slot along Y",
        "Vertical slot",
        "Through slot running parallel to Y",
    ),
    "counterbore": (
        "Counterbore",
        "Counterbored through hole",
        "Drill a counterbore",
        "Stepped counterbore",
        "Add a cylindrical counterbore",
    ),
    "countersink": (
        "Countersink",
        "Countersunk through hole",
        "Drill a countersink",
        "Tapered countersink",
        "Add a conical countersink",
    ),
    "bored_boss": (
        "Bored boss",
        "Boss with concentric through hole",
        "Add a hollow boss drilled through the plate",
        "Through bored boss",
        "Raise a boss and drill through its centre and the plate",
    ),
    "recessed_boss": (
        "Recessed boss",
        "Boss with blind bore",
        "Add a boss with concentric pocket",
        "Blind bored boss",
        "Raise a boss and cut a blind recess into its centre",
    ),
}
for axis in "XY":
    NAMES["tilted_" + axis.lower()] = (
        f"Tilted hole about {axis}",
        f"Drill inclined through hole rotated around {axis}",
        f"Through bore tilted about the {axis} axis",
        f"Angle drill around global {axis}",
        f"Drill through on an incline about the global {axis} axis",
    )
MIRROR = {
    "none": (
        "",
        "one only",
        "single hole or feature",
        "single",
        "only one instance",
        "make just this one",
    ),
    "x": (
        "mirror left and right",
        "reflect about vertical centerline",
        "mirror across Y",
        "copy to the other side in X",
        "opposite X signs",
        "mirror it across the vertical centre line",
    ),
    "y": (
        "mirror top and bottom",
        "reflect about horizontal centerline",
        "mirror across X",
        "copy to the other side in Y",
        "opposite Y signs",
        "mirror it across the horizontal centre line",
    ),
    "both": (
        "mirror in both directions",
        "four symmetric positions",
        "reflect across both axes",
        "all quadrants",
        "mirror in X and Y",
        "put reflected copies in the other three quadrants",
    ),
}
RANGES = {
    "diameter": (5, 9),
    "bore": (4, 9),
    "height": (10, 15),
    "recess": (3, 6),
    "side": (7, 13),
    "length": (15, 23),
    "width": (4, 8),
    "mouth": (14, 17),
}
COUNTS = {"train": 5000, "validation": 250, "advanced": 48}


def render(rng, split, index):
    held = split == "advanced"

    def pick(bank):
        return bank[-1] if held else rng.choice(bank[:-1])

    p = dict(
        width=rng.randrange(242, 275, 2),
        depth=rng.randrange(210, 243, 2),
        thickness=rng.randint(14, 20),
    )
    features, bindings, roles, clauses = [], [], [], []

    def clause(kind, fields, links):
        title = pick(NAMES[kind])
        if kind == "countersink" and "recess" not in fields:
            title += " 90 degrees"
        chunks = []
        if kind != "plate":
            mirror = pick(MIRROR[features[-1]["mirror"]])
            if mirror:
                chunks.append((mirror, None))
        for role, key in fields.items():
            n = p[key]
            v = f"{n:g} mm" if rng.random() < 0.72 else f"{n / 10:g} cm"
            if role == "angle":
                v = f"{n:g} degrees"
            label = dict(
                side="side length",
                mouth="mouth diameter",
                recess="recess depth",
                bore="inner bore diameter",
                angle="tilt angle",
            ).get(role, role)
            if role == "diameter":
                if "bore" in fields:
                    label = "outer diameter"
                if "mouth" in fields:
                    label = "through diameter"
            if role in links:
                text = pick(
                    (
                        f"use the same {label}",
                        f"reuse the previous {label}",
                        f"match its {label}",
                        f"linked {label} to previous",
                        f"repeat the preceding {label} dimension",
                    )
                )
            elif role in ("x", "y"):
                edge = features[-1][role + "_from"]
                if edge == "center":
                    text = pick(
                        (
                            f"{role} {v}",
                            f"at {role} = {v}",
                            f"{role} coordinate {v} from center",
                            f"center {role} at {v}",
                            f"{role} is {v} relative to centre",
                            f"set the centre based {role} coordinate to {v}",
                        )
                    )
                else:
                    text = pick(
                        (
                            f"{v} from {edge}",
                            f"{edge} offset of {v}",
                            f"{v} inside the {edge} edge",
                            f"distance to {edge} {v}",
                            f"{edge} margin {v}",
                            f"keep its centre {v} in from the {edge} boundary",
                        )
                    )
            else:
                adj = dict(
                    width="wide", depth="deep", thickness="thick", height="high", length="long"
                ).get(role, label)
                text = pick(
                    (
                        f"{label} {v}",
                        f"{v} {adj}",
                        f"with {label} of {v}",
                        f"{label} is {v}",
                        f"{v} in {label}",
                        f"{label} set to {v}",
                        f"give it a {label} of {v}",
                    )
                )
            chunks.append((text, role))
        rng.shuffle(chunks)
        for _, role in chunks:
            if role:
                roles.append(role)
                bindings.append(fields[role])
        sep = rng.choice([", ", ", ", " ", " and "])
        clauses.append(title + sep + sep.join(s for s, _ in chunks))

    clause("plate", {k: k for k in p}, set())
    if held:
        kinds = [
            ("tilted_x", "tilted_y")[index % 2],
            ("bored_boss", "recessed_boss")[(index // 2) % 2],
        ]
        if index % 3 == 0:
            kinds.append(tuple(OLD)[index // 3 % len(OLD)])
    else:
        kinds = [rng.choice(tuple(NEW)), rng.choice(tuple(OLD))]
        kinds.extend(rng.choices(tuple(SIZES), k=rng.choice([0, 1, 1, 2])))
    rng.shuffle(kinds)
    cells = rng.sample([(30, 29), (82, 29), (30, 78), (82, 78)], len(kinds))
    for i, (kind, cell) in enumerate(zip(kinds, cells, strict=True), 1):
        f = dict(kind=kind, mirror=rng.choice(tuple(MIRROR)))
        fields = {}
        links = set()
        for axis, pos, span, edges in zip(
            "xy", cell, ("width", "depth"), (("left", "right"), ("bottom", "top")), strict=True
        ):
            origin = f[axis + "_from"] = rng.choice((*edges, "center"))
            v = (pos + rng.randint(-2, 2)) * rng.choice([-1, 1])
            key = fields[axis] = f"f{i}_{axis}"
            p[key] = v if origin == "center" else p[span] / 2 + (v if origin == edges[0] else -v)
        sizes = SIZES[kind]
        if kind == "countersink" and rng.random() < 0.5:
            sizes = sizes[:-1]
        for role in sizes:
            if role == "angle":
                value = rng.randint(10, 27) * rng.choice([-1, 1])
            else:
                lo, hi = (18, 25) if role == "diameter" and "bore" in sizes else RANGES[role]
                if (
                    features
                    and role in features[-1]
                    and lo <= p[features[-1][role]] <= hi
                    and rng.random() < 0.6
                ):
                    fields[role] = features[-1][role]
                    links.add(role)
                    continue
                value = rng.randint(lo * 2, hi * 2) / 2
            key = fields[role] = f"f{i}_{role}"
            p[key] = value
        features.append(f | fields)
        clause(kind, fields, links)
    edits = [dict(width=p["width"] + 4)]
    for f in features:
        if "angle" in f:
            key = f["angle"]
            edits.append({key: p[key] + (3 if p[key] > 0 else -3)})
        if "bore" in f:
            role = ("height", "bore", "recess" if "recess" in f else "height")[(index // 4) % 3]
            key = f[role]
            edits.append({key: p[key] + 1})
    if held:
        key = features[0]["x"]
        edits.append({key: p[key] + 2})
    prefix = split if held else "general_" + split
    return dict(
        id=f"{prefix}{index:04}",
        split=split,
        prompt=". ".join(clauses) + ".",
        request=dict(parameters=p, features=features, edits=edits),
        bindings=bindings,
        roles=roles,
    )


def data():
    """Generate deterministic prompts without reusing a complete masked template."""
    seen = set()
    for split, count in COUNTS.items():
        rng = random.Random("general-v1-" + split)
        for i in range(count):
            while True:
                row = render(rng, split, i)
                key = re.sub(r"[+-]?\d+(?:\.\d+)? (?:mm|cm|degrees)", "@", row["prompt"].lower())
                if key not in seen:
                    break
            seen.add(key)
            yield row
