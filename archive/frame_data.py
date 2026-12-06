"""Deterministic supervision for compound rotations and named boss attachments."""

import random
import re

COUNTS = dict(train=3000, validation=160, frames=36)
ORDINALS = ("first", "second", "third", "fourth")
CHILDREN = ("boss_hole", "boss_pocket")
# Last option in each bank is reserved for frames.
TITLES = {
    "plate": ("Plate", "Rectangular base", "Start with a plate", "Use flat rectangular stock"),
    "boss": ("Round boss", "Raise a cylindrical boss", "Add a boss", "Build a solid circular boss"),
    "hole": ("Hole", "Through hole", "Drill through", "Add a straight hole"),
    "compound": (
        "Compound hole",
        "Drill a double tilted through hole",
        "Inclined hole with two rotations",
        "Drill through at a compound angle",
    ),
    "boss_hole": (
        "Drill through the boss and plate",
        "Boss through hole",
        "Cut a through bore",
        "Make a hole right through the boss and base",
    ),
    "boss_pocket": (
        "Blind pocket",
        "Cut a blind hole in the boss",
        "Boss pocket",
        "Sink a blind recess from the boss top",
    ),
}
MIRRORS = {
    "none": ("single", "", "one only", "one instance only"),
    "x": ("mirror left and right", "reflect across Y", "opposite X signs", "reflect left to right"),
    "y": ("mirror top and bottom", "reflect across X", "opposite Y signs", "reflect top to bottom"),
    "both": (
        "mirror both axes",
        "all four quadrants",
        "four mirrored copies",
        "reflect in both centerlines",
    ),
}


def render(rng, split, i):
    held = split == "frames"

    def phrase(options):
        return options[-1] if held else rng.choice(options[:-1])

    def unit(v):
        return f"{v:g} mm" if rng.random() < 0.8 else f"{v / 10:g} cm"

    p = dict(
        width=rng.randrange(264, 291, 2),
        depth=rng.randrange(222, 245, 2),
        thickness=rng.randint(12, 17),
    )
    features, clauses, bindings, roles = [], [], [], []

    def describe(kind, values, feature):
        chunks = []
        if kind in CHILDREN:
            j = feature["parent"]
            ref = "previous" if j == len(features) - 1 and rng.random() < 0.35 else ORDINALS[j - 1]
            chunks.append(
                (
                    phrase(
                        (
                            f"on the {ref} feature",
                            f"attach to the {ref} feature",
                            f"on the {ref} feature top",
                            f"use the {ref} feature as parent",
                        )
                    ),
                    [],
                )
            )
        elif kind != "plate":
            chunks.append((phrase(MIRRORS[feature["mirror"]]), []))
        for role, key in values.items():
            if role == "tilt":
                continue
            if role == "angle":
                a = f"{p[key]:g} degrees"
                b = f"{p[values['tilt']]:g} degrees"
                chunks.append(
                    (
                        phrase(
                            (
                                f"rotate about X by {a} then about Y by {b}",
                                f"X tilt {a} followed by Y tilt {b}",
                                f"{a} around global X then {b} around global Y",
                                f"turn {a} about the X axis and then turn {b} about the fixed Y axis",
                            )
                        ),
                        ["angle", "tilt"],
                    )
                )
                continue
            v = unit(p[key])
            if role in ("x", "y"):
                axis = role.upper()
                anchor = feature[role + "_from"]
                if kind in CHILDREN:
                    text = phrase(
                        (
                            f"local {axis} {v}",
                            f"{axis} offset {v} from boss center",
                            f"{v} along local {axis}",
                            f"set {axis} relative to its center to {v}",
                        )
                    )
                elif anchor == "center":
                    text = phrase(
                        (
                            f"center {axis} {v}",
                            f"{axis} {v}",
                            f"{v} on {axis} from center",
                            f"{axis} measured from plate center is {v}",
                        )
                    )
                else:
                    text = phrase(
                        (
                            f"{anchor} inset {v}",
                            f"{v} from {anchor}",
                            f"offset {v} from the {anchor} edge",
                            f"allow {v} in from the {anchor} edge",
                        )
                    )
            else:
                label = "recess depth" if role == "recess" else role
                text = phrase(
                    (f"{label} {v}", f"{v} {label}", f"{label} of {v}", f"set the {label} to {v}")
                )
            chunks.append((text, [role]))
        rng.shuffle(chunks)
        for _, fields in chunks:
            roles.extend(fields)
            bindings.extend(values[k] for k in fields)
        clauses.append(
            phrase(TITLES[kind])
            + ", "
            + rng.choice([", ", ", ", " and "]).join(s for s, _ in chunks if s)
        )

    describe("plate", {k: k for k in p}, {})
    cells = rng.sample([(33, 29), (90, 29), (33, 80), (90, 80)], 4)

    def add(kind, parent=None, side=1):
        f = dict(kind=kind, x_from="center", y_from="center", mirror="none")
        if parent:
            f["parent"] = parent
            dims = dict(
                x=side * rng.randint(6, 8), y=rng.randint(-4, 4), diameter=rng.randint(4, 8)
            )
            if kind == "boss_pocket":
                dims["recess"] = rng.randint(4, 12)
        else:
            f["mirror"] = rng.choice(("none", "none", "x", "y", "both"))
            dims = {}
            for axis, offset, span, edges in zip(
                "xy",
                cells.pop(),
                ("width", "depth"),
                (("left", "right"), ("bottom", "top")),
                strict=True,
            ):
                anchor = f[axis + "_from"] = rng.choice((*edges, "center"))
                center = (offset + rng.randint(-1, 1)) * rng.choice((-1, 1))
                dims[axis] = (
                    center
                    if anchor == "center"
                    else p[span] // 2 + (center if anchor == edges[0] else -center)
                )
            dims["diameter"] = rng.randint(4, 9)
            if kind == "boss":
                dims.update(diameter=rng.randrange(34, 41, 2), height=rng.randint(8, 15))
            if kind == "compound":
                for role in ("angle", "tilt"):
                    dims[role] = rng.choice((-1, 1)) * rng.randint(8, 27)
        idx = len(features) + 1
        fields = {}
        for role, value in dims.items():
            name = f"f{idx}_{role}"
            fields[role] = f[role] = name
            p[name] = value
        features.append(f)
        describe(kind, fields, f)
        return idx

    scenario = i % 6
    if scenario == 0:
        add("compound")
        add("hole")
    else:
        base = {
            1: ["boss"],
            2: ["boss", "boss"],
            3: ["boss", "boss", "compound"],
            4: ["boss"] * 4,
            5: ["compound", "boss"],
        }[scenario]
        rng.shuffle(base)
        parents = []
        for kind in base:
            idx = add(kind)
            if kind == "boss":
                parents.append(idx)
        parent = rng.choice(parents)
        child = rng.choice(CHILDREN)
        add(child, parent)
        if scenario == 5:
            add(CHILDREN[1 - CHILDREN.index(child)], parent, -1)
    edits = []

    def bump(key, amount):
        edits.append({key: p[key] + amount})

    for f in features:
        if f["kind"] == "compound":
            for k in ("angle", "tilt"):
                key = f[k]
                bump(key, 3 if p[key] > 0 else -3)
        if f["kind"] == "boss":
            if any(x.get("parent") == features.index(f) + 1 for x in features):
                bump(f["x"], 2)
                bump(f["height"], 2)
            elif held:
                bump(f["y"], 2)
        if f["kind"] in CHILDREN and held:
            bump(f["y"], 1)
    if held:
        bump("thickness", 2)
    prefix = "frames" if held else "frame_" + split
    return dict(
        id=f"{prefix}{i:04}",
        split=split,
        prompt=". ".join(clauses) + ".",
        request=dict(parameters=p, features=features, edits=edits),
        bindings=bindings,
        roles=roles,
    )


def data():
    seen = set()
    for split, count in COUNTS.items():
        rng = random.Random("frames-01-" + split)
        for i in range(count):
            while True:
                row = render(rng, split, i)
                key = re.sub(r"[+-]?\d+(?:\.\d+)? (?:mm|cm|degrees)", "@", row["prompt"].lower())
                if key not in seen:
                    break
            seen.add(key)
            yield row
