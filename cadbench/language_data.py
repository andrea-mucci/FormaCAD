"""Render new descriptions of fitting and validation recipes while preserving every dimension link."""

from decimal import Decimal
import random
import re

from .hybrid import patch
from .hybrid_data import normalize
from .hybrid_geometry import _parse


def _length(value, rng):
    number = Decimal(str(value))
    options = [(number, "mm"), (number, "mm"), (number / 10, "cm")]
    inches = number / Decimal("25.4")
    if inches.as_tuple().exponent >= -4:
        options.append((inches, rng.choice(("in", "inches"))))
    size, unit = rng.choice(options)
    return format(size.normalize(), "f") + rng.choice((" ", " ", "")) + unit


def _description(steps, rng):
    """Place a unique marker at each definition. Cross references name the owning feature."""
    pick = rng.choice

    def dimension(n, noun, adjective):
        v = "{" + str(n) + "}"
        return pick([f"{noun} {v}", f"{v} {adjective}", f"{noun} of {v}", f"{noun} {v}"])

    def join(items):
        rng.shuffle(items)
        return ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else items[0]

    stock, sizes = steps[0]
    thickness = dimension(sizes[-1], "thickness", "thick")
    if stock == "plate":
        name = pick(["plate", "rectangular plate", "rectangular base", "flat rectangular blank"])
        dims = [
            dimension(sizes[0], pick(["width", "width", "X span"]), "wide"),
            dimension(sizes[1], pick(["depth", "depth", "Y span"]), "deep"),
            thickness,
        ]
    else:
        name = pick(["disk", "round disk", "disc", "circular base", "round blank", "round spacer"])
        dims = [dimension(sizes[0], pick(["diameter", "outside diameter"]), "across"), thickness]
    intro = pick(["Make", "Use", "I need", "Please make", "Start with", "The base is"])
    base = f"{intro} a {name}" + pick([", ", ", ", " with "]) + join(dims)
    features = []
    owners = {}
    for op, args in steps[1:]:
        n = args[0]
        if op == "square":
            side = dimension(n, "side length", "on each side")
            feature = pick(
                [
                    "centered square through opening",
                    "central square through hole",
                    "square cutout through the middle",
                ]
            )
            features.append(f"Cut a {feature}, {side}")
            continue
        labels = {
            "bore": [
                "central through hole",
                "through bore in the middle",
                "centered round through hole",
            ],
            "boss": [
                "central round boss",
                "centered cylindrical post",
                "round raised boss in the middle",
            ],
            "pocket": [
                "central blind round pocket",
                "centered circular recess",
                "blind cylindrical pocket in the middle",
            ],
        }
        if op in labels:
            owner = "center feature"
            feature = "a " + pick(labels[op])
            location = ""
        else:
            pair = op[0] in "xy"
            owner = "axis pair" if pair else "four corner features"
            feature = ("two " if pair else "four ") + pick(
                ["through holes", "round through holes", "holes all the way through"]
                if op.endswith("holes") or op == "corners"
                else ["round posts", "cylindrical bosses", "raised studs", "round pegs"]
            )
            if pair:
                axis = op[0].upper()
                span = "diameter" if stock == "disk" else ("width" if axis == "X" else "depth")
                location = pick(
                    [
                        f"at plus and minus a quarter of the {span} on the {axis} axis",
                        f"on the {axis} axis a quarter of the {span} either side of center",
                        f"along {axis} at opposite quarter {span} offsets from the center",
                    ]
                )
            else:
                location = pick(
                    [
                        "at all four combinations of quarter width and quarter depth offsets",
                        "at the corners of the centered half width by half depth rectangle",
                        "at every combination of positive and negative quarter spans in X and Y",
                    ]
                )
        if n in owners:
            ref = owners[n]
            size = pick(
                [
                    f"the same diameter as the {ref}",
                    f"diameter matching the {ref}",
                    f"diameter linked to the {ref}",
                    f"a shared diameter with the {ref}",
                ]
            )
        else:
            owners[n] = owner
            size = dimension(n, "diameter", "in diameter")
        dims = [size]
        if len(args) == 2:
            dims.append(
                dimension(args[1], "depth", "deep")
                if op == "pocket"
                else dimension(args[1], "height", "high")
            )
        action = (
            pick(["Add", "Make", "Put", "Include"])
            if op in ("boss", "xposts", "yposts", "studs")
            else pick(["Cut", "Make", "Include"])
        )
        desc = f"{action} {feature}"
        spec = pick(["with ", "", ""]) + join(dims)
        if location:
            desc = pick(
                [
                    f"{desc} {location}, {spec}",
                    f"{desc}, {spec} {location}",
                    f"{location.capitalize()}, {desc.lower()}, {spec}",
                ]
            )
        else:
            desc += ", " + spec
        features.append(desc)
    rng.shuffle(features)
    features.insert(0 if rng.random() < 0.75 else rng.randrange(len(features) + 1), base)
    return ". ".join(features) + "."


def augment(row, seed):
    """Return a new row in its original split. permutation[new_slot] names the original slot."""
    if row["split"] not in ("train", "validation"):
        raise ValueError("only fitting and validation rows may be augmented")
    rng = random.Random(f"{seed}/{row['id']}")
    original = row["values"]
    template = _description(_parse(row["tokens"], original), rng)
    order = [int(k) for k in re.findall(r"\{(\d+)\}", template)]
    if sorted(order) != list(range(len(original))):
        raise ValueError("expected one definition of each dimension")
    prompt = template.format(*(_length(v, rng) for v in original))
    text, values = normalize(prompt)
    if values != [original[i] for i in order]:
        raise ValueError("measurement drift")
    remap = {f"@{old}": f"@{new}" for new, old in enumerate(order)}
    tokens = [remap.get(t, t) for t in row["tokens"]]
    old_edit = patch(row["edit_request"], original)
    if row["edits"] != [old_edit]:
        raise ValueError("inconsistent source edit")
    key, value = next(iter(old_edit.items()))
    target = remap["@" + key[1:]]
    command = f"Set {target} to {value} mm"
    edit = patch(command, values)
    restored = [f"@{order[int(t[1:])]}" if t.startswith("@") else t for t in tokens]
    restored_edit = {f"p{order[int(k[1:])]}": v for k, v in edit.items()}
    if restored != row["tokens"] or restored_edit != old_edit:
        raise ValueError("slot round trip failed")
    return dict(
        row,
        prompt=prompt,
        text=text,
        values=values,
        tokens=tokens,
        edits=[edit],
        edit_request=command,
        permutation=order,
        source="project-authored recipe paraphrase",
        training_approved=False,
    )
