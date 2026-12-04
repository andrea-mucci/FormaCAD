"""Program-first training examples with disjoint evaluation combinations and sentence frames."""

import random
import re
from . import whole6 as w

HELD = [
    ("hole", "line_y", "chamfer_bottom"),
    ("rectangle", "grid", "fillet_top"),
    ("hole", "line_x", "fillet_vertical"),
    ("rectangle", "line_y", "chamfer_top"),
    ("hole", "grid", "chamfer_vertical"),
    ("rectangle", "line_x", "fillet_bottom"),
]


def example(r, combo, held, initial=False):
    seed, pattern, finish = combo
    ops = ["plate", seed, *filter(None, [pattern, finish])]
    sx, sy = r.choice([-1, 1]), r.choice([-1, 1])
    nums = dict(
        width=r.randrange(182, 210),
        depth=r.randrange(154, 177),
        thickness=r.randrange(8, 15),
        x=-sx * r.randrange(25, 36),
        y=-sy * r.randrange(24, 33),
        length=r.randrange(13, 21),
        span=r.randrange(7, 11),
        diameter=r.randrange(5, 12),
        index=1,
        n=r.randint(2, 3),
        nx=r.randint(2, 3),
        ny=r.randint(2, 3),
        px=sx * r.randint(27, 36),
        py=sy * r.randint(25, 31),
        size=r.randint(1, 3),
    )
    nums["pitch"] = nums["py" if pattern == "line_y" else "px"]
    pick = r.choice
    stock = ["width {width}", "depth {depth}", "thickness {thickness}"]
    r.shuffle(stock)
    base = pick(["Plate ", "Start with a plate ", "Make a base plate "]) + ", ".join(stock)
    dims = ["X {x}", "Y {y}"] + (
        ["length {length}", "width {span}"] if seed == "rectangle" else ["diameter {diameter}"]
    )
    r.shuffle(dims)
    cut = (
        pick(
            [
                "Cut a rectangular window",
                "Make a rectangular through cut",
                "Rectangular opening",
                "Sketch a rectangle",
                "Add a rectangular cutout",
            ]
        )
        if seed == "rectangle"
        else pick(["Drill a through hole", "Hole", "Add a single bore"])
    )
    if held:
        base = "For this slab use " + " and ".join(stock)
        cut = "Please " + (
            "mill a rectangular aperture all the way through"
            if seed == "rectangle"
            else "put a single through bore"
        )
    parts = [base, cut + pick([", ", " at ", " with "]) + pick([", ", " and "]).join(dims)]
    action = pick(["Repeat", "Tile", "Array", "Replicate"]) + " feature {index} "
    pitch = pick(["pitch", "spacing", "step"])
    if pattern == "grid":
        counts = ["{nx} columns", "{ny} rows"]
        steps = ["X " + pitch + " {px}", "Y " + pitch + " {py}"]
        r.shuffle(counts)
        r.shuffle(steps)
        a, b = " and ".join(counts), " and ".join(steps)
        parts.append(
            action
            + (
                "using " + b + " for " + a
                if held
                else pick(["in " + a + " with " + b, "with " + b + " in " + a])
            )
        )
    elif pattern:
        axis = pattern[-1].upper()
        a = "along " + axis
        b = "{n} " + pick(["instances", "positions", "total"])
        c = pitch + " {pitch}"
        if held:
            parts.append(
                "For feature {index} make a row " + a + " at " + c + " with " + b + " altogether"
            )
        else:
            parts.append(
                pick(
                    [
                        *(
                            []
                            if initial
                            else [
                                action + "using " + c + " with " + b + " " + a,
                                action + b + " at " + c + " " + a,
                                "For feature {index} make a row " + a + " at " + c + " with " + b,
                                "Make a row " + a + " from feature {index} at " + c + " with " + b,
                            ]
                        ),
                        action + a + ", " + b + ", " + c,
                        action + "with " + b + " " + a + " at " + c,
                        action + a + " using " + c + " for " + b,
                        "Make a row from feature {index} " + a + " with " + b + " at " + c,
                    ]
                )
            )
    if finish:
        kind, edge = finish.split("_")
        verb = pick(["Chamfer", "Bevel"] if kind == "chamfer" else ["Fillet", "Round"])
        zone = edge + " " + ("edges" if edge != "vertical" else "corners")
        size = pick(["", "size ", "radius " if kind == "fillet" else "setback "]) + "{size}"
        parts.append(
            "Finally give the " + zone + " a " + size + " " + verb
            if held
            else pick(
                [
                    verb + " the " + zone + " to " + size,
                    "Apply a " + size + " " + verb + " to the " + zone,
                    "On the " + zone + " " + verb + " by " + size,
                    verb + " by " + size + " on the " + zone,
                    "Give the " + zone + " a " + size + " " + verb,
                ]
            )
        )
    template = (". " if held else pick([". ", ", then ", "; "])).join(parts) + "."
    labels = re.findall(r"\{(\w+)\}", template)

    def value(k):
        if k in ("index", "nx", "ny", "n"):
            return str(nums[k])
        return f"{nums[k]} mm" if r.random() < 0.75 else f"{nums[k] / 10:g} cm"

    text = template.format(**{k: value(k) for k in labels})
    words, values = w.tokens(text)
    assert len(values) == len(labels)
    return dict(text=text, operations=ops, roles=labels, words=words, values=values)


def training(n=5400, initial=False):
    r = random.Random(610)
    for _ in range(n):
        while True:
            combo = (
                r.choice(["rectangle", "hole"]),
                r.choice([None, "line_x", "line_y", "grid"]),
                r.choice([None, None, *w.OPS[8:]]),
            )
            if combo not in HELD:
                break
        yield example(r, combo, False, initial)


def evaluation():
    r = random.Random(611)
    for _ in range(6):
        for combo in HELD:
            yield example(r, combo, True)
