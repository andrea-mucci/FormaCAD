"""Synthetic labelled sentences. Evaluation uses separate sentence frames."""

import random
import re
from . import ops5 as o


def render(op, edge, template, fields):
    names = re.findall(r"\{(\w+)\}", template)
    text = template.format(**fields)
    words, values = o.tokens(text)
    assert len(names) == len(values) == len(set(names)) and len(words) < o.LIMIT
    labels = dict(zip(values, names, strict=True))
    return dict(text=text, operation=op, edge=edge, words=words, labels=labels)


def frame(r, op, f, held=False, edge="none"):
    pick = r.choice
    if op == "rectangle":
        labels = ["X {x}", "Y {y}", "length {length}", "width {width}"]
        r.shuffle(labels)
        if held:
            template = "For this plate make a rectangular through aperture with " + " and ".join(
                labels
            )
        else:
            noun = pick(["opening", "cut", "cutout", "aperture", "window"])
            action = pick(["Cut a ", "Add a ", "Make a ", "Sketch a ", ""])
            pre = pick(["through ", "sketch ", ""])
            start = pick([", ", " at ", " with ", " centered at ", " using "])
            join = pick([", ", " and ", " with ", ", then "])
            template = f"{action}rectangular {pre}{noun}" + start + join.join(labels)
    elif op in ("fillet", "chamfer"):
        word = pick(["fillet", "round"] if op == "fillet" else ["chamfer", "bevel"])
        label = pick(
            dict(
                vertical=["vertical", "upright"], top=["top", "upper"], bottom=["bottom", "lower"]
            )[edge]
        )
        noun = pick(["edges", "corners"] if edge == "vertical" else ["edges", "rim", "perimeter"])
        group = (
            pick(["the ", "the four ", "all ", "the plate ", "the exterior ", "the stock "])
            + label
            + pick([" ", " outside ", " outer "])
            + noun
        )
        size = pick(["", "radius " if op == "fillet" else "setback ", "size "]) + "{size}"
        template = (
            f"For this plate use {size} to {word} {group}"
            if held
            else pick(
                [
                    f"{word} {group} to {size}",
                    f"{word} {group} by {size}",
                    f"Apply a {size} {word} to {group}",
                    f"On {group} apply a {size} {word}",
                    f"Give {group} a {size} {word}",
                    f"Use a {word} of {size} around {group}",
                    f"For this plate {word} {group} with {size}",
                ]
            )
        )
    else:
        seed = (
            pick(["Repeat", "Replicate", "Array", "Pattern", "Tile"])
            + " "
            + pick(["feature", "operation"])
            + " {index}"
        )
        pitch = pick(["pitch", "spacing", "step"])
        if op == "grid":
            counts = ["{nx} columns", "{ny} rows"]
            steps = ["X " + pitch + " {px}", "Y " + pitch + " {py}"]
            r.shuffle(counts)
            r.shuffle(steps)
            counts = " and ".join(counts)
            steps = " and ".join(steps)
            template = (
                f"{seed} using {steps} for {counts}"
                if held
                else pick(
                    [
                        f"{seed} in {counts} with {steps}",
                        f"{seed} as {counts}, {steps}",
                        f"{seed} with {steps} in {counts}",
                    ]
                )
            )
        else:
            a = op[-1]
            counts = "{n" + a + "} " + pick(["instances", "positions", "total"])
            step = pitch + " {p" + a + "}"
            axis = "along " + a.upper()
            template = (
                f"{seed} using {step} for {counts} {axis}"
                if held
                else pick(
                    [
                        f"{seed} {axis}, {counts}, {step}",
                        f"{seed} with {counts} {axis} at {step}",
                        f"{seed} {axis} with {step} for {counts}",
                    ]
                )
            )
    return render(op, edge, template, f)


def training(seed=501, initial=False):
    style = random.Random(504)
    r = random.Random(seed)
    for i in range(5400):
        op = o.OPS[i % len(o.OPS)]
        edge = r.choice(o.EDGES[1:]) if op in ("fillet", "chamfer") else "none"
        f = dict(index=str(r.randint(1, 5)), nx=str(r.randint(2, 4)), ny=str(r.randint(2, 4)))
        for k in ("x", "y", "px", "py", "length", "width", "size"):
            sign = r.choice([-1, 1]) if k in ("x", "y", "px", "py") else 1
            f[k] = f"{sign * r.randint(1, 90) / 10:g} {r.choice(list(o.UNITS))}"
        row = frame(r, op, f, edge=edge)
        if not initial:
            prefix = style.choice(
                [
                    "",
                    "",
                    "",
                    "Please ",
                    "Finally ",
                    "Next ",
                    "On this plate ",
                    "For the stock ",
                    "Then ",
                    "For this part ",
                    "Now ",
                    "On the plate ",
                ]
            )
            # Vary politeness and lead-ins independently of the target operation.
            if prefix:
                text = prefix + row["text"]
                words, values = o.tokens(text)
                row.update(
                    text=text,
                    words=words,
                    labels=dict(zip(values, row["labels"].values(), strict=True)),
                )
        yield row


def evaluation():
    r = random.Random(502)
    for i in range(36):
        sx, sy = r.choice([-1, 1]), r.choice([-1, 1])
        f = dict(
            index="1",
            nx=str(r.randint(2, 3)),
            ny=str(r.randint(2, 3)),
            px=f"{sx * r.randint(26, 34)} mm",
            py=f"{sy * r.randint(26, 34) / 10} cm",
            x=f"{-sx * 31.5} mm",
            y=f"{-sy * 28.5} mm",
            length=f"{r.randint(11, 18)} mm",
            width="0.25 in",
            size=f"{r.randint(1, 4)} mm",
        )
        yield [
            frame(r, "rectangle", f, True),
            frame(r, ["line_x", "line_y", "grid"][i % 3], f, True),
            frame(r, ["fillet", "chamfer"][i % 2], f, True, o.EDGES[1 + (i // 3) % 3]),
        ]
