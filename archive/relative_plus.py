"""Broader language training for relative geometry, with the first benchmark frozen."""

from pathlib import Path
import random
from . import relative, relative_data
from .relative import ROOT, parse, FIELDS, CHOICES

WEIGHTS = ROOT / "weights/relative-plus.pt"
RESULTS = ROOT / "results/relative-plus"


def load(path=WEIGHTS):
    return relative.load(path)


MIRRORS = {
    "none": [
        "a single through hole",
        "just one drilled hole",
        "one hole only",
        "bore one opening",
        "only a single circular opening",
        "a lone through bore",
        "drill a round hole",
        "make one hole with no copies",
    ],
    "x": [
        "reflect it across the vertical centerline",
        "duplicate by reversing X only",
        "a left and right mirror pair",
        "two horizontally mirrored holes",
        "copy across the Y axis",
        "mirror across the vertical midline",
        "two holes at opposite X values",
        "add its reflection across Y",
        "a pair symmetric about the Y axis",
        "repeat with the opposite X sign",
        "mirror left to right",
        "make a second hole on the opposite side at the same Y",
    ],
    "y": [
        "reflect it across the horizontal centerline",
        "duplicate by reversing Y only",
        "a top and bottom mirror pair",
        "two vertically mirrored holes",
        "copy across the X axis",
        "mirror across the horizontal midline",
        "two holes at opposite Y values",
        "add its reflection across X",
        "a pair symmetric about the X axis",
        "repeat with the opposite Y sign",
        "mirror top to bottom",
        "make a second hole on the opposite side at the same X",
    ],
    "both": [
        "four mirrored holes",
        "reflect across horizontal and vertical centerlines",
        "four matching through holes",
        "mirror about both axes",
        "one in each corner",
        "reflect the first hole across both center lines",
        "make all four sign combinations",
        "four holes symmetric in X and Y",
        "mirror horizontally and vertically",
        "repeat in all four quadrants",
        "mirror across X and then Y",
        "a symmetric four hole pattern",
    ],
}


def variant(rng, split, i):
    pick = rng.choice
    k = {name: pick(options) for name, options in CHOICES.items()}
    p = dict(
        width=rng.randint(90, 160),
        depth=rng.randint(78, 120),
        thickness=rng.randint(6, 18),
        diameter=rng.randint(4, 10),
    )
    for axis in ("x", "y"):
        p[axis] = rng.randint(12, 26) * (pick([-1, 1]) if k[axis + "_from"] == "center" else 1)

    def phrase(field):
        n = p[field]
        value = pick([f"{n} mm", f"{n}mm", f"{n / 10:g} cm"])
        m = "{" + field + "}"
        if field in ("x", "y"):
            anchor = k[field + "_from"]
            if anchor == "center":
                axis = field.upper()
                span = "horizontal" if field == "x" else "vertical"
                words = [
                    f"center based {axis} coordinate {m}",
                    f"{axis} = {m}",
                    f"{axis} {m} relative to center",
                    f"{span} displacement of {m} from center",
                    f"{axis} offset {m}",
                    f"{m} on the {axis} axis",
                    f"{m} along {axis} from the origin",
                    f"{axis} at {m} measured from the centre",
                    f"from center set {axis} to {m}",
                    f"{m} in {axis}",
                    f"signed {axis} value {m}",
                ]
            else:
                side = pick(["edge", "side", "face", "boundary", "border", "end"])
                a = pick(
                    [
                        anchor,
                        anchor,
                        {"bottom": "lower", "top": "upper", "left": "left", "right": "right"}[
                            anchor
                        ],
                    ]
                )
                words = [
                    f"leave {m} between the {a} {side} and its center",
                    f"{m} in from the {a}",
                    f"the center is {m} from the {a} {side}",
                    f"the {a} {side} is {m} away",
                    f"{a} margin {m}",
                    f"{a} edge offset of {m}",
                    f"measure {m} inward from the {a} {side}",
                    f"keep {m} to the {a} {side}",
                    f"{m} off the {a} {side}",
                    f"distance to {a} is {m}",
                    f"{a} inset {m}",
                    f"from the {a} {side} go {m}",
                    f"set the gap from the {a} {side} to {m}",
                    f"{m} from {a}",
                    f"keep the {a} distance at {m}",
                    f"{field} measured from {a} is {m}",
                ]
        else:
            noun = pick(
                dict(
                    width=["width", "width", "width", "X span", "horizontal span"],
                    depth=["depth", "depth", "depth", "Y span", "front to back depth"],
                    thickness=[
                        "thickness",
                        "stock thickness",
                        "plate thickness",
                        "height",
                        "thickness",
                    ],
                    diameter=[
                        "diameter",
                        "through diameter",
                        "bore diameter",
                        "hole size",
                        "diameter",
                    ],
                )[field]
            )
            adj = dict(width="wide", depth="deep", thickness="thick", diameter="in diameter")[field]
            words = [
                f"{noun} {m}",
                f"{noun} of {m}",
                f"{m} {adj}",
                f"the {noun} should measure {m}",
                f"make the {noun} {m}",
                f"{noun} is {m}",
                f"use {m} for the {noun}",
                f"{noun} set to {m}",
                f"{m} {field}",
                f"{noun} equals {m}",
            ]
            if field == "diameter":
                words += [
                    f"drill {m} holes",
                    f"each hole is {m} across",
                    f"{m} diameter through",
                    f"a {m} bore",
                ]
        return pick(words), value

    clauses = []
    values = {}
    for fields in (FIELDS[:3], FIELDS[3:]):
        parts = []
        for f in fields:
            text, v = phrase(f)
            values[f] = v
            parts.append(text)
        rng.shuffle(parts)
        if fields[0] == "width":
            parts[0] = (
                pick(
                    [
                        "Plate ",
                        "Please make a rectangular blank with ",
                        "Start with stock of ",
                        "I want a plate ",
                        "Use a flat plate with ",
                        "",
                    ]
                )
                + parts[0]
            )
        else:
            parts.insert(rng.randrange(4), pick(MIRRORS[k["mirror"]]))
        clauses.append(pick([", ", " and ", ". "]).join(parts))
    rng.shuffle(clauses)
    template = ". ".join(clauses) + "."
    import re

    order = re.findall(r"\{(\w+)\}", template)
    prompt = template.format(**values)
    words, measurements = parse(prompt)
    if sorted(order) != sorted(FIELDS) or [v for _, v in measurements] != [p[f] for f in order]:
        raise ValueError("label drift")
    return dict(
        id=f"plus_{split}{i}",
        split=split,
        prompt=prompt,
        words=words,
        bindings=order,
        request=dict(
            parameters=p, pattern=k, edits=[{"width": p["width"] + 14, "depth": p["depth"] + 8}]
        ),
    )


def expanded():
    rows = list(relative_data.data())
    seen = {tuple(r["words"]) for r in rows}
    rng = random.Random(848)
    for split, count in [("train", 8000), ("validation", 600)]:
        for i in range(count):
            while True:
                r = variant(rng, split, i)
                key = tuple(r["words"])
                if key not in seen:
                    break
            seen.add(key)
            rows.append(r)
    return rows


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/relative-plus"))
    relative_data.train(p.parse_args().output, expanded())
