"""Post-fit operation trials with independently placed nominal and edited references."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import hashlib
import json
from random import Random
from . import (
    advanced14 as a,
    advanced14_train,
    gen13,
    wording7,
    unified_geometry as geometry,
    bench13,
)
from .design import build, compare_shapes
from .hybrid_native import require

# Independent descriptions and expected sizes in CAD field order. Every
# trial uses at least one edge driver, a repeat and a separate centre hole.
PARTS = [
    (
        "counterbore",
        "counterbored hole",
        [("pilot", "diameter", 5), ("mouth", "mouth", 10), ("depth", "recess", 3)],
    ),
    (
        "countersink",
        "countersunk hole",
        [("diameter", "diameter", 6), ("head diameter", "mouth", 11)],
    ),
    (
        "bored_boss",
        "drilled post",
        [
            ("outside diameter", "diameter", 16),
            ("height", "height", 5),
            ("inner diameter", "bore", 7),
        ],
    ),
    (
        "recessed_boss",
        "blind standoff",
        [
            ("dia", "diameter", 18),
            ("height", "height", 6),
            ("bore", "bore", 9),
            ("depth", "recess", 4),
        ],
    ),
    ("slot_x", "horizontal slot", [("length", "length", 22), ("width", "width", 7)]),
    ("slot_y", "slot along y", [("length", "length", 19), ("width", "width", 6)]),
    ("hole", "through hole", [("dia", "diameter", 8)]),
    ("pocket", "round pocket", [("diameter", "diameter", 13), ("recess", "recess", 3)]),
    ("boss", "solid post", [("diameter", "diameter", 15), ("height", "height", 5)]),
    ("rectangle", "rectangular window", [("length", "length", 20), ("width", "width", 11)]),
]


def cases():
    r = Random(14461)
    for i, (kind, noun, sizes) in enumerate(PARTS):
        for grid in (False, True):
            width, depth = 160 + 2 * i, 104 + 2 * i
            # Start at (-52,-30) from either the left/bottom or right/top.
            ex, ey = ("right", "top") if grid else ("left", "bottom")
            dx = width // 2 + (52 if grid else -52)
            dy = depth // 2 + (30 if grid else -30)
            start = f"Plate {width} x {depth} x 12 mm. "
            fields = [
                (f"from the {ex} edge", ex, dx),
                (f"from the {ey} edge", ey, dy),
                *sizes,
                ("columns", "count_x", 3),
                ("column spacing", "pitch_x", 52),
            ]
            if grid:
                fields.extend([("rows", "count_y", 2), ("row spacing", "pitch_y", 60)])
            entries = [
                (noun, kind),
                *(
                    (f"{v} {word}" if key.startswith("count") else f"{word} {v} mm", key)
                    for word, key, v in fields
                ),
            ]
            end = ". Hole, diameter 6 mm, x 0, y 0."

            def row(suite, phrases):
                return dict(
                    suite=suite,
                    pair=f"{kind}-{int(grid)}",
                    text=start + ", ".join(t for t, _ in phrases) + end,
                    labels=[[k for _, k in phrases], ["hole", "diameter", "x", "y"]],
                    kind=kind,
                    width=width,
                    depth=depth,
                    grid=grid,
                    sizes=[v for _, _, v in sizes],
                    edit={
                        "width": width + 4,
                        "depth": depth + 4,
                        "f1_pitch_x": 49,
                        "f1_" + sizes[0][1]: sizes[0][2] + 1,
                        **({"f1_pitch_y": 59} if grid else {}),
                    },
                )

            base = row("ordered", entries)
            yield base
            # Neither these "the ... of ... cm" frames nor any multi-operation
            # document was used for training. The vocabulary is shared.
            shuffled = [("make the " + noun, kind)]
            for word, key, v in fields:
                phrase = f"the {word} of {v / 10:g} cm"
                if key in (ex, ey):
                    phrase = f"{v / 10:g} cm from {key} edge"
                if key.startswith("count"):
                    phrase = f"the {word} of {v}"
                shuffled.append((phrase, key))
            r.shuffle(shuffled)
            yield row("reordered", shuffled)
            before, after = [
                ("column spacing 52 mm", "column spacing 1 mm"),
                ("3 columns", "3 mm columns"),
                ("column spacing 52 mm", "column spacing 52 mm, x spacing 49"),
                ("3 columns, ", ""),
                ("diameter 6 mm", "diameter 6 mm, round all edges"),
            ][(2 * i + int(grid)) % 5]
            require(before in base["text"], "Missing corruption site")
            yield dict(
                suite="controls",
                pair=base["pair"],
                text=base["text"].replace(before, after),
                change=[before, after],
            )
            if grid:
                # Deliberately outside the delimited language. Same target.
                prose = (
                    f"Put a {noun} {dx} mm from the right and {dy} mm from the top, with "
                    + ", ".join(f"{word} {v} mm" for word, _, v in sizes)
                    + ". Make three columns spaced 52 mm apart and two rows spaced 60 mm apart. Drill a 6 mm hole at the centre."
                )
                yield base | dict(suite="prose", text=start + prose)


def reference(row, edited):
    # Flat, unlinked layout. Enlarging stock moves the right/top origin
    # outwards by 2 mm and the left/bottom origin outwards by -2 mm.
    grid = row["grid"]
    delta = (2 if grid else -2) if edited else 0
    sizes = list(row["sizes"])
    sizes[0] += int(edited)
    layout = [
        (
            row["kind"],
            -52 + delta + i * (49 if edited else 52),
            -30 + delta + j * (59 if edited else 60),
            *sizes,
        )
        for j in range(2 if grid else 1)
        for i in range(3)
    ]
    q = wording7.reference([*layout, ("hole", 0, 0, 6)])
    q["parameters"].update(
        width=row["width"] + 4 * edited, depth=row["depth"] + 4 * edited, thickness=12
    )
    return geometry.oracle(q, {})


@cache
def previous():
    return gen13.load()


def score(row, version, refs, *, parser=None):
    valid = row["suite"] != "controls"
    try:
        if parser is not None:
            item = parser.inspect(row["text"])
        else:
            item = previous().inspect(row["text"]) if version == "gen13" else a.predict(row["text"])
    except ValueError as exc:
        return dict(passed=not valid, outcome="refused", reason=str(exc)[:220])
    if item.get("clarification"):
        return dict(passed=not valid, outcome="asked")
    result = dict(route=item["route"], passed=False, outcome="wrong_direct")
    if not valid:
        return result
    q = item["request"]
    if item["route"] == "advanced14":
        labels = [op["labels"] for op in item["trace"]["operations"]]
        result.update(labels=labels, assigned=labels == row["labels"])
        require(a.replay(item) == q, "Prediction did not replay")
    try:
        graph = geometry.compile_graph(q)
        result["nominal"] = compare_shapes(refs[0], build(graph)[0])["ok"]
        result["edited"] = compare_shapes(refs[1], build(graph, row["edit"])[0])["ok"]
    except (ValueError, KeyError, RuntimeError) as exc:
        result["reason"] = str(exc)[:220]
    if result.get("assigned", True) and result.get("nominal") and result.get("edited"):
        result.update(passed=True, outcome="verified")
    return result


def evaluate(batch):
    refs = [reference(batch[0], edited) for edited in (False, True)]
    return [row | {v: score(row, v, refs) for v in ("gen13", "advanced14")} for row in batch]


def run(jobs):
    train = {s for s, _ in advanced14_train.training()}
    pairs = {}
    overlap = 0
    for row in cases():
        pairs.setdefault(row["pair"], []).append(row)
        overlap += int(a.draft13.clauses(row["text"])[1] in train)
    with ProcessPoolExecutor(jobs, initializer=bench13.base.b.worker) as pool:
        rows = [r for batch in pool.map(evaluate, pairs.values()) for r in batch]
    totals = {}
    for suite in sorted({r["suite"] for r in rows}):
        group = [r for r in rows if r["suite"] == suite]
        totals[suite] = dict(n=len(group))
        for v in ("gen13", "advanced14"):
            totals[suite][v] = dict(
                passed=sum(r[v]["passed"] for r in group),
                **{
                    k: sum(r[v]["outcome"] == k for r in group)
                    for k in ("verified", "wrong_direct", "refused", "asked")
                },
            )
    return dict(
        weights=hashlib.sha256(a.WEIGHTS.read_bytes()).hexdigest(),
        training=advanced14_train.COUNT,
        overlap=overlap,
        scope="Synthetic trials on 20 layouts. Overlap counts exact first operation strings in training. Gen-13 uses the full parser. Advanced14 uses only the new operation reader. Verification requires nominal and edited geometry with the named edit drivers. Advanced14 must also recover the gold phrase labels.",
        totals=totals,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    print(json.dumps(run(p.parse_args().jobs), indent=2, allow_nan=False))
