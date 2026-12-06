"""Public end-to-end check on generated layouts with known, explicit edit intent."""

import argparse
import json
from pathlib import Path
from random import Random

from . import design, gen15, unified_geometry as cad


def cases(n=12):
    rng = Random(1523)
    for i in range(n):
        stock = dict(
            width=rng.randint(190, 220), depth=rng.randint(72, 90), thickness=rng.randint(7, 12)
        )
        positions = [-66, -23, 23, 66]
        rng.shuffle(positions)
        # A rounded opening and a square-cornered opening deliberately share
        # dimensions. Only the final coordinate and diameter are linked.
        y = rng.randint(-12, -4)
        diameter = rng.randint(5, 10)
        vertical = i % 2 == 1
        kinds = ["hole", "slot_y" if vertical else "slot_x", "rectangle", "boss"]
        names = [
            "through bore",
            "vertical slot" if vertical else "horizontal slot",
            "rectangular window",
            "raised pad",
        ]
        values = [
            dict(diameter=diameter, x=positions[0], y=y),
            dict(length=26, width=9, x=positions[1], y=15),
            dict(length=26, width=9, x=positions[2], y=-15),
            dict(diameter=diameter, x=positions[3], y=y, height=5),
        ]
        params = stock.copy()
        features = []
        links = {}

        def lines(items):
            rng.shuffle(items)
            return [f"{k} = {v}" for k, v in items]

        text = ["Make a plate", *lines([(k, f"{v} mm") for k, v in stock.items()])]
        for j, (kind, name, row) in enumerate(zip(kinds, names, values, strict=True), 1):
            feature = dict(kind=kind, mirror="none", x_from="center", y_from="center")
            fields = []
            for key, value in row.items():
                target = feature[key] = f"f{j}_{key}"
                if j == 4 and key in ("diameter", "y"):
                    links[target] = dict(source="f1_" + key, scale=1, offset=0)
                    phrase = "match the first feature" if i % 3 else "follow the round hole"
                else:
                    params[target] = value
                    phrase = f"{value} mm"
                fields.append((key, phrase))
            features.append(feature)
            text.extend(["Place a " + name, *lines(fields)])
        yield (
            "\n".join(text),
            dict(parameters=params, features=features, relations=links, edits=[]),
            [dict(f1_y=y + 4), dict(f1_diameter=diameter + 2), dict(f2_width=11)],
        )


def evaluate():
    parser = gen15.load()
    rows = []
    for prompt, target, edits in cases():
        a = parser.inspect(prompt)
        q = gen15.replay(a)
        graph = cad.compile_graph(q)
        matches = []
        for edit in [{}, *edits]:
            shape = design.build(graph, edit or None)[0]
            matches.append(bool(design.compare_shapes(cad.oracle(target, edit), shape)["ok"]))
        rows.append(
            dict(
                ready=not a["pending"], exact=q == target, shape=matches[0], edits=sum(matches[1:])
            )
        )
    return dict(
        scope="Synthetic development layouts with shared templates, shuffled dimensions and positions. No answers supplied.",
        layouts=len(rows),
        **{key: sum(r[key] for r in rows) for key in ("ready", "exact", "shape", "edits")},
        edit_trials=3 * len(rows),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    result = json.dumps(evaluate(), indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    print(result, end="")
