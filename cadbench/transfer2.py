"""Compare models with seven statically imported upstream designs and two edits each."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .design import build, compare_shapes
from .phase1 import fingerprint, read_shape
from .unified_geometry import compile_graph


def hole(x=0, y=0, d=22, copies="single"):
    return f"Through hole, {copies}, center X {x} mm, center Y {y} mm, diameter {d} mm."


def cases():
    # Each edit names the original driver, replacement value, zero-based prompt
    # measurement to edit on the prediction, and source-to-prompt unit factor.
    wide = [("length", v, 0, 1) for v in (100, 120)]
    small = [("size1", v, 0, 1) for v in (2.5, 3)]
    rows = [
        (
            "OpHelix_v0-21.FCStd",
            (10, 10, 10),
            "Blind round pocket, single, center X 0 mm, center Y 0 mm, diameter 6 mm, recess depth 5 mm. Set feature 1 recess to plate thickness minus 5 mm.",
            [("Cylinder_Radius", 2, 5, 2), ("Box_Height", 12, 2, 1)],
        ),
        (
            "drill_test1.FCStd",
            (5, 5, 5),
            " ".join([hole(0.75, -0.75, 3), hole(-1, 1.25, 2), hole(-1.5, -1.5, 1)]),
            [("Pad_Length", 7, 2, 1), ("Sketch_C11", 1.2, 11, 1)],
        ),
        (
            "test_holes00.fcstd",
            (100, 10, 10),
            " ".join(hole(10 * d - 50, 0, d) for d in range(1, 10)),
            [("Pad_Length", 12, 2, 1), ("Sketch_C8", 2.5, 8, 1)],
        ),
        ("Ex002_Block_With_Bored_Center_Hole.py", (80, 60, 10), hole(), wide),
        (
            "Ex003_Pillow_Block_With_Counterbored_Holes.py",
            (80, 100, 10),
            hole()
            + " Counterbore, mirror both axes, left inset 6 mm, bottom inset 6 mm, through diameter 2.4 mm, mouth diameter 4.4 mm, recess depth 2.1 mm. Round the four outside vertical edges to radius 2 mm.",
            wide,
        ),
        ("Ex012_Creating_Workplanes_on_Faces.py", (2, 3, 0.5), hole(d=0.5), small),
        (
            "Ex016_Using_Construction_Geometry.py",
            (2, 2, 0.5),
            hole(0.75, 0.75, 0.125, "mirror both axes"),
            small,
        ),
    ]
    for name, (w, d, h), text, edits in rows:
        yield dict(
            name=name,
            scope="unsupported_fillet" if name.startswith("Ex003") else "plate",
            prompt=f"Plate width {w} mm, depth {d} mm, thickness {h} mm. " + text,
            edits=[dict(source={k: v}, measurement=i, value=v * scale) for k, v, i, scale in edits],
        )


def centered(shape):
    b = shape.BoundingBox()
    return shape.translate((-(b.xmin + b.xmax) / 2, -(b.ymin + b.ymax) / 2, -b.zmin))


def references(case, source):
    """Require independent reference agreement before scoring any model."""
    from . import (
        import_fc,
        import_cq,
        compare_coverage,
        fc_references,
        cq_references,
        upstream_pilot,
    )

    fc = source.suffix.lower() == ".fcstd"
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        stored = root / "stored.brep"
        graph = import_fc.extract(source, stored) if fc else import_cq.extract(source)
        if fc:
            edits = compare_coverage.sketch_edits(source, root) or fc_references.edits(source, root)
            if [v["set"] for v in edits] != [e["source"] for e in case["edits"]]:
                raise ValueError("Reference edit differs from benchmark")
        refs = []
        for i, edit in enumerate([{}, *(e["source"] for e in case["edits"])]):
            shape = build(graph, edit or None)[0]
            if fc:
                check = read_shape(stored if i == 0 else root / edits[i - 1]["reference"])
            elif source.name.startswith("Ex003"):
                check = cq_references.reference(3, edit.get("length", 80))
            else:
                key, width, *dims = upstream_pilot.CASES[source.name]
                path = root / f"{i}.brep"
                upstream_pilot.reference(path, edit.get(key, width), *dims)
                check = read_shape(path)
            if not compare_shapes(check, shape)["ok"]:
                raise ValueError(f"Source import disagrees with reference for {source.name} {edit}")
            refs.append(centered(check))
        return refs


def score(model, case, refs):
    try:
        a = model.inspect(case["prompt"])
        graph = compile_graph(a["request"])
    except Exception as exc:
        return dict(ok=False, nominal=False, edits=0, error=str(exc))
    states = []
    for i, ref in enumerate(refs):
        try:
            patch = {}
            if i:
                e = case["edits"][i - 1]
                name = a["bindings"][e["measurement"]]["parameter"]
                patch[name] = e["value"]
            result = compare_shapes(ref, build(graph, patch or None)[0])
            states.append(
                dict(patch=patch, **{k: result[k] for k in ("ok", "relative_difference", "error")})
            )
        except Exception as exc:
            states.append(dict(ok=False, error=str(exc)))
    return dict(
        ok=all(s["ok"] for s in states),
        nominal=states[0]["ok"],
        edits=sum(s["ok"] for s in states[1:]),
        route=a.get("route", "gen1"),
        questions=len(a["questions"]),
        states=states,
    )


def report(rows):
    from .bench2 import FILES, MODELS, ROOT

    def totals(group):
        return {
            key: {
                field: sum(r["predictions"][key][field] for r in group)
                for field in ("nominal", "edits", "ok")
            }
            for key in MODELS
        }

    return dict(
        designs=len(rows),
        edits=sum(len(r["edits"]) for r in rows),
        independent_references_checked=sum(1 + len(r["edits"]) for r in rows),
        weights={f: fingerprint(ROOT / "weights" / f) for f in FILES},
        summary=totals(rows),
        plate_only=totals([r for r in rows if r["scope"] == "plate"]),
        cases=rows,
    )


def main():
    from .bench2 import load, MODELS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sources", type=Path, required=True, help="Flat directory of the seven original files"
    )
    p.add_argument("--output", type=Path, default=Path("runs/gen2/transfer.json"))
    args = p.parse_args()
    pins = json.loads(Path(__file__).with_name("transfer2_sources.json").read_text())
    rows = list(cases())
    solids = []
    for r in rows:
        name = r["name"]
        source = args.sources / name
        if fingerprint(source) != pins[name]:
            raise ValueError(f"Unexpected source revision for {name}")
        r.update(sha256=pins[name], predictions={})
        solids.append(references(r, source))
    for key in MODELS:
        model = load(key)
        for row, refs in zip(rows, solids, strict=True):
            row["predictions"][key] = score(model, row, refs)
    result = report(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["summary"])


if __name__ == "__main__":
    main()
