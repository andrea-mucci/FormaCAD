"""Generate controlled importer fixtures and independent OCCT reference solids."""

import argparse
import json
from pathlib import Path
import subprocess

from .fixtures import generate, write_rows, write_json
from .geometry import build, validate
from .phase1 import ROOT, run, read_shape


def program(row):
    kind = row["kind"]
    fields = dict(block="wdt", plate="wdtmh", tray="wdtm", washer="wth", tube="wth")[kind]
    lines = ["import cadquery as cq"] + [f"{k} = {row[k]}" for k in fields]
    box = 'cq.Workplane("XY").box(w, d, t)'
    if kind == "plate":
        pts = ", ".join(f"({x}(w/2-m), {y}(d/2-m))" for x in ("", "-") for y in ("", "-"))
        expr = box + f'.faces(">Z").workplane().pushPoints([{pts}]).hole(h)'
    elif kind == "tray":
        lines += ['tool = cq.Workplane("XY").box(w-2*m,d-2*m,t-m+1).translate((0,0,(m+1)/2))']
        expr = box + ".cut(tool)"
    elif kind == "block":
        expr = box
    else:
        expr = 'cq.Workplane("XY").circle(w/2).circle(h/2).extrude(t).translate((0,0,-t/2))'
    return "\n".join(lines + ["result = " + expr, ""])


def variants(row):
    widths = [80, 90] if row["id"] == "plate-000000" else [row["w"] + 10]
    for w in widths:
        patch = {"w": w}
        if row["kind"] in ("washer", "tube"):
            patch["d"] = w
        yield row | patch


def prepare(root, count):
    root.mkdir(parents=True, exist_ok=False)
    src = root / "sources"
    src.mkdir()
    rows = list(generate(count))
    write_rows(root / "fixtures.jsonl", rows)
    write_rows(root / "native-input.jsonl", rows[::2])
    with (root / "generation.log").open("wb") as f:
        subprocess.run(
            [
                ROOT / "scripts/freecad-python",
                ROOT / "cadbench/freecad_worker.py",
                root / "native-input.jsonl",
                root / "native-records.jsonl",
                src,
            ],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    native = [json.loads(s) for s in (root / "native-records.jsonl").read_text().splitlines()]
    if len(native) != len(rows[::2]) or not all(r["ok"] for r in native):
        raise ValueError("native fixture generation failed")
    specs = []
    for i, row in enumerate(rows):
        name = row["id"]
        cq_input = i % 2 == 1
        source = src / (name + (".py" if cq_input else ".FCStd"))
        if cq_input:
            source.write_text(program(row))

        def oracle(case, suffix):
            path = src / (name + suffix + ".step")
            solid = build(case, "occt")
            if not validate(case, solid)["ok"]:
                raise ValueError("invalid reference")
            solid.exportStep(str(path))
            return str(path.relative_to(root))

        edits = [
            {"set": {"w" if cq_input else "SpanX": v["w"]}, "reference": oracle(v, f"-edit-{j}")}
            for j, v in enumerate(variants(row))
        ]
        specs.append(
            dict(
                source=str(source.relative_to(root)),
                family=row["kind"],
                revision="seed-17",
                reference=oracle(row, "-occt"),
                edits=edits,
            )
        )
    write_rows(root / "manifest.jsonl", specs)
    return rows, specs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=2)
    p.add_argument(
        "--partdesign", action="store_true", help="rebuild as native constrained sketches"
    )
    a = p.parse_args()
    root = a.output.resolve()
    rows, specs = prepare(root, a.count)
    if a.partdesign:
        for spec in specs:
            spec["partdesign"] = True
        write_rows(root / "manifest.jsonl", specs)
    report = run(specs, root, root / "converted", a.jobs)
    sketches = []
    checks = []
    for i, row in enumerate(rows):
        out = root / "converted" / f"{i:05d}"
        record = json.loads((out / "record.json").read_text())
        if record["grade"] != "A":
            checks.append(dict(id=row["id"], ok=False, error=record.get("error", "grade below A")))
            continue
        sketches.extend(json.loads((out / "native/native.json").read_text())["sketches"])
        for j, case in enumerate([row, *variants(row)]):
            file = "part.step" if not j else f"edit-{j - 1}.step"
            result = validate(case, read_shape(out / "native" / file))
            checks.append(dict(id=row["id"], file=file, **result))
    write_rows(root / "analytical.jsonl", checks)
    report.update(
        backend="PartDesign" if a.partdesign else "Part",
        sketches=len(sketches),
        fully_constrained=sum(sk["fully_constrained"] for sk in sketches),
        constraints=sum(sk["constraints"] for sk in sketches),
        analytical_checks=len(checks),
        analytical_passed=sum(c["ok"] for c in checks),
        scope="Seed 17 synthetic fixtures. Width edits only. No external conversion yield or training approval.",
    )
    write_json(root / "pilot.json", report)
    return int(not all(c["ok"] for c in checks))


if __name__ == "__main__":
    raise SystemExit(main())
