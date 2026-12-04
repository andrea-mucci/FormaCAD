"""Generate project-authored design and edit pairs with independent geometry checks."""

import argparse
import json
import math
from pathlib import Path
import random

from .fixtures import write_json, write_rows
from .phase1 import run, read_shape, fingerprint
from .roundtrip import verify

# Keep related variants and all their edits together. These are proposed splits,
# separate from the community and development inventories.
SPLIT = {
    "frame": "train",
    "flange": "train",
    "bridge": "train",
    "recess": "validation",
    "rail": "test",
}
BODY = {
    "frame": """outer = cq.Workplane("XY").box(w, d, h)
opening = cq.Workplane("XY").box(w-2*m, d-2*m, h+2)
result = outer.cut(opening)""",
    "flange": """foot = cq.Workplane("XY").circle(w/2).extrude(h)
neck = cq.Workplane("XY").circle(w/4).extrude(2*h)
bore = cq.Workplane("XY").circle(m).extrude(2*h+2).translate((0,0,-1))
result = foot.union(neck).cut(bore)""",
    "bridge": """stock = cq.Workplane("XY").box(w, d, h)
gap = cq.Workplane("XY").box(w-2*m, d+2, h-m+1).translate((0,0,-(m+1)/2))
result = stock.cut(gap)""",
    "recess": """stock = cq.Workplane("XY").box(w, d, h)
bore = cq.Workplane("XY").circle(m).extrude(h+2).translate((0,0,-h/2-1))
seat = cq.Workplane("XY").circle(2*m).extrude(h/3+1).translate((0,0,h/6))
result = stock.cut(bore).cut(seat)""",
    "rail": """stock = cq.Workplane("XY").box(w, d, h)
slot = cq.Workplane("XY").box(w+2, d-2*m, h-m+1).translate((0,0,(m+1)/2))
result = stock.cut(slot)""",
}


def prompt(kind, p):
    w, h, m = p["w"], p["h"], p["m"]
    if kind == "flange":
        return f"Build a coaxial flange on XY from z=0 in mm. The foot is {w} in diameter and {h} high. Add a neck of half that diameter and the same height. Cut a through bore of radius {m}."
    base = f"Start with an origin-centered {w} × {p['d']} × {h} mm box along X, Y and Z. "
    return (
        base
        + {
            "frame": f"Cut a centered rectangular opening through Z, leaving {m} mm walls.",
            "bridge": f"Cut a centered passage along Y, open at the bottom. Leave two {m} mm side walls and a {m} mm roof.",
            "recess": f"Cut a centered vertical through hole of radius {m} mm. Counterbore from the top to one third of the height at twice that radius.",
            "rail": f"Cut a centered channel along X, open at the top. Leave {m} mm side walls and a {m} mm floor.",
        }[kind]
    )


def program(kind, p):
    dims = "".join(f"{k} = {v}\n" for k, v in sorted(p.items()))
    return "import cadquery as cq\n" + dims + BODY[kind] + "\n"


def samples(n, seed):
    if not 1 <= n <= 500:
        raise ValueError("choose 1 to 500 per family")
    rng = random.Random(seed)
    for kind in SPLIT:
        seen = set()
        while len(seen) < n:
            p = dict(w=rng.randrange(38, 120, 2), h=rng.randrange(12, 35), m=rng.randrange(3, 7))
            if kind != "flange":
                p["d"] = rng.randrange(32, 71)
            if tuple(p.values()) in seen:
                continue
            seen.add(tuple(p.values()))
            yield kind, p, [{"w": p["w"] + 3}, {"m": p["m"] + 0.5}]


def oracle(kind, p):
    import cadquery as cq
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Pnt, gp_Dir, gp_Ax2

    def box(x, y, z, a, b, c):
        return cq.Shape.cast(BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), a, b, c).Shape())

    def cyl(r, z, t):
        return cq.Shape.cast(
            BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1)), r, t).Shape()
        )

    w, h, m = p["w"], p["h"], p["m"]
    if kind == "flange":
        # Stack two annuli. The program drills after joining the two cylinders.
        shape = (
            cyl(w / 2, 0, h)
            .cut(cyl(m, -1, h + 2))
            .fuse(cyl(w / 4, h, h).cut(cyl(m, h - 1, h + 2)))
            .clean()
        )
        volume = math.pi * h * (5 * w * w / 16 - 2 * m * m)
    else:
        d = p["d"]
        stock = box(-w / 2, -d / 2, -h / 2, w, d, h)
        if kind == "frame":
            shape = stock.cut(box(m - w / 2, m - d / 2, -h, w - 2 * m, d - 2 * m, 2 * h))
            volume = 2 * m * (w + d - 2 * m) * h
        elif kind == "bridge":
            roof = box(-w / 2, -d / 2, h / 2 - m, w, d, m)
            shape = roof.fuse(
                *[box(x, -d / 2, -h / 2, m, d, h - m) for x in (-w / 2, w / 2 - m)]
            ).clean()
            volume = d * m * (w + 2 * (h - m))
        elif kind == "rail":
            floor = box(-w / 2, -d / 2, -h / 2, w, d, m)
            shape = floor.fuse(
                *[box(-w / 2, y, m - h / 2, w, m, h - m) for y in (-d / 2, d / 2 - m)]
            ).clean()
            volume = w * m * (d + 2 * (h - m))
        elif kind == "recess":
            shape = stock.cut(cyl(m, -h, 2 * h).fuse(cyl(2 * m, h / 6, h)))
            volume = w * d * h - 2 * math.pi * m * m * h
        else:
            raise ValueError("unknown family")
    if (
        not shape.isValid()
        or len(shape.Solids()) != 1
        or not math.isclose(shape.Volume(), volume, rel_tol=1e-8)
    ):
        raise ValueError("analytical volume or validity mismatch")
    return shape, volume


def generate(root, n, seed, jobs):
    from .design import compare_shapes
    from .import_cq import extract
    from .design import build

    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    specs = []
    examples = list(samples(n, seed))
    for i, (kind, p, patches) in enumerate(examples):
        src = root / f"{i}.py"
        src.write_text(program(kind, p))
        refs = []
        for j, patch in enumerate([{}, *patches]):
            shape, _ = oracle(kind, p | patch)
            ref = root / f"{i}-{j}.brep"
            shape.exportBrep(str(ref))
            refs.append(dict(set=patch, reference=ref.name))
        specs.append(
            dict(source=src.name, family=kind, reference=refs[0]["reference"], edits=refs[1:])
        )
    write_rows(root / "manifest.jsonl", specs)
    result = run(specs, root, root / "converted", jobs, timeout=240)
    if result["grades"] != {"A": len(specs)}:
        raise ValueError("generation failed, inspect records")
    replay = verify(root, jobs)
    write_json(root / "roundtrip.json", replay)
    if replay["files_passed"] != 2 * len(specs) or replay["comparisons_passed"] != 6 * len(specs):
        raise ValueError("incomplete reimport")
    rows = []
    seen = set()
    checks = 0
    for i, (kind, p, patches) in enumerate(examples):
        rec = json.loads((root / f"converted/{i:05d}/record.json").read_text())
        checks += sum(c["passed"] for c in rec["checks"])
        for j, patch in enumerate([{}, *patches]):
            params = p | patch
            code = program(kind, params)
            if code in seen:
                raise ValueError("duplicate target program")
            seen.add(code)
            # Check the exact target syntax by static import, including the edited constants.
            path = root / "target.py"
            path.write_text(code)
            solid, _ = build(extract(path))
            check = compare_shapes(read_shape(root / f"{i}-{j}.brep"), solid)
            if not check["ok"]:
                raise ValueError("target text differs from reference")
            question = prompt(kind, p)
            if patch:
                key, value = next(iter(patch.items()))
                question += f"\nStarting program:\n{program(kind, p)}\nSet {key} to {value} mm and preserve the remaining relationships."
            rows.append(
                dict(
                    id=f"{kind}-{i}-{j}",
                    family=kind,
                    group=f"synthetic/{kind}",
                    split=SPLIT[kind],
                    task="edit" if patch else "design",
                    prompt=question,
                    completion=code,
                    parameters=params,
                    source="project-authored procedural template",
                    training_approved=False,
                )
            )
    data = root / "pairs.jsonl"
    write_rows(data, rows)
    write_json(
        root / "summary.json",
        dict(
            seed=seed,
            per_family=n,
            designs=len(specs),
            pairs=len(rows),
            analytical_checks=len(rows),
            target_checks=len(rows),
            reconstruction_checks=checks,
            reimport_checks=replay["comparisons_passed"],
            split_by_family=SPLIT,
            sha256=fingerprint(data),
            training_approved=False,
        ),
    )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--per-family", type=int, default=12)
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    a = p.parse_args()
    generate(a.output, a.per_family, a.seed, a.jobs)


if __name__ == "__main__":
    main()
