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
ORIGINAL = {
    "frame": "train",
    "flange": "train",
    "bridge": "train",
    "recess": "validation",
    "rail": "test",
}
SPLIT = {
    **ORIGINAL,
    "rounded": "train",
    "sector": "train",
    "arch": "train",
    "pedestal": "validation",
    "tray": "test",
}
BODY = {
    "rounded": """plate = cq.Workplane("XY").box(w, d, h).edges("|Z").fillet(m)
result = plate.faces(">Z").workplane().rarray(w/2, d/2, 2, 2).hole(m)""",
    "sector": """section = cq.Workplane("XZ").moveTo(w/2-m,0).lineTo(w/2,0)
section = section.lineTo(w/2,h).lineTo(w/2-m,h).close()
result = section.revolve(90)""",
    "arch": """profile = cq.Workplane("XY").lineTo(w,0).lineTo(w,d)
profile = profile.threePointArc((w/2,d+w/2),(0,d)).close()
stock = profile.extrude(h)
tool = cq.Workplane("XY").circle(m).extrude(h+2).translate((w/2,d,-1))
result = stock.cut(tool)""",
    "pedestal": """result = (cq.Workplane("XY").circle(w/2).workplane(offset=h).circle(w/4)
          .workplane(offset=h/2).circle(m).loft(ruled=True))""",
    "tray": """result = cq.Workplane("XY").box(w, d, h).faces(">Z").shell(-m)""",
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
    if kind == "sector":
        return f"Make a quarter annulus in the first XY quadrant, centered on the origin. Use outer diameter {w} mm and radial thickness {m} mm. Extrude from z=0 to {h} mm."
    if kind == "arch":
        return f"In XY draw a rectangle from (0,0) to ({w},{p['d']}) mm. Replace its upper edge by an outward semicircle with that edge as diameter. Extrude from z=0 to {h} mm. Cut a vertical through hole of radius {m} mm at the semicircle center."
    if kind == "pedestal":
        return f"Loft a solid through three circles centered on the Z axis in horizontal planes. Start with diameter {w} mm at z=0. At z={h} mm use half that diameter. At 1.5 times that height use radius {m} mm. Use straight generators between consecutive sections and cap both ends."
    base = f"Start with an origin-centered {w} × {p['d']} × {h} mm box along X, Y and Z. "
    return (
        base
        + {
            "rounded": f"Fillet the four vertical edges to radius {m} mm. Drill four vertical through holes of diameter {m} mm, one at each combination of X = ±width/4 and Y = ±depth/4.",
            "tray": f"Remove the top face and shell inward. Leave a {m} mm floor, {m} mm walls and square corners.",
            "frame": f"Cut a centered rectangular opening through Z, leaving {m} mm walls.",
            "bridge": f"Cut a centered passage along Y, open at the bottom. Leave two {m} mm side walls and a {m} mm roof.",
            "recess": f"Cut a centered vertical through hole of radius {m} mm. Counterbore from the top to one third of the height at twice that radius.",
            "rail": f"Cut a centered channel along X, open at the top. Leave {m} mm side walls and a {m} mm floor.",
        }[kind]
    )


def program(kind, p):
    dims = "".join(f"{k} = {v}\n" for k, v in sorted(p.items()))
    return "import cadquery as cq\n" + dims + BODY[kind] + "\n"


def samples(n, seed, *, original=False):
    if not 1 <= n <= 500:
        raise ValueError("choose 1 to 500 per family")
    rng = random.Random(seed)
    for kind in ORIGINAL if original else SPLIT:
        seen = set()
        while len(seen) < n:
            p = dict(w=rng.randrange(38, 120, 2), h=rng.randrange(12, 35), m=rng.randrange(3, 7))
            if kind not in ("flange", "sector", "pedestal"):
                p["d"] = rng.randrange(32, 71)
            # Equal slopes collapse the two intended conical faces into one.
            # The diameter edit is odd, so it cannot equal eight times m.
            if kind == "pedestal" and p["w"] in (8 * p["m"], 8 * (p["m"] + 0.5)):
                p["w"] += 2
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
    if kind == "sector":
        # Clip a complete hollow cylinder to the positive XY quadrant.
        shape = (
            cyl(w / 2, 0, h).cut(cyl(w / 2 - m, -1, h + 2)).intersect(box(0, 0, -1, w, w, h + 2))
        )
        volume = math.pi * m * (w - m) * h / 4
    elif kind == "pedestal":
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone

        def cone(a, b, z, t):
            return cq.Shape.cast(
                BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1)), a, b, t).Shape()
            )

        a, b = w / 2, w / 4
        shape = cone(a, b, 0, h).fuse(cone(b, m, h, h / 2))
        volume = math.pi * h / 3 * (a * a + a * b + b * b + (b * b + b * m + m * m) / 2)
    elif kind == "flange":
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
        if kind == "arch":
            cap = cyl(w / 2, 0, h).intersect(box(-w, 0, -1, 2 * w, w, h + 2))
            shape = (
                box(-w / 2, -d, 0, w, d, h)
                .fuse(cap)
                .cut(cyl(m, -1, h + 2))
                .clean()
                .translate((w / 2, d, 0))
            )
            volume = h * (w * d + math.pi * (w * w / 8 - m * m))
        elif kind == "rounded":
            # Assemble strips and corner cylinders, then subtract four separate tools.
            shape = box(-w / 2 + m, -d / 2, -h / 2, w - 2 * m, d, h).fuse(
                box(-w / 2, -d / 2 + m, -h / 2, w, d - 2 * m, h)
            )
            for sx in (-1, 1):
                for sy in (-1, 1):
                    shape = shape.fuse(
                        cyl(m, -h / 2, h).translate((sx * (w / 2 - m), sy * (d / 2 - m), 0))
                    )
                    shape = shape.cut(cyl(m / 2, -h, 2 * h).translate((sx * w / 4, sy * d / 4, 0)))
            shape = shape.clean()
            volume = (w * d - (4 - math.pi) * m * m - math.pi * m * m) * h
        elif kind == "tray":
            shape = stock.cut(box(m - w / 2, m - d / 2, m - h / 2, w - 2 * m, d - 2 * m, h))
            volume = w * d * h - (w - 2 * m) * (d - 2 * m) * (h - m)
        elif kind == "frame":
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


def generate(root, n, seed, jobs, *, original=False):
    from .design import compare_shapes
    from .import_cq import extract
    from .design import build

    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    specs = []
    examples = list(samples(n, seed, original=original))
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
            reference = read_shape(root / f"{i}-{j}.brep")
            check = compare_shapes(reference, solid)
            if not check["ok"]:
                raise ValueError("target text differs from reference")
            # Also exercise CadQuery itself. Only the in-memory project templates
            # with internally sampled numbers reach this point. Never load code
            # from a corpus, package, model completion or writable output file.
            namespace = {}
            exec(code, namespace)
            values = namespace["result"].vals()
            if len(values) != 1 or not compare_shapes(reference, values[0])["ok"]:
                raise ValueError("native CadQuery execution differs from reference")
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
            cadquery_execution_checks=len(rows),
            reconstruction_checks=checks,
            reimport_checks=replay["comparisons_passed"],
            split_by_family=ORIGINAL if original else SPLIT,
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
    p.add_argument("--original", action="store_true", help="reproduce the first five-family pilot")
    a = p.parse_args()
    generate(a.output, a.per_family, a.seed, a.jobs, original=a.original)


if __name__ == "__main__":
    main()
