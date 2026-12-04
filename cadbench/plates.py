"""Separate open-surface evaluation. Never assign a solid grade to a face."""

import argparse
import ast
import json
import math
from pathlib import Path
import subprocess

from .design import expression
from .fixtures import write_json
from .import_cq import arguments, require, sequence, literal
from .phase1 import ROOT, fingerprint, read_shape


def extract(tree):
    """A zero-thickness point-list interpPlate, with optional display translation."""
    first, *body = tree.body
    require(
        isinstance(first, ast.Import)
        and len(first.names) == 1
        and first.names[0].name == "cadquery",
        "expected CadQuery import",
    )
    alias = first.names[0].asname or "cadquery"
    require(alias != "show_object", "ambiguous import")
    names = {}
    recipe = {}
    output = None
    shifted = False

    def value(n):
        if isinstance(n, ast.Name) and n.id in names:
            return names[n.id]
        if isinstance(n, (ast.List, ast.Tuple)):
            return [value(x) for x in sequence(n)]
        return expression(ast.unparse(n), {})[0]

    def point(p):
        require(
            isinstance(p, list)
            and len(p) == 3
            and all(type(x) in (int, float) and abs(x) < 1e5 for x in p),
            "expected 3D point",
        )
        return p

    for i, s in enumerate(body):
        if isinstance(s, ast.Expr):
            require(
                i == len(body) - 1 and output and ast.unparse(s.value) == f"show_object({output})",
                "unexpected plate statement",
            )
            continue
        require(
            isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name),
            "expected plate assignment",
        )
        key = s.targets[0].id
        require(key not in {alias, "show_object"} and key not in names, "ambiguous plate name")
        c = s.value
        if output:
            require(
                not shifted
                and key == output
                and isinstance(c, ast.Call)
                and ast.unparse(c.func) == output + ".translate"
                and len(c.args) == 1
                and not c.keywords,
                "expected display translation only",
            )
            recipe["shift"] = point(value(c.args[0]))
            shifted = True
        elif not isinstance(c, ast.Call):
            names[key] = value(c)
        else:
            require(
                isinstance(c.func, ast.Attribute) and c.func.attr == "interpPlate",
                "expected interpolated plate",
            )
            base = c.func.value
            require(
                isinstance(base, ast.Call)
                and ast.unparse(base.func) == alias + ".Workplane"
                and len(base.args) == 1
                and not base.keywords
                and literal(base.args[0]) == "XY",
                "expected XY base",
            )
            rim, guides, t = arguments(c, "surf_edges surf_pts thickness", 2)
            require(t is None or value(t) == 0, "only open surfaces")
            rim, guides = value(rim), value(guides)
            require(
                isinstance(rim, list)
                and 3 <= len(rim) <= 32
                and isinstance(guides, list)
                and 1 <= len(guides) <= 32,
                "expected bounded rim and guide lists",
            )
            recipe = dict(
                rim=list(map(point, rim)), guides=list(map(point, guides)), shift=[0, 0, 0]
            )
            require(len(set(map(tuple, rim))) == len(rim), "duplicate rim points")
            output = key
    require(output, "missing plate")
    return recipe


def pinned(tree):
    # Only for the exact reviewed file hash. Select the first displayed output,
    # ignoring its unused math import and its diagnostic print.
    body = []
    for stmt in tree.body[1:]:
        if isinstance(stmt, ast.Expr) and ast.unparse(stmt.value).startswith("print("):
            continue
        body.append(stmt)
        if ast.unparse(stmt) == "show_object(plate_0)":
            return extract(ast.Module(body=body, type_ignores=[]))
    raise ValueError("missing first plate")


def compare(a, b, rim, guides):
    """Match the entire nonrational support function and the oriented linear trim."""
    import cadquery as cq

    for shape in (a, b):
        require(
            shape.isValid() and len(shape.Faces()) == 1 and not shape.Solids(),
            "expected one valid open face",
        )
        face = shape.Faces()[0]
        require(len(face.Wires()) == 1 and len(face.Edges()) == len(rim), "wrong trim count")
        edges = face.Edges()
        for p, q in zip(rim, rim[1:] + rim[:1]):
            hits = [
                e
                for e in edges
                if e.geomType() == "LINE"
                and all(
                    min(math.dist(v.toTuple(), pt) for v in e.Vertices()) < 1e-6 for pt in (p, q)
                )
            ]
            require(len(hits) == 1, "missing straight rim edge")
            edges.remove(hits[0])
    fa, fb = a.Faces()[0], b.Faces()[0]
    require(fa.wrapped.Orientation() == fb.wrapped.Orientation(), "surface orientation changed")
    sa, sb = fa._geomAdaptor(), fb._geomAdaptor()
    for s in (sa, sb):
        require(not s.IsURational() and not s.IsVRational(), "expected nonrational filling")
    for axis in "UV":
        for name in [axis + "Degree", "Nb" + axis + "Poles", "Nb" + axis + "Knots"]:
            require(getattr(sa, name)() == getattr(sb, name)(), "surface basis mismatch")
        for i in range(1, getattr(sa, "Nb" + axis + "Knots")() + 1):
            for suffix in ("Knot", "Multiplicity"):
                key = axis + suffix
                require(abs(getattr(sa, key)(i) - getattr(sb, key)(i)) <= 1e-10, "knot mismatch")
    delta = max(
        sa.Pole(i, j).Distance(sb.Pole(i, j))
        for i in range(1, sa.NbUPoles() + 1)
        for j in range(1, sa.NbVPoles() + 1)
    )
    require(delta < 1e-6 and math.isclose(a.Area(), b.Area(), rel_tol=1e-8), "surface mismatch")
    residual = max(b.distance(cq.Vertex.makeVertex(*pt)) for pt in guides)
    require(residual <= 0.002, "guide fit exceeds 0.002 mm")
    return dict(
        area_mm2=b.Area(),
        poles=sa.NbUPoles() * sa.NbVPoles(),
        max_pole_error_mm=delta,
        max_guide_residual_mm=residual,
    )


def run(source, root):
    import cadquery as cq

    digest = fingerprint(source)
    entries = map(json.loads, (ROOT / "results/sources/inventory.jsonl").read_text().splitlines())
    reviewed = any(e["path"] == "Ex101_InterpPlate.py" and e["sha256"] == digest for e in entries)
    tree = ast.parse(source.read_bytes())
    recipe = pinned(tree) if reviewed else extract(tree)
    edits = [{"Guide0_X": 4}, {"Rim1_Y": 11}] if reviewed else []
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "recipe.json", dict(recipe, edits=edits))
    subprocess.run(
        [ROOT / "scripts/freecad-python", ROOT / "cadbench/plates_fc.py", root], check=True
    )
    rows = []
    for i, patch in enumerate([{}, *edits]):

        def coords(key, points):
            return [
                tuple(patch.get(f"{key}{j}_{axis}", v) for axis, v in zip("XYZ", pt))
                for j, pt in enumerate(points)
            ]

        rim = coords("Rim", recipe["rim"])
        guides = coords("Guide", recipe["guides"])
        shift = tuple(recipe["shift"])
        ref = cq.Workplane("XY").interpPlate(rim, guides, 0).translate(shift).val()

        def move(points):
            return [tuple(a + b for a, b in zip(p, shift)) for p in points]

        native = read_shape(root / f"plate-{i}.brep")
        row = compare(ref, native, move(rim), move(guides))
        row["step"] = compare(ref, read_shape(root / f"plate-{i}.step"), move(rim), move(guides))
        if i:
            require(abs(row["area_mm2"] - rows[0]["area_mm2"]) > 1e-5, "edit did not change area")
        rows.append(dict(edit=patch, **row))
    result = dict(
        source=source.name,
        sha256=digest,
        scope="First displayed open face only" if reviewed else "Single open face",
        training_approved=False,
        solid_grade=None,
        shift_mm=shift,
        records=rows,
    )
    write_json(root / "surface.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(run(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
