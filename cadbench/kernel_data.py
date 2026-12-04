"""Construct and verify paired BREP references using direct Open CASCADE primitives."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
from zipfile import ZipFile, ZIP_DEFLATED

from .fixtures import write_json, write_rows
from .hybrid_data import worker


def synthetic(count=192):
    rng = random.Random(437)
    for i in range(count):
        p = dict(
            width=120 + i / 10,
            depth=rng.randint(82, 115),
            thickness=rng.randint(14, 24),
            diameter=rng.randint(4, 8),
        )
        if i % 2 == 0:
            j = i // 2
            k = dict(
                x_from=["left", "right", "center"][j % 3],
                y_from=["top", "bottom", "center"][j // 3 % 3],
                mirror=["none", "x", "y", "both"][j // 9 % 4],
            )
            p.update(x=rng.randint(14, 26), y=rng.randint(12, 23))
            edit = ["width", "depth", "diameter", "x", "y"][j % 5]
            r = dict(parameters=p, pattern=k)
        else:
            j = i // 2
            p.update(
                mouth=p["diameter"] + rng.randint(4, 10),
                x=rng.randint(24, 34),
                y=rng.randint(18, 25),
            )
            holes = []
            for n, (x, y) in enumerate(
                [("x", "y"), ("-x", "y"), ("x", "-y"), ("-x", "-y"), (0, 0)][: 1 + j % 5]
            ):
                kind = (j // 5 + n) % 3
                h = dict(
                    x=x,
                    y=y,
                    diameter="diameter",
                    mouth="mouth",
                    kind="counterbore" if kind == 0 else "countersink",
                )
                if kind != 1:
                    h["recess"] = "recess"
                    p.setdefault("recess", rng.randint(2, 6))
                holes.append(h)
            edit = ["diameter", "mouth", "x", "thickness"][j % 4]
            r = dict(parameters=p, holes=holes)
        r["edits"] = [{edit: p[edit] + 0.75}]
        yield dict(id=f"generated_{i:04}", source="synthetic", request=r)


def cutters(request, p):
    if "pattern" in request:
        k = request["pattern"]

        def anchor(axis, span, low):
            origin = k[axis + "_from"]
            if origin == "center":
                return p[axis]
            return (1 if origin == low else -1) * (p[axis] - p[span] / 2)

        x = anchor("x", "width", "left")
        y = anchor("y", "depth", "bottom")
        for a in [x, -x] if k["mirror"] in ("x", "both") else [x]:
            for b in [y, -y] if k["mirror"] in ("y", "both") else [y]:
                yield a, b, p["diameter"] / 2, None, None, None
    else:

        def coord(t):
            if t == 0:
                return 0
            return -p[t[1:]] if t.startswith("-") else p[t]

        for h in request["holes"]:
            r, R = p[h["diameter"]] / 2, p[h["mouth"]] / 2
            yield (
                coord(h["x"]),
                coord(h["y"]),
                r,
                R,
                p[h["recess"]] if "recess" in h else R - r,
                h["kind"],
            )


def direct(request, edit):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeCone
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.gp import gp_Pnt, gp_Ax2, gp_Dir

    p = request["parameters"] | edit
    w, d, t = p["width"], p["depth"], p["thickness"]
    shape = BRepPrimAPI_MakeBox(gp_Pnt(-w / 2, -d / 2, 0), w, d, t).Shape()
    volume = w * d * t
    for x, y, r, R, h, kind in cutters(request, p):
        axis = gp_Ax2(gp_Pnt(x, y, -1), gp_Dir(0, 0, 1))
        tools = [BRepPrimAPI_MakeCylinder(axis, r, t + 2).Shape()]
        volume -= math.pi * r * r * t
        if kind:
            axis = gp_Ax2(gp_Pnt(x, y, t - h), gp_Dir(0, 0, 1))
            if kind == "counterbore":
                tools.append(BRepPrimAPI_MakeCylinder(axis, R, h + 1).Shape())
                volume -= math.pi * (R * R - r * r) * h
            else:
                tools.append(BRepPrimAPI_MakeCone(axis, r, R + (R - r) / h, h + 1).Shape())
                volume -= math.pi * h * (R * R + R * r - 2 * r * r) / 3
        for tool in tools:
            cut = BRepAlgoAPI_Cut(shape, tool)
            if not cut.IsDone():
                raise ValueError("OCCT cut failed")
            shape = cut.Shape()
    if shape.IsNull() or not BRepCheck_Analyzer(shape).IsValid():
        raise ValueError("invalid OCCT result")
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    if not math.isclose(props.Mass(), volume, rel_tol=1e-8):
        raise ValueError("analytical volume mismatch")
    return shape, volume


def verify(task):
    from OCP.BRepTools import BRepTools
    from . import machining, relative
    from .design import build, compare_shapes
    from .phase1 import read_shape

    root, row = task
    req = row["request"]
    compiler = relative if "pattern" in req else machining
    graph = compiler.compile_graph(req)
    dest = root / "parts" / row["id"]
    dest.mkdir(parents=True)
    states = []
    nominal = None
    for i, edit in enumerate([{}, *req["edits"]]):
        shape, volume = direct(req, edit)
        file = dest / f"{i}.brep"
        BRepTools.Write_s(shape, str(file))
        restored = read_shape(file)
        if len(restored.Solids()) != 1:
            raise ValueError("expected one solid")
        check = compare_shapes(restored, build(graph, edit or None)[0])
        if not check["ok"]:
            raise ValueError((row["id"], check["status"], check["error"]))
        if nominal is None:
            nominal = restored
        elif compare_shapes(nominal, restored)["status"] != "fail":
            raise ValueError("ineffective or inconclusive edit")
        states.append(
            dict(
                edit=edit,
                volume_mm3=volume,
                faces=len(restored.Faces()),
                difference=check["relative_difference"],
                file=file.relative_to(root).as_posix(),
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            )
        )
    return dict(**row, states=states)


def trials(name, path):
    for i, row in enumerate(map(json.loads, path.read_text().splitlines())):
        yield dict(
            id=f"{name}_{i:04}",
            source=name,
            source_id=row["id"],
            split=row["split"],
            prompt=row["prompt"],
            request=row["request"],
        )


def run(out, items, jobs):
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(jobs, initializer=worker) as pool:
        records = list(pool.map(verify, [(out, r) for r in items]))
    if not records:
        raise ValueError("empty collection")
    write_rows(out / "records.jsonl", records)
    report = dict(
        requests=len(records),
        states=sum(len(r["states"]) for r in records),
        sources=dict(Counter(r["source"] for r in records)),
        maximum_relative_difference=max(s["difference"] for r in records for s in r["states"]),
        records_sha256=hashlib.sha256((out / "records.jsonl").read_bytes()).hexdigest(),
    )
    write_json(out / "summary.json", report)
    print(report)


def package(roots, path):
    ids = set()
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
        z.write(Path(__file__).resolve().parents[1] / "KERNEL_DATA.md", "README.md")
        for root in roots:
            raw = (root / "records.jsonl").read_bytes()
            report = json.loads((root / "summary.json").read_text())
            if hashlib.sha256(raw).hexdigest() != report["records_sha256"]:
                raise ValueError("changed records")
            z.write(root / "summary.json", root.name + "/summary.json")
            z.write(root / "records.jsonl", root.name + "/records.jsonl")
            for row in map(json.loads, raw.splitlines()):
                if row["id"] in ids:
                    raise ValueError("duplicate ID")
                ids.add(row["id"])
                for s in row["states"]:
                    data = (root / s["file"]).read_bytes()
                    if hashlib.sha256(data).hexdigest() != s["sha256"]:
                        raise ValueError("changed geometry")
                    z.writestr(root.name + "/" + s["file"], data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", choices=["synthetic", "relative", "relative-plus", "seat", "package"])
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, choices=range(1, 13), default=3)
    p.add_argument("--roots", nargs="+", type=Path)
    a = p.parse_args()
    if a.source == "package":
        if not a.roots:
            p.error("provide --roots")
        package(a.roots, a.output)
    else:
        run(
            a.output,
            synthetic()
            if a.source == "synthetic"
            else trials(
                a.source,
                Path("results")
                / a.source
                / ("fresh.jsonl" if a.source == "relative-plus" else "trials.jsonl"),
            ),
            a.jobs,
        )
