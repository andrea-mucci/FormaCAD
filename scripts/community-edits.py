"""Probe generated Grade B controls. Run only on trusted local corpus outputs."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


def native(folder, dest, key, value):
    import FreeCAD as App
    import Part  # noqa: F401
    import Sketcher  # noqa: F401
    import PartDesign  # noqa: F401

    info = read(folder / "native/native.json")
    doc = App.openDocument(str(folder / "native/part.FCStd"))
    try:
        name, prop = info["parameters"][key].split(".")
        control = doc.getObject(name)
        setattr(control, prop, value)
        doc.recompute()
        if not math.isclose(float(getattr(control, prop)), value, abs_tol=1e-8):
            raise ValueError("control did not retain requested value")
        invalid = [o.Name for o in doc.Objects if not o.isValid()]
        if invalid:
            raise ValueError("invalid edited objects: " + ", ".join(invalid))
        shape = doc.getObject(info["final"]).Shape
        if not shape.isValid() or len(shape.Solids) != 1:
            raise ValueError("invalid edited solid")
        shape.exportBrep(str(dest))
    finally:
        App.closeDocument(doc.Name)


def driver(params):
    # Prefer a positive depth. Use a radius or profile scale only if necessary.
    def rank(k):
        s = k.lower()
        if s.endswith(("length", "depth")):
            return 0
        if s in ("h", "height", "t", "spanx"):
            return 1
        if s.endswith(("radius", "scale")):
            return 2
        return 3

    return min(
        (
            k
            for k, v in params.items()
            if v > 0 and not k.lower().endswith(("shift", "angle", "degrees"))
        ),
        key=lambda k: (rank(k), k),
    )


def check(folder, out, key, value, index, graph, nominal):
    from cadbench.design import build, compare_shapes
    from cadbench.phase1 import read_shape

    actual = out / f"{index}.brep"
    with (out / "native.log").open("ab") as log:
        proc = subprocess.run(
            [
                ROOT / "scripts/freecad-python",
                Path(__file__).resolve(),
                "--native",
                folder,
                actual,
                key,
                str(value),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=180,
            check=False,
        )
    if proc.returncode:
        error = (out / "native.log").read_text(errors="replace").strip().splitlines()
        raise ValueError(error[-1] if error else "native worker failed")
    shape = read_shape(actual)
    changed = compare_shapes(nominal, shape)
    if changed["status"] != "fail":
        raise ValueError("no conclusive geometry change")
    edited, _ = build(graph, {key: value})
    comparison = compare_shapes(edited, shape)
    if not comparison["ok"]:
        raise ValueError(comparison["error"])
    detail = dict(native_vs_program=comparison["relative_difference"])
    if key == "Length" and graph["nodes"][-1]["op"] in ("extrude", "cylinder"):
        # Independently rebuild from the bottom cap of the stored source solid.
        import cadquery as cq

        box = nominal.BoundingBox()
        if abs(box.zmin) < 1e-5 and abs(box.zmax - graph["parameters"][key]) < 1e-5:
            (face,) = [
                f
                for f in nominal.Faces()
                if f.geomType() == "PLANE"
                and abs(f.Center().z) < 1e-7
                and abs(f.normalAt().z) > 0.999999
            ]
            ref = cq.Solid.extrudeLinear(face.outerWire(), face.innerWires(), (0, 0, value))
            cap = compare_shapes(ref, shape)
            if not cap["ok"]:
                raise ValueError("saved cap extrusion mismatch")
            detail["stored_cap_vs_native"] = cap["relative_difference"]
    return detail


def probe(task):
    root, out, i, row = task
    sys.path.insert(0, str(ROOT))
    from cadbench import import_cq
    from cadbench.phase1 import fingerprint, read_shape

    folder = root / "converted" / f"{i:05d}"
    for e, name in zip(row["exports"], ["part.py", "native/part.FCStd"], strict=True):
        if fingerprint(folder / name) != e["sha256"]:
            raise ValueError("changed export")
    dest = out / f"{i:05d}"
    dest.mkdir()
    r = dict(path=row["path"], sha256=row["sha256"], trials=[], training_approved=False)
    graph = import_cq.extract(folder / "part.py")
    nominal = read_shape(folder / "stored.brep")
    try:
        key = driver(graph["parameters"])
    except ValueError:
        r["reason"] = "no positive candidate"
        return r
    for j, factor in enumerate((0.95, 1.05)):
        value = graph["parameters"][key] * factor
        trial = dict(set={key: value}, passed=False)
        r["trials"].append(trial)
        try:
            trial.update(check(folder, dest, key, value, j, graph, nominal), passed=True)
        except (
            ValueError,
            RuntimeError,
            subprocess.SubprocessError,
            KeyError,
            IndexError,
            TypeError,
        ) as exc:
            trial["reason"] = (
                type(exc).__name__
                if isinstance(exc, subprocess.SubprocessError)
                else str(exc)[:160]
            )
    print(i, [t["passed"] for t in r["trials"]], flush=True)
    return r


def run(root, out, jobs=1):
    from concurrent.futures import ProcessPoolExecutor

    sys.path.insert(0, str(ROOT))
    from cadbench.fixtures import write_json

    out.mkdir(parents=True, exist_ok=False)
    tasks = [
        (root, out, i, row)
        for i, row in enumerate(read(root / "report.json")["records"])
        if row["grade"] == "B" and row.get("both_exports_verified")
    ]
    if jobs == 1:
        rows = list(map(probe, tasks))
    else:
        with ProcessPoolExecutor(jobs) as pool:
            rows = list(pool.map(probe, tasks))
    trials = [t for r in rows for t in r["trials"]]
    write_json(
        out / "report.json",
        dict(
            scope="Synthetic edits to generated Grade B models, starting each trial from nominal. Compare reopened native changes with the reimported generated program. Saved cap checks are additional geometric references. No original solver edit or upgrade.",
            records=rows,
            attempts=len(trials),
            passed=sum(t["passed"] for t in trials),
            cap_checks=sum("stored_cap_vs_native" in t for t in trials),
            both_passed=sum(
                len(r["trials"]) == 2 and all(t["passed"] for t in r["trials"]) for r in rows
            ),
        ),
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--native"]:
        native(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], float(sys.argv[5]))
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("run", type=Path)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
        a = p.parse_args()
        run(a.run.resolve(), a.output.resolve(), a.jobs)
