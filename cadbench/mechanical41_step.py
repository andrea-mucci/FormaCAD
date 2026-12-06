"""Measure registered horizontal plates with full vertical cylindrical walls in STEP."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from . import mechanical41 as m, sandbox34, tools34


def measure(shape):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from .precision40 import bounds

    m.require(
        shape.isValid() and len(shape.Solids()) == 1 and shape.Volume() > 0,
        "expected one valid solid",
    )
    box = bounds(shape)
    walls = []
    for f in shape.Faces():
        if f.geomType() == "PLANE":
            continue
        m.require(f.geomType() == "CYLINDER", "unsupported curved face")
        c = BRepAdaptor_Surface(f.wrapped)
        cylinder = c.Cylinder()
        m.require(
            abs(cylinder.Axis().Direction().Z()) > 1 - 1e-12
            and abs(c.LastUParameter() - c.FirstUParameter() - 2 * math.pi) < 1e-7,
            "expected full vertical cylinders",
        )
        point = cylinder.Location()
        normal, sample = f.normalAt(
            (c.FirstUParameter() + c.LastUParameter()) / 2,
            (c.FirstVParameter() + c.LastVParameter()) / 2,
        )
        radial = normal.x * (sample.x - point.X()) + normal.y * (sample.y - point.Y())
        m.require(abs(abs(radial) - cylinder.Radius()) < 1e-6, "inconsistent radial normal")
        z = bounds(f)[:, 2]
        walls.append(
            dict(
                outside=radial > 0,
                x=point.X(),
                y=point.Y(),
                diameter=2 * cylinder.Radius(),
                low=float(z[0]),
                high=float(z[1]),
            )
        )
    return dict(bounds=box.tolist(), walls=walls)


def read(path):
    import cadquery as cq

    shapes = cq.importers.importStep(str(path)).vals()
    m.require(len(shapes) == 1, "expected one STEP root")
    return shapes[0]


def state(shape, p):
    result = measure(shape)
    low, high = result["bounds"]
    m.require(
        max(
            abs(low[0] + p["width"] / 2),
            abs(high[0] - p["width"] / 2),
            abs(low[1] + p["depth"] / 2),
            abs(high[1] - p["depth"] / 2),
            abs(low[2]),
        )
        < 1e-5,
        "wrong plate registration",
    )
    return dict(parameters=p, walls=result["walls"])


def fit(files, parameters, tol, travel):
    data = dict(
        schema=m.SCHEMA,
        tolerance_mm=tol,
        travel_mm=travel,
        states=[state(read(path), p) for path, p in zip(files, parameters, strict=True)],
    )
    request, review = m.recover(data)
    # Unsupported planar cuts can leave identical wall readings. Compare entire solids.
    errors = []
    for path, p in zip(files, parameters, strict=True):
        match = m.geo.compare_shapes(m.geo.oracle(request, p), read(path))
        m.require(match["ok"], "unexplained geometry outside measured walls")
        errors.append(match["relative_difference"])
    review["max_relative_difference"] = max(errors)
    return dict(request=request, review=review, measurements=data)


def extract(paths, parameters, tol, travel, output):
    m.require(1 <= len(paths) == len(parameters) <= 128, "invalid series length")
    output.mkdir(mode=0o700, parents=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        filenames = []
        hashes = []
        for i, src in enumerate(paths):
            m.require(
                src.is_file() and 0 < src.stat().st_size <= 64 * 1024**2,
                "expected a bounded local STEP file",
            )
            path = folder / f"{i}.step"
            path.write_bytes(src.read_bytes())
            hashes.append(tools34.digest(path))
            filenames.append(path.name)
        tools34.save(
            folder / "series.json",
            dict(files=filenames, parameters=parameters, tol=tol, travel=travel),
        )
        code = """import json,sys
sys.path.insert(0,sys.argv[1])
from cadbench.mechanical41_step import fit
print("SERIES "+json.dumps(fit(**json.load(open("series.json"))),allow_nan=False))
"""
        log = output / "worker.log"
        sandbox34.launch(
            [sys.executable, "-I", "-B", "-c", code, str(sandbox34.ROOT)],
            folder,
            log,
            readonly=True,
            unified=True,
        )
        (result,) = [
            json.loads(line[7:])
            for line in log.read_text(errors="replace").splitlines()
            if line.startswith("SERIES ")
        ]
        m.require(hashes == [tools34.digest(p) for p in paths], "changed STEP series")
        result["review"]["inputs"] = hashes
        for k in ("measurements", "review", "request"):
            tools34.save(output / (k + ".json"), result[k])
        return result


if __name__ == "__main__":
    from .organic16 import unique

    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    data = json.loads(a.series.read_text(), object_pairs_hook=unique)
    paths = [a.series.parent / s["file"] for s in data["states"]]
    result = extract(
        paths,
        [s["parameters"] for s in data["states"]],
        data["tolerance_mm"],
        data["travel_mm"],
        a.output,
    )
    print(result["review"]["states"])
