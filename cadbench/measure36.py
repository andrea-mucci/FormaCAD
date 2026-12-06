"""Cross-check curved STEP area and volume without approving a reconstruction."""

import argparse
import json
import os
from pathlib import Path
import sys

from . import sandbox34, tools34


def measure(shape):
    import numpy as np
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    if not shape.isValid() or len(shape.Solids()) != 1:
        raise ValueError("Expected one valid solid")
    solid = shape.Solids()[0]
    if len(shape.Faces()) != len(solid.Faces()):
        raise ValueError("Unexpected additional faces")
    default = dict(volume=solid.Volume(), area=solid.Area())
    adaptive = []
    for eps in (1e-3, 1e-4):
        vol, area = GProp_GProps(), GProp_GProps()
        ev = BRepGProp.VolumeProperties_s(solid.wrapped, vol, eps, True, False)
        ea = BRepGProp.SurfaceProperties_s(solid.wrapped, area, eps, False)
        adaptive.append(
            dict(
                tolerance=eps,
                volume=vol.Mass(),
                area=area.Mass(),
                volume_error_estimate=ev,
                area_error_estimate=ea,
            )
        )
    vertices, faces = solid.tessellate(0.002, 0.08)
    xyz = np.array([v.toTuple() for v in vertices])
    a, b, c = (xyz - xyz.mean(axis=0))[np.asarray(faces)].transpose(1, 0, 2)
    mesh = dict(
        volume=float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6),
        area=float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2),
    )
    for m in [default, *adaptive, mesh]:
        if any(not np.isfinite(m[k]) or m[k] <= 0 for k in ("volume", "area")):
            raise ValueError("Invalid area or volume")
    spread = {
        k: max(abs(m[k] / adaptive[-1][k] - 1) for m in [default, adaptive[0], mesh])
        for k in ("area", "volume")
    }
    return dict(
        default=default,
        adaptive=adaptive,
        triangulated=mesh,
        max_relative_disagreement=spread,
        review_required=True,
    )


def inspect(source, root):
    if not source.is_file() or not 0 < source.stat().st_size <= 64 * 1024**2:
        raise ValueError("Expected a STEP file up to 64 MiB")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    work = root / "input"
    work.mkdir(mode=0o700)
    copy = work / "source.step"
    copy.write_bytes(source.read_bytes())
    code = """import json,sys,cadquery as cq
sys.path.insert(0,sys.argv[1])
from cadbench.measure36 import measure
shape=cq.importers.importStep('source.step').vals()
if len(shape)!=1: raise ValueError('Expected one STEP root')
print('MEASURE '+json.dumps(measure(shape[0]),allow_nan=False))
"""
    log = root / "worker.log"
    sandbox34.launch(
        [sys.executable, "-I", "-B", "-c", code, str(sandbox34.ROOT)],
        work,
        log,
        readonly=True,
        unified=True,
    )
    (report,) = [
        json.loads(line[8:])
        for line in log.read_text(errors="replace").splitlines()
        if line.startswith("MEASURE ")
    ]
    report["sha256"] = tools34.digest(copy)
    tools34.save(root / "measurements.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    print(inspect(args.step, args.output)["max_relative_disagreement"])


if __name__ == "__main__":
    main()
