"""Measure a rectangular solid with a centered round blind pocket."""

import tempfile
from math import pi
from pathlib import Path

from ..spec import require


def check(values):
    import cadquery as cq

    x, y, z, d, t = map(
        float,
        (values[k] for k in ("length", "width", "thickness", "diameter", "depth")),
    )
    body = (
        cq.Workplane("XY")
        .box(x, y, z, centered=(True, True, False))
        .faces(">Z")
        .workplane()
        .circle(d / 2)
        .cutBlind(-t)
        .val()
    )

    def inspect(b):
        require(len(b.Solids()) == 1 and b.isValid() and len(b.Faces()) == 8)
        bb = b.BoundingBox()
        require(
            max(
                abs(a - c)
                for a, c in zip(
                    [bb.xmin, bb.xmax, bb.ymin, bb.ymax, bb.zmin, bb.zmax],
                    [-x / 2, x / 2, -y / 2, y / 2, 0, z],
                    strict=True,
                )
            )
            < 1e-6
        )
        rims = [e for e in b.Edges() if e.geomType() == "CIRCLE"]
        require(len(rims) == 2 and all(abs(e.Length() - pi * d) < 1e-6 for e in rims))
        require(all((e.arcCenter().x ** 2 + e.arcCenter().y ** 2) < 1e-12 for e in rims))
        require(
            all(
                abs(a - c) < 1e-6
                for a, c in zip(sorted(e.arcCenter().z for e in rims), [z - t, z], strict=True)
            )
        )
        error = abs(b.Volume() / (x * y * z - pi * d * d * t / 4) - 1)
        require(error < 1e-7)
        return dict(solids=1, volume_error=error, remaining_mm=z - t)

    direct = inspect(body)
    with tempfile.TemporaryDirectory() as work:
        s = Path(work) / "piece.step"
        body.exportStep(str(s))
        (b,) = cq.importers.importStep(str(s)).vals()
        return dict(direct=direct, step=inspect(b))
