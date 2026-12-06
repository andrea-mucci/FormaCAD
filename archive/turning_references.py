"""Independent edit targets for the pinned analytic profile snapshots.

Use transformations of the stored Body, without reading the translated sketch.
The local sweep control follows positive Z, regardless of full-turn source direction.
"""

import hashlib
import json
import math
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from .phase1 import ROOT, read_shape

NAMES = {
    "test-path-tool-bit-shape-00",
    "ballend",
    "bullnose",
    "chamfer",
    "dovetail",
    "drill",
    "endmill",
    "probe",
    "radius",
    "reamer",
    "slittingsaw",
    "tap",
    "taperedballnose",
    "thread-mill",
    "v-bit",
}


def edits(source: Path, root: Path):
    source = Path(source)
    name = source.stem
    if name not in NAMES | {"test_profile"}:
        return []
    import cadquery as cq

    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    inventory = ROOT / "results/sources/inventory.jsonl"
    if not any(
        r["source"] == "freecad" and Path(r["path"]).name == source.name and r["sha256"] == digest
        for r in map(json.loads, inventory.read_text().splitlines())
    ):
        raise ValueError("unrecognized analytic profile revision")
    with ZipFile(source) as archive, tempfile.TemporaryDirectory() as temp:
        document = ET.fromstring(archive.read("Document.xml"))
        part = document.find(
            "ObjectData/Object[@name='Body']/Properties/Property[@name='Shape']/Part"
        )
        path = Path(temp) / "body.brep"
        path.write_bytes(archive.read(part.attrib["file"]))
        original = read_shape(path)
    volume = original.Volume()
    if name == "test_profile":

        def rim(width, radius, height):
            return (
                cq.Workplane("XY")
                .box(width, width, height, centered=(True, True, False))
                .edges("|Z")
                .fillet(radius)
                .val()
            )

        cases = []
        for patch, scale, depth in [({"Pad_Length": 14}, 1, 14), ({"ProfileScale": 1.2}, 1.2, 10)]:
            solid = rim(50 * scale, 11 * scale, depth).cut(rim(40 * scale, 6 * scale, depth))
            cases.append((patch, solid, volume * scale**2 * depth / 10))
    else:
        size = 2 * original.BoundingBox().DiagonalLength
        clip = cq.Solid.makeBox(2 * size, size, 2 * size, (-size, 0, -size))
        cases = [
            ({"ProfileScale": 1.25}, original.scale(1.25), volume * 1.25**3),
            ({"SweepDegrees": 180}, original.intersect(clip), volume / 2),
        ]
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    result = []
    for i, (patch, shape, expected) in enumerate(cases):
        if (
            not shape.isValid()
            or len(shape.Solids()) != 1
            or not math.isclose(shape.Volume(), expected, rel_tol=1e-6)
        ):
            raise ValueError(f"invalid reference {name} {patch}")
        dest = root / f"turn-{digest[:16]}-{i}.brep"
        shape.exportBrep(str(dest))
        result.append(dict(set=patch, reference=dest.name))
    return result
