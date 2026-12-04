"""Independent targets for the reviewed attached-profile examples only."""

import hashlib
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET
from zipfile import ZipFile

CASES = {
    "PartDesignExample.FCStd": [dict(Pad_Length=105), dict(Pocket_Length=12)],
    "TestTangentMode3-0.21.FCStd": [dict(Pad_Length=19), dict(Pad001_Length=19)],
    "test_filenaming.fcstd": [dict(Pocket011_Length=6), dict(Sketch014_NormalShift=-1.5)],
}
ROOT = Path(__file__).resolve().parents[1]


def checked(source):
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rows = json.loads((ROOT / "results/phase1-constraints/coverage.json").read_text())["records"]
    if source.name not in CASES or not any(
        r["source"] == "freecad" and Path(r["path"]).name == source.name and r["sha256"] == digest
        for r in rows
    ):
        raise ValueError("unrecognized attached-profile source")
    return raw


def terminal_pockets(source, root):
    # Reapply the two final bores to the stored preceding feature, with
    # independently transcribed positions in the global frame. No CAM proxies run.
    from .phase1 import read_shape
    import cadquery as cq

    with ZipFile(source) as archive:
        xml = ET.fromstring(archive.read("Document.xml"))
        predecessor = xml.find(
            "ObjectData/Object[@name='Pocket010']/Properties/Property[@name='Shape']/Part"
        )
        path = root / "preceding-pocket.brep"
        path.write_bytes(archive.read(predecessor.get("file")))
    for i, patch in enumerate(CASES[source.name]):
        s = read_shape(path)
        z = -patch.get("Sketch014_NormalShift", 0)
        for x, y, r in [(28.116121, 45.81057, 7.394899), (46.924786, 32.839085, 7.809856)]:
            s = s.cut(cq.Solid.makeCylinder(r, patch.get("Pocket011_Length", 5), (x, y, z)))
        s.exportBrep(str(root / f"{source.stem}-frame-{i}.brep"))


def edits(source, root):
    source, root = Path(source), Path(root)
    if source.name not in CASES:
        return []
    checked(source)
    root.mkdir(parents=True, exist_ok=True)
    if source.name == "test_filenaming.fcstd":
        terminal_pockets(source, root)
    else:
        with (root / f"{source.stem}-frames.log").open("wb") as log:
            subprocess.run(
                [
                    ROOT / "scripts/freecad-python",
                    Path(__file__).resolve(),
                    source.resolve(),
                    root.resolve(),
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=120,
            )
    return [
        dict(set=p, reference=f"{source.stem}-frame-{i}.brep")
        for i, p in enumerate(CASES[source.name])
    ]


def native(source, root):
    import tempfile
    import FreeCAD as App
    import Sketcher  # noqa: F401

    if source.name == "test_filenaming.fcstd":
        raise ValueError("CAM source is static only")
    raw = checked(source)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / source.name
        path.write_bytes(raw)
        for i, patch in enumerate(CASES[source.name]):
            doc = App.openDocument(str(path))
            try:
                for key, value in patch.items():
                    feature = doc.getObject(key.removesuffix("_Length"))
                    feature.Length = value
                doc.recompute()
                if (
                    not doc.Body.Tip.isValid()
                    or not feature.isValid()
                    or not doc.Body.Shape.isValid()
                ):
                    raise ValueError("source edit did not recompute")
                doc.Body.Shape.exportBrep(str(root / f"{source.stem}-frame-{i}.brep"))
            finally:
                App.closeDocument(doc.Name)


if __name__ == "__main__":
    import sys

    native(Path(sys.argv[1]), Path(sys.argv[2]))
