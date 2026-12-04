"""Independent targets for the reviewed attached-profile examples only."""

import hashlib
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET
from zipfile import ZipFile

CASES = {
    "PartDesignExample.FCStd": [
        {k: v}
        for k, v in dict(
            Pad_Length=105,
            Pocket_Length=12,
            Pocket001_Length=48,
            Sketch_C9=36,
            Sketch_C10=112,
            Sketch_C11=42,
            Sketch001_C8=21,
            Sketch001_C9=53,
            Sketch001_C10=43,
            Sketch003_C1=48,
            Sketch002_C28=78,
            Sketch002_C29=19,
            Sketch002_C30=9,
            Sketch002_C31=9,
        ).items()
    ],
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
    if source.name == "PartDesignExample.FCStd":
        from .phase1 import read_shape
        from .design import compare_shapes

        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        proof = root / f"solver-{digest[:16]}.json"
        data = json.loads(proof.read_text())
        baseline = read_shape(root / data["cases"][0]["reference"])
        for case in data["cases"][1:]:
            cmp = compare_shapes(baseline, read_shape(root / case["reference"]))
            if cmp["status"] == "inconclusive":
                raise ValueError("inconclusive live edit")
            case["solid_changed"] = not cmp["ok"]
        proof.write_text(json.dumps(data, indent=2, allow_nan=False))
        return [dict(set=c["set"], reference=c["reference"]) for c in data["cases"][1:]]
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
        live = source.name == "PartDesignExample.FCStd"
        if live:
            import sys

            sys.path.insert(0, str(ROOT))
            from cadbench.live_fc import probe
        digest = hashlib.sha256(raw).hexdigest()
        cases = []
        for i, patch in enumerate(([{}] if live else []) + CASES[source.name]):
            doc = App.openDocument(str(path))
            try:
                feature = doc.Body.Tip
                for key, value in patch.items():
                    if "_C" in key:
                        name, k = key.split("_C")
                        doc.getObject(name).setDatum(int(k), App.Units.Quantity(f"{value} mm"))
                        continue
                    feature = doc.getObject(key.removesuffix("_Length"))
                    feature.Length = value
                doc.recompute()
                if (
                    not doc.Body.Tip.isValid()
                    or not feature.isValid()
                    or not doc.Body.Shape.isValid()
                ):
                    raise ValueError("source edit did not recompute")
                ref = root / f"{source.stem}-frame-{i}.brep"
                doc.Body.Shape.exportBrep(str(ref))
                if live:
                    cases.append(
                        dict(
                            set=patch,
                            reference=ref.name,
                            sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),
                            **probe(doc),
                        )
                    )
            finally:
                App.closeDocument(doc.Name)
        if live:
            (root / f"solver-{digest[:16]}.json").write_text(
                json.dumps(dict(source_sha256=digest, cases=cases), allow_nan=False)
            )


if __name__ == "__main__":
    import sys

    native(Path(sys.argv[1]), Path(sys.argv[2]))
