"""Generate independent edit references from pinned FreeCAD benchmark originals."""

import json
from pathlib import Path
import subprocess
from zipfile import ZipFile
from xml.etree import ElementTree as ET

from .phase1 import ROOT, fingerprint, read_shape
from .design import compare_shapes
from .fixtures import write_json


def patches(name):
    common = dict(Length=53, Diameter=5.4, ShankDiameter=3.2, CuttingEdgeHeight=29)
    cases = {
        "test-path-tool-bit-shape-00": common,
        "endmill": common,
        "reamer": common,
        "ballend": common,
        "bullnose": dict(**common, CornerRadius=1.25),
        "chamfer": dict(
            Length=33, CuttingEdgeHeight=6, ShankDiameter=6, TipDiameter=5.2, CuttingEdgeAngle=64
        ),
        "dovetail": dict(
            Length=58,
            Diameter=21,
            CuttingEdgeHeight=9.2,
            ShankDiameter=8.2,
            NeckDiameter=7.8,
            NeckHeight=5.5,
            CuttingEdgeAngle=62,
        ),
        "drill": dict(Length=53, Diameter=3.2, TipAngle=115),
        "probe": dict(Length=53, Diameter=6.3, ShaftDiameter=4.2),
        "radius": dict(
            Length=63,
            Diameter=15.3,
            CuttingEdgeHeight=14.3,
            ShankDiameter=8.2,
            TipDiameter=5.1,
            CuttingRadius=10.2,
        ),
        "slittingsaw": dict(
            Length=53,
            Diameter=102,
            BladeThickness=3.1,
            CapDiameter=8.2,
            CapHeight=3.2,
            ShankDiameter=15.2,
        ),
        "tap": dict(Length=63, Diameter=8.2, CuttingEdgeLength=26, ShankDiameter=6.2, TipAngle=92),
        "taperedballnose": dict(
            Length=65,
            Diameter=1.6,
            CuttingEdgeHeight=19.2,
            ShankDiameter=6.4,
            TaperDiameter=6.3,
            TaperAngle=11.2,
        ),
        "thread-mill": dict(
            Length=53,
            Diameter=5.1,
            ShankDiameter=5.1,
            NeckDiameter=3.1,
            NeckLength=21,
            Crest=0.12,
            cuttingAngle=62,
        ),
        "v-bit": dict(
            Length=21,
            Diameter=10.2,
            ShankDiameter=5.2,
            TipDiameter=1.1,
            CuttingEdgeHeight=1.1,
            CuttingEdgeAngle=92,
        ),
        "test_profile": dict(
            Sketch_C19=52, Sketch_C20=12, Sketch_C43=5, Sketch_C44=39, Pad_Length=14
        ),
    }
    offsets = {
        "test-path-tool-bit-shape-00": 20,
        "endmill": 20,
        "reamer": 20,
        "ballend": 20,
        "bullnose": 22,
        "chamfer": 15,
        "radius": 12,
        "taperedballnose": 13,
        "thread-mill": 31,
        "v-bit": 29,
    }
    result = [{k: v} for k, v in cases.get(name, {}).items()]
    if name in offsets:
        result.append({f"Sketch_C{offsets[name]}": 0.025})
    if name == "dovetail":
        result.append(dict(ShankDiameter=8.2, NeckHeight=5.5))
    if name == "taperedballnose":
        result.append(dict(ShankDiameter=6.4, CuttingEdgeHeight=19.2))
        result.append(dict(ShankDiameter=6.4, Sketch_C13=0.025))
    return result


def edits(source, root):
    source, root = Path(source), Path(root)
    requested = patches(source.stem)
    if not requested:
        return []
    digest = fingerprint(source)
    prefix = f"solver-{digest[:16]}"
    root.mkdir(parents=True, exist_ok=True)
    evidence = root / f"{prefix}.json"
    with (root / f"{prefix}.log").open("wb") as log:
        subprocess.run(
            [
                ROOT / "scripts/freecad-python",
                ROOT / "scripts/solver-originals.py",
                source.resolve(),
                root.resolve(),
            ],
            input=json.dumps(requested).encode(),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=120,
        )
    report = json.loads(evidence.read_text())
    if report["source_sha256"] != digest or [c["set"] for c in report["cases"]] != [{}, *requested]:
        raise ValueError("unexpected source reference report")
    with ZipFile(source) as z:
        doc = ET.fromstring(z.read("Document.xml"))
        member = doc.find(
            "ObjectData/Object[@name='Body']/Properties/Property[@name='Shape']/Part"
        ).get("file")
        saved = root / f"{prefix}-stored.brep"
        saved.write_bytes(z.read(member))
    baseline = read_shape(saved)
    cases = report["cases"]
    for case in cases:
        if "error" in case:
            continue
        path = root / case["reference"]
        if fingerprint(path) != case["sha256"]:
            raise ValueError("reference file changed")
        result = compare_shapes(baseline, read_shape(path))
        case["changed_constraints"] = [
            i
            for i, (a, b) in enumerate(zip(cases[0].get("datums", []), case["datums"]))
            if abs(a - b) > 1e-8
        ]
        case["relative_difference_from_stored"] = result["relative_difference"]
        case["solid_changed"] = bool(case["set"])
        if result["status"] == "inconclusive":
            case["error"] = "inconclusive comparison"
        elif not case["set"] and not result["ok"]:
            case["error"] = "recomputed original differs from stored Body"
        elif case["set"] and result["ok"]:
            case["solid_changed"] = False
            case["note"] = (
                "No measurable solid change in isolation. See paired edit with changed ShankDiameter."
            )
            if case["set"] not in (
                {"NeckHeight": 5.5},
                {"CuttingEdgeHeight": 19.2},
                {"Sketch_C13": 0.025},
            ):
                case["error"] = "unexpected inert driver"
        if len(case["set"]) == 2:
            other = next(
                c for c in cases if c["set"] == {"ShankDiameter": case["set"]["ShankDiameter"]}
            )
            interaction = compare_shapes(read_shape(root / other["reference"]), read_shape(path))
            case["relative_difference_from_shank_only"] = interaction["relative_difference"]
            if "CuttingEdgeHeight" in case["set"]:
                # Parallel profile edges share a vertex. Moving their split point
                # changes a sketch datum but leaves the occupied volume unchanged.
                case["sketch_only_driver"] = "CuttingEdgeHeight"
                if not interaction["ok"]:
                    case["error"] = "collinear split unexpectedly changed geometry"
            elif interaction["status"] == "inconclusive" or interaction["ok"]:
                case["error"] = "paired edit did not change geometry relative to shank alone"
        if case["set"] and "Pad_Length" not in case["set"] and not case["changed_constraints"]:
            case["error"] = "no source sketch datum changed"
    write_json(evidence, report)
    if any("error" in c for c in cases):
        raise ValueError(f"original solver reference failed, see {evidence.name}")
    return [dict(set=c["set"], reference=c["reference"]) for c in cases[1:]]
