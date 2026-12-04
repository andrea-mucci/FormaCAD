"""Recompute only the reviewed, hash-pinned originals in a fresh FreeCAD profile.

This benchmark helper opens trusted documents. It is separate from the ordinary
static importer. Never use the FreeCAD document loader for arbitrary submissions.
"""

import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

import FreeCAD as App
import Part  # noqa: F401
import Sketcher  # noqa: F401


def original_patch(doc, patch):
    for key, value in patch.items():
        if key == "Pad_Length":
            doc.Pad.Length = value
            observed = doc.Pad.Length.Value
        elif key.startswith("Sketch_C"):
            i = int(key.removeprefix("Sketch_C"))
            doc.Sketch.setDatum(i, App.Units.Quantity(f"{value} mm"))
            observed = doc.Sketch.Constraints[i].Value
        else:
            setattr(doc.PropertyBag, key, value)
            observed = getattr(doc.PropertyBag, key).Value
        if not math.isclose(observed, value, abs_tol=1e-9):
            raise ValueError(f"driver {key} did not take requested value")


def solve(source, patch, target):
    doc = App.openDocument(str(source))
    try:
        sketch, body = doc.Sketch, doc.Body
        original_patch(doc, patch)
        for obj in (sketch, body.Tip, body):
            obj.touch()
        doc.recompute()
        if sketch.solve() != 0:
            raise ValueError("original sketch solver failed")
        doc.recompute()
        for obj in (sketch, body.Tip, body):
            if not obj.isValid() or "Touched" in obj.State:
                raise ValueError(f"{obj.Name} failed recomputation: {obj.State}")
        shape = body.Shape
        if shape.isNull() or not shape.isValid() or len(shape.Solids) != 1 or shape.Volume <= 0:
            raise ValueError("invalid recomputed original Body")
        shape.exportBrep(str(target))
        return dict(
            set=patch,
            reference=target.name,
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            volume_mm3=shape.Volume,
            dof=sketch.DoF,
            fully_constrained=sketch.FullyConstrained,
            constraint_count=sketch.ConstraintCount,
            relations=[
                [c.Type, c.First, c.FirstPos, c.Second, c.SecondPos, c.Third, c.ThirdPos]
                for c in sketch.Constraints
            ],
            datums=[c.Value for c in sketch.Constraints],
        )
    finally:
        App.closeDocument(doc.Name)


def main(source, output):
    baseline = Path(__file__).resolve().parents[1] / "results/phase1-curves/comparison.json"
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if not any(
        r["source"] == "freecad"
        and r["grade"] == "B"
        and r["history_scope"] == "profile_snapshot"
        and Path(r["path"]).name == source.name
        and r["sha256"] == digest
        for r in json.loads(baseline.read_text())["records"]
    ):
        raise ValueError("only reviewed, byte-identical FreeCAD benchmark originals may be opened")
    patches = json.load(sys.stdin)
    prefix = f"solver-{digest[:16]}"
    report = dict(
        source=source.name,
        source_sha256=digest,
        freecad=".".join(App.Version()[:3]),
        occt=Part.OCC_VERSION,
        method="Each case reopens an unmodified, hash-verified copy of the original, applies only its listed patch and recomputes the sketch, feature and Body.",
        cases=[],
    )
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / source.name
        copy.write_bytes(data)
        for i, patch in enumerate([{}, *patches]):
            try:
                case = solve(copy, patch, output / f"{prefix}-{i}.brep")
            except Exception as exc:
                case = dict(set=patch, error=str(exc)[:400])
                # A degenerate profile may fail to converge. Reopen the exact
                # same bytes once and retain both outcomes, without changing the edit.
                if str(exc) == "original sketch solver failed":
                    try:
                        case = solve(copy, patch, output / f"{prefix}-{i}.brep")
                        case["retry_reason"] = str(exc)
                    except Exception as retry:
                        case["retry_error"] = str(retry)[:400]
            report["cases"].append(case)
    (output / f"{prefix}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
