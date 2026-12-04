"""Reopen locally generated benchmark files and replay each native edit repeatedly."""

import argparse
import json
import math
from pathlib import Path

import FreeCAD as App
import Part  # noqa: F401
import Sketcher  # noqa: F401


def check(path, final, probe):
    doc = App.openDocument(str(path.resolve()))
    try:
        for key, value in probe["edit"].items():
            setattr(doc.Dimensions, "Param_" + key, value)
        for obj in doc.Objects:
            obj.touch()
        doc.recompute()
        if "frames" in probe:
            import sys

            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from cadbench.live_fc import probe as live_probe

            actual = live_probe(doc)
            if any(actual[k] != probe[k] for k in ("frames", "relations")) or any(
                not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-7)
                for a, b in zip(actual["datums"], probe["datums"], strict=True)
            ):
                raise ValueError("changed multi-sketch attachment, relation or dimension")
            doc.recompute()
            if any(not o.isValid() for o in doc.Objects):
                raise ValueError("invalid multi-sketch document")
            check_volume(doc, final, probe)
            return
        sk = doc.Profile
        code = sk.solve()
        if code:
            raise ValueError(f"Sketcher returned {code}")
        doc.recompute()
        if not sk.FullyConstrained or sk.DoF or any(not o.isValid() for o in doc.Objects):
            raise ValueError("invalid or unresolved document")
        relations = [
            [c.Type, c.First, c.FirstPos, c.Second, c.SecondPos, c.Third, c.ThirdPos]
            for c in sk.Constraints
        ]
        if relations != probe["relations"]:
            raise ValueError("constraint references changed")
        for c, value in zip(sk.Constraints, probe["datums"], strict=True):
            if c.Type in (
                "Distance",
                "DistanceX",
                "DistanceY",
                "Angle",
                "Radius",
                "Diameter",
            ) and not math.isclose(c.Value, value, rel_tol=1e-9, abs_tol=1e-7):
                raise ValueError("constraint dimension changed")
        check_volume(doc, final, probe)
    finally:
        App.closeDocument(doc.Name)


def check_volume(doc, final, probe):
    shape = doc.getObject(final).Shape
    if (
        not shape.isValid()
        or len(shape.Solids) != 1
        or not math.isclose(shape.Volume, probe["volume_mm3"], rel_tol=1e-7)
    ):
        raise ValueError("invalid or changed solid volume")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=10, choices=range(1, 101))
    a = p.parse_args()
    report = dict(repeats=a.repeats, attempts=0, passed=0, records=[])
    for d in sorted((a.run / "converted").glob("[0-9]*")):
        record = json.loads((d / "record.json").read_text())
        if record.get("history_scope") != "original_constraints":
            continue
        native = json.loads((d / "native/native.json").read_text())
        row = dict(
            source=Path(record["source"]).name, sha256=record["sha256"], attempts=0, failures=[]
        )
        for i in range(a.repeats):
            for probe in native["probes"][1:]:
                row["attempts"] += 1
                try:
                    check(d / "native/part.FCStd", native["final"], probe)
                except Exception as exc:
                    row["failures"].append(
                        dict(trial=i + 1, edit=probe["edit"], error=str(exc)[:300])
                    )
        report["records"].append(row)
        report["attempts"] += row["attempts"]
        report["passed"] += row["attempts"] - len(row["failures"])
        a.output.write_text(json.dumps(report, indent=2) + "\n")
        print(row["source"], row["attempts"], len(row["failures"]), flush=True)
    return int(not report["attempts"] or report["attempts"] != report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
