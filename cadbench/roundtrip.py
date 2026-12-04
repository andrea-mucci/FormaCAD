"""Reimport both generated formats and replay reference-backed patches."""

import argparse
import json
from pathlib import Path
import tempfile

from . import import_cq, import_fc
from .design import build, compare_shapes
from .fixtures import write_json
from .phase1 import read_shape, fingerprint


def verify(root):
    specs = [json.loads(s) for s in (root / "manifest.jsonl").read_text().splitlines()]
    rows = []
    for i, spec in enumerate(specs):
        out = root / "converted" / f"{i:05d}"

        for kind, source in [("cadquery", out / "part.py"), ("freecad", out / "native/part.FCStd")]:
            row = dict(
                source=Path(spec["source"]).name
                if Path(spec["source"]).is_absolute()
                else spec["source"],
                format=kind,
                passed=0,
                ok=False,
            )
            rows.append(row)
            try:
                row["sha256"] = fingerprint(source)
                mapping = json.loads((out / "native/native.json").read_text())["parameters"]
                with tempfile.TemporaryDirectory() as tmp:
                    graph = (
                        import_cq.extract(source)
                        if kind == "cadquery"
                        else import_fc.extract(source, Path(tmp) / "saved.brep")
                    )
                nominal = spec.get("reference") or str((out / "stored.brep").resolve())
                for e in [dict(reference=nominal), *spec.get("edits", [])]:
                    edit = e.get("set")
                    if edit and kind == "freecad":
                        edit = {mapping[k].split(".")[-1]: v for k, v in edit.items()}
                    rebuilt, _ = build(graph, edit)
                    check = compare_shapes(read_shape(root / e["reference"]), rebuilt)
                    if not check["ok"]:
                        raise ValueError(check["error"])
                    row["passed"] += 1
                row["ok"] = True
            except Exception as exc:
                row["error"] = str(exc)[:400]
    return dict(
        files=len(rows),
        files_passed=sum(r["ok"] for r in rows),
        comparisons_passed=sum(r["passed"] for r in rows),
        records=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = verify(a.pilot)
    write_json(a.output, result)
    print({k: v for k, v in result.items() if k != "records"})
    return int(not result["files"] or result["files_passed"] != result["files"])


if __name__ == "__main__":
    raise SystemExit(main())
