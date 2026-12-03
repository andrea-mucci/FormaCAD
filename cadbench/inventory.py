"""Read-only source survey. No imported repository scripts or document macros are run."""

import argparse
import ast
import hashlib
import io
import time
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
from .fixtures import write_json, write_rows
from .host import rss


def inspect_python(data):
    tree = ast.parse(data)
    imports = set()
    calls = Counter()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imports.update(a.name for a in n.names)
        if isinstance(n, ast.ImportFrom) and n.module:
            imports.add(n.module)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            calls[n.func.attr] += 1
    return dict(
        cadquery_import=any(x.split(".")[0] == "cadquery" for x in imports),
        method_counts=dict(calls),
    )


def inspect_fc(data):
    import cadquery as cq
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape

    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if sum(f.file_size for f in z.infolist()) > 256 * 1024**2:
            raise ValueError("archive too large for survey")
        xml = ET.fromstring(z.read("Document.xml"))
        types = Counter(n.get("type", "unknown") for n in xml.findall("./Objects/Object"))
        stats = Counter()
        for f in z.infolist():
            if not f.filename.lower().endswith(".brp") or not f.file_size:
                continue
            stats["nonempty"] += 1
            try:
                shape = TopoDS_Shape()
                BRepTools.Read_s(shape, io.BytesIO(z.read(f)), BRep_Builder())
                if shape.IsNull():
                    raise ValueError("null B-Rep")
                s = cq.Shape.cast(shape)
                if not s.isValid():
                    stats["invalid"] += 1
                elif len(s.Solids()) == 1 and s.Volume() > 0:
                    stats["single_solid"] += 1
                else:
                    stats["other_valid"] += 1
            except Exception:
                stats["unreadable"] += 1
    return dict(
        object_types=dict(types),
        embedded_breps=dict(stats),
        has_single_solid=stats["single_solid"] > 0,
    )


def survey(root, kind):
    suffix = {"freecad": ".fcstd", "cadquery": ".py"}[kind]
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() != suffix or not path.is_file() or path.is_symlink():
            continue
        started = time.perf_counter()
        row = dict(source=kind, path=str(path.relative_to(root)), ok=False, training_approved=False)
        try:
            if path.stat().st_size > 128 * 1024**2:
                raise ValueError("file too large for survey")
            data = path.read_bytes()
            row.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
            row.update((inspect_fc if kind == "freecad" else inspect_python)(data))
            row["ok"] = True
        except Exception as exc:
            row["error"] = repr(exc)
        row["seconds"] = time.perf_counter() - started
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freecad", type=Path)
    p.add_argument("--cadquery", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    roots = {k: getattr(a, k) for k in ("freecad", "cadquery") if getattr(a, k)}
    if not roots or any(not r.is_dir() for r in roots.values()):
        p.error("provide existing source directories")
    a.output.mkdir(parents=True, exist_ok=False)
    rows = [v for k, r in roots.items() for v in survey(r, k)]
    write_rows(a.output / "inventory.jsonl", rows)
    report = {}
    for k in roots:
        group = [r for r in rows if r["source"] == k]
        report[k] = dict(
            files=len(group),
            parsed=sum(r["ok"] for r in group),
            seconds=sum(r["seconds"] for r in group),
        )
        metric = "has_single_solid" if k == "freecad" else "cadquery_import"
        report[k][metric] = sum(r.get(metric, False) for r in group)
    report["peak_mib"] = rss()
    write_json(a.output / "summary.json", report)
    print(report)
    return int(any(report[k]["files"] == 0 for k in roots))


if __name__ == "__main__":
    raise SystemExit(main())
