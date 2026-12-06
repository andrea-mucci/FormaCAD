"""Compare stored FreeCAD boundary representations with a reviewed STL in an isolated worker."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np

from . import inventory16, native18, organic16, organic16_mesh as mesh, sandbox34
from .organic16_mesh import check

MARKER = b"FORMACAD_NATIVE41 "
SCHEMA = "formacad.private.native41.v1"


def candidates(raw, graph):
    """Select body shapes or terminal solid features. Keep ambiguous matches visible."""
    check(organic16.digest(raw) == graph["source_sha256"], "changed document")
    inventory16.archive(raw, [inventory16.TOTAL])
    out = {}
    used = {edge["target"] for edge in graph["links"] if edge["property"] not in ("Group", "Tip")}
    with zipfile.ZipFile(BytesIO(raw)) as z:
        doc = inventory16.xml(z.read("Document.xml"))
        for obj in doc.findall("./ObjectData/Object"):
            name = obj.get("name")
            kind = graph["objects"][name]["type"] or ""
            if kind != "PartDesign::Body" and (
                name in used or not kind.startswith(("Part::", "PartDesign::"))
            ):
                continue
            prop = obj.find("./Properties/Property[@name='Shape']")
            if prop is None or prop.get("type") != "Part::PropertyPartShape":
                continue
            part = prop.find("Part")
            if part is None or not part.get("file"):
                continue
            filename = part.get("file")
            check(
                re.fullmatch(r"[A-Za-z0-9_.-]+\.brp", filename) and filename in z.namelist(),
                "unsupported shape member",
            )
            check(len(out) < 32, "too many candidate shapes")
            out[name] = (filename, z.read(filename))
    return out


def compare(tri, meta, shape, tolerance):
    from . import fidelity33, loft19_eval, precision40, sections23

    # A compound with a single solid may still contain additional wires or faces.
    if shape.ShapeType() == "Compound":
        children = list(shape)
        check(len(children) == 1, "mixed compound")
        shape = children[0]
    check(
        shape.ShapeType() == "Solid" and shape.isValid() and shape.Volume() > 0,
        "expected one valid solid",
    )
    genus = sections23.genus(shape)
    expected = 1 - (2 * meta["vertices"] - meta["faces"]) // 4
    check(2 * meta["vertices"] - meta["faces"] == 4 - 4 * expected, "invalid mesh genus")
    box = precision40.bounds(shape)
    target = np.stack((tri.min((0, 1)), tri.max((0, 1))))
    bounds_error = float(np.abs(box - target).max())
    volume_error = abs(shape.Volume() / meta["volume_mm3"] - 1)
    result = dict(
        passed=False,
        genus=genus,
        mesh_genus=expected,
        bounds_mm=box.tolist(),
        maximum_bound_error_mm=bounds_error,
        relative_volume_error=volume_error,
    )
    # Avoid a costly nearest-triangle search between unrelated assembly components.
    if genus != expected or bounds_error > tolerance or volume_error > 0.01:
        result["surface_skipped"] = "failed topology, bounds or volume screen"
        return result
    surface = loft19_eval.triangles(shape)
    check(len(surface) <= mesh.BINARY_LIMIT, "excessive tessellation")
    distances = []
    for a, b in ((tri, surface), (surface, tri)):
        t, areas = fidelity33._surface(a)
        samples = fidelity33._sample(t, areas, 4096)
        ds = fidelity33._distances(samples, b)
        distances.append(
            dict(mean=float(ds.mean()), p95=float(np.quantile(ds, 0.95)), maximum=float(ds.max()))
        )
    result.update(
        passed=all(v["maximum"] <= tolerance for v in distances),
        mesh_to_cad_mm=distances[0],
        cad_to_mesh_mm=distances[1],
    )
    return result


def inspect_local(source, stl, tolerance):
    """Worker for isolated inputs. Never load a document in the FreeCAD application."""
    import cadquery as cq

    check(
        type(tolerance) in (float, int) and np.isfinite(tolerance) and tolerance > 0,
        "invalid tolerance",
    )
    graph = native18.inspect(source)
    raw = organic16.blob(source.parent, source.name, inventory16.LIMIT)
    data = organic16.blob(stl.parent, stl.name, inventory16.LIMIT)
    tri = mesh.read_mesh(data, ".stl")
    meta = mesh.inspect(tri)[0]
    rows = {}
    for name, (member, brep) in candidates(raw, graph).items():
        row = rows[name] = dict(member=member, sha256=organic16.digest(brep), passed=False)
        try:
            shape = cq.Shape.importBrep(BytesIO(brep))
            row.update(compare(tri, meta, shape, tolerance))
        except (ValueError, RuntimeError, IndexError) as exc:
            row.update(error=str(exc))
    matched = [name for name, row in rows.items() if row["passed"]]
    return dict(
        schema=SCHEMA,
        private=True,
        training=False,
        review_required=True,
        redistribution="deny",
        weight_release="deny",
        units="mm assumed for STL",
        tolerance_mm=tolerance,
        stl=organic16.digest(data),
        mesh=meta,
        graph=graph,
        candidates=rows,
        matches=matched,
        status="unique_candidate"
        if len(matched) == 1
        else ("ambiguous" if matched else "unmatched"),
    )


def inspect(source, stl, output, tolerance):
    check(not output.exists(), "choose a fresh output")
    check(
        type(tolerance) in (float, int) and np.isfinite(tolerance) and tolerance > 0,
        "invalid tolerance",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        work = root / "input"
        work.mkdir(mode=0o700)
        hashes = []
        for path, name in ((source, "source.FCStd"), (stl, "mesh.stl")):
            data = organic16.blob(path.parent, path.name, inventory16.LIMIT)
            hashes.append(organic16.digest(data))
            (work / name).write_bytes(data)
        code = """import sys,json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from cadbench import intake41 as m
r=m.inspect_local(Path('source.FCStd'),Path('mesh.stl'),float(sys.argv[2]))
print(m.MARKER.decode()+json.dumps(r,ensure_ascii=True,allow_nan=False,separators=(',',':')))
"""
        log = root / "worker.log"
        try:
            sandbox34.launch(
                [sys.executable, "-I", "-B", "-c", code, str(sandbox34.ROOT), str(tolerance)],
                work,
                log,
                readonly=True,
                unified=True,
            )
        except RuntimeError as exc:
            tail = log.read_bytes()[-512:].decode(errors="replace")
            raise ValueError("isolated inspection failed " + repr(tail)) from exc
        lines = [v[len(MARKER) :] for v in log.read_bytes().splitlines() if v.startswith(MARKER)]
        check(len(lines) == 1, "missing or ambiguous worker result")
        report = json.loads(lines[0], object_pairs_hook=organic16.unique)
        check(
            report["schema"] == SCHEMA
            and report["private"] is True
            and report["redistribution"] == report["weight_release"] == "deny"
            and report["training"] is False
            and report["review_required"] is True
            and report["tolerance_mm"] == tolerance
            and [report["graph"]["source_sha256"], report["stl"]] == hashes,
            "invalid worker result",
        )
        check(
            hashes
            == [
                organic16.digest(organic16.blob(f.parent, f.name, inventory16.LIMIT))
                for f in (source, stl)
            ],
            "changed inputs",
        )
        hits = sorted(k for k, row in report["candidates"].items() if row["passed"] is True)
        status = "unique_candidate" if len(hits) == 1 else ("ambiguous" if hits else "unmatched")
        check(
            sorted(report["matches"]) == hits and report["status"] == status, "inconsistent matches"
        )
        stage = root / "report.json"
        organic16.write(stage, report)
        stage.chmod(0o600)
        os.link(stage, output)
    return report


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "stl", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--tolerance",
        type=float,
        required=True,
        help="Absolute screening limit in assumed millimetres",
    )
    print(inspect(**vars(p.parse_args()))["status"])
