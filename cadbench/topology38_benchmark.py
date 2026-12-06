"""Compare two conversion policies on identical frozen, ordered probability archives."""

import argparse
import json
import os
from pathlib import Path

from . import benchmark28, benchmark33, grid28, organic16, organic37_benchmark
from . import organic37_capture, topology38
from .organic16_mesh import check


def summarize(rows):
    check(rows, "empty evaluation")
    out = dict(attempts=len(rows))
    for method in ("prior", "multiscale"):
        accepted = [r[method]["score"] for r in rows if r[method]["score"]]
        total = sum(x["iou"] for x in accepted)
        out[method] = dict(
            returned=len(accepted),
            same_genus=sum(x["same_genus"] for x in accepted),
            edits=sum(r[method].get("edit", {}).get("passed", False) for r in rows),
            mean_all=total / len(rows),
            mean_returned=total / len(accepted) if accepted else None,
        )
    out["lost_returns"] = sum(
        bool(r["prior"]["score"]) and not r["multiscale"]["score"] for r in rows
    )
    pairs = [(r["prior"]["score"], r["multiscale"]["score"]) for r in rows]
    pairs = [(a, b) for a, b in pairs if a and b]
    out["paired"] = len(pairs)
    out["lost_overlap"] = sum(a["iou"] > b["iou"] + 1e-6 for a, b in pairs)
    out["lost_genus"] = sum(a["same_genus"] and not b["same_genus"] for a, b in pairs)
    return out


def case(source, folder, tri):
    folder.mkdir()
    row = dict(field=benchmark28.digest(source))
    try:
        organic37_capture.convert(source, folder / "prior")
        row["prior"] = {}
    except ValueError as exc:
        row["prior"] = dict(reason=str(exc))
    decision = topology38.convert(source, folder / "multiscale")
    row["multiscale"] = dict(reason=decision.get("reason"))
    check(benchmark28.digest(source) == row["field"], "changed field")
    for method in ("prior", "multiscale"):
        path = folder / method
        row[method]["score"] = benchmark33.measure(tri, path) if path.exists() else None
        if row[method]["score"]:
            row[method]["edit"] = organic37_benchmark.exercise(path)
    return row


def sources(root, fields):
    """Bind each prediction to an evaluation mesh, including older ordered runs."""
    items = grid28.cohort(root)
    dirs = sorted(fields.glob("case-*"))
    if (fields / "manifest.json").exists() and not any((d / "mesh.txt").exists() for d in dirs):
        manifest = json.loads((fields / "manifest.json").read_text())
        check(
            manifest["index"] == benchmark28.digest(root / "bounded/index.jsonl"), "wrong release"
        )
        check([d.name for d in dirs] == [f"case-{i:03}" for i in range(len(items))], "wrong cohort")
        for d, item in zip(dirs, items, strict=True):
            saved = json.loads((d / "score.json").read_text())
            check(saved["project"] == item[0]["project_id"], "wrong archived project")
            source = d / "field.npz"
            meta = organic37_capture.archive(source)[3]
            check(
                meta["weights"] == manifest["weights"] and meta["side"] == manifest["side"],
                "wrong archived model",
            )
            yield source, item
        return
    expected = {fp: row for row, fp in items}
    for d in dirs:
        fp = (d / "mesh.txt").read_text().strip()
        check(fp in expected, "unknown or repeated mesh")
        yield d / "field.npz", (expected.pop(fp), fp)
    check(not expected, "incomplete cohort")


def assisted_case(source, folder, tri):
    """Oracle diagnostic only. This deliberately supplies a reference-derived count."""
    from .recovery23 import source_genus

    before = benchmark28.digest(source)
    tunnels = source_genus(tri)
    decision = topology38.convert(source, folder, tunnels=tunnels)
    check(benchmark28.digest(source) == before, "changed field")
    score = benchmark33.measure(tri, folder)
    row = dict(field=before, oracle_tunnels=tunnels, score=score, reason=decision.get("reason"))
    if score:
        check(score["same_genus"], "wrong assisted count")
        row["edit"] = organic37_benchmark.exercise(folder)
    return row


def run(root, fields, output, oracle=False):
    jobs = list(sources(root, fields))
    output.mkdir(parents=True)
    rows = []
    identity = None
    for source, item in jobs:
        name = source.parent.name
        project, tri = grid28.source(root, item)
        *_, meta = organic37_capture.archive(source)
        key = (meta["weights"], meta["available_xyz"], meta["side"])
        if identity is None:
            identity = key
        check(identity == key, "mixed field conditions")
        row = (assisted_case if oracle else case)(source, output / name, tri)
        row.update(project=project, mesh=item[1])
        organic16.write(output / name / "score.json", row)
        rows.append(row)
    if oracle:
        valid = [r for r in rows if r["score"]]
        result = dict(
            reference_count_supplied=True,
            attempts=len(rows),
            returned=len(valid),
            edits=sum(r["edit"]["passed"] for r in valid),
            mean_all=sum(r["score"]["iou"] for r in valid) / len(rows),
        )
    else:
        result = summarize(rows)
    result.update(index=benchmark28.digest(root / "bounded/index.jsonl"), field_identity=identity)
    organic16.write(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "fields", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument(
        "--oracle",
        action="store_true",
        help="Separate diagnostic supplied with reference tunnel count",
    )
    os.umask(0o077)
    print(run(**vars(parser.parse_args())))
