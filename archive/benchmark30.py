"""Compare isolated recovery from an empty candidate list, or replay real abstentions."""

import argparse
import os
from pathlib import Path

from . import generate30, grid28, loft19_eval, organic16 as o, repair29, sweeps29, tube30
from .benchmark28 import digest, inventory
from .generate28 import read
from .organic16_mesh import check, targets


def summary(rows):
    valid = [r for r in rows if r is not None]
    total = sum(r["iou"] for r in valid)
    return dict(
        projects=len(rows),
        returned=len(valid),
        mean_all=total / len(rows),
        mean_returned=total / len(valid) if valid else None,
        correct_tunnels=sum(r["correct"] for r in valid),
    )


def synthetic(net, output, start, count, ring):
    check(start >= 0 and count > 0, "invalid range")
    base = output / "empty"
    base.mkdir()
    o.write(base / "decision.json", dict(candidate=None, genus={}))
    methods = {k: [] for k in ("analytic29", "geometry", "learned", "fallback")}
    for i in range(start, start + count):
        r = sweeps29.recipe(i, True)
        if ring:
            r.update(angle_deg=360.0, aspect=1.0, bend=0.0, taper=0.0)
        tri = sweeps29.mesh(r)
        obs = targets(tri)[1]
        folder = output / f"case-{i:03}"
        folder.mkdir()
        old, meshes = repair29.repair(obs, base, folder / "analytic29")
        key = old["candidate"]

        def score(mesh, g):
            return dict(
                iou=loft19_eval.compare(tri, {"candidate": mesh}, 96)["candidate"]["iou"],
                correct=int(g == (r["angle_deg"] == 360)),
            )

        row = dict(analytic29=score(meshes[key], old["genus"][key]) if key else None)
        for name, model in [("geometry", None), ("learned", net)]:
            path = folder / name
            path.mkdir()
            report, mesh = generate30.recover(obs, model, path)
            o.write(path / "decision.json", report)
            row[name] = score(mesh, report["tunnels"]) if mesh is not None else None
        row["fallback"] = row["analytic29"] or row["learned"]
        o.write(folder / "score.json", row)
        for k in methods:
            methods[k].append(row[k])
    return dict(start=start, ring=ring, methods={k: summary(v) for k, v in methods.items()})


def replay(net, output, root, baseline):
    check(
        read(baseline / "manifest.json")["index"] == digest(root / "bounded/index.jsonl"),
        "release mismatch",
    )
    rows = []
    for i, item in enumerate(grid28.cohort(root)):
        name = f"case-{i:03}"
        old = baseline / name
        check(read(old / "complete.json")["files"] == inventory(old), "changed baseline")
        project, tri = grid28.source(root, item)
        score = read(old / "score.json")
        check(score["project"] == project, "project mismatch")
        if score["choice"]:
            rows.append("kept")
            continue
        folder = output / name
        folder.mkdir()
        report, mesh = generate30.recover(targets(tri)[1], net, folder)
        if mesh is not None:
            report["score"] = loft19_eval.compare(tri, {"tube": mesh}, 96)["tube"]
        o.write(folder / "decision.json", report)
        rows.append("added" if mesh is not None else "abstained")
    return {k: rows.count(k) for k in ("kept", "added", "abstained")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tube", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--ring", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    check(bool(args.root) == bool(args.baseline), "supply both release and baseline")
    net = tube30.load(args.tube)
    args.output.mkdir(parents=True)
    o.write(
        args.output / "manifest.json",
        dict(
            tube=digest(args.tube),
            baseline=digest(args.baseline / "manifest.json") if args.baseline else None,
        ),
    )
    if args.root:
        report = replay(net, args.output, args.root, args.baseline)
    else:
        report = synthetic(net, args.output, args.start, args.count, args.ring)
    o.write(args.output / "summary.json", report)
    print(report)


if __name__ == "__main__":
    main()
