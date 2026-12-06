"""Measure how often the advisory view screen flags an inherited topology mismatch."""

import argparse
import os
from pathlib import Path

from . import generate31, grid28, organic16 as o, recovery23, repair29, sections23
from .benchmark28 import digest, inventory
from .generate28 import read
from .organic16_mesh import check, targets


def run(root, baseline, output):
    check(not output.exists(), "choose a fresh output")
    check(
        read(baseline / "manifest.json")["index"] == digest(root / "bounded/index.jsonl"),
        "wrong release",
    )
    rows = []
    for i, item in enumerate(grid28.cohort(root)):
        base = baseline / f"case-{i:03}"
        check(read(base / "complete.json")["files"] == inventory(base), "changed baseline")
        if not read(base / "decision.json")["candidate"]:
            continue
        project, tri = grid28.source(root, item)
        check(read(base / "score.json")["project"] == project, "wrong project")
        path = base / "part.step"
        audit = generate31.review(targets(tri)[1], path)
        same = sections23.genus(repair29.reopen(path)) == recovery23.source_genus(tri)
        rows.append(dict(project=project, audit=audit, same_genus=bool(same)))
    output.parent.mkdir(parents=True, exist_ok=True)
    o.write(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    os.umask(0o077)
    run(**vars(parser.parse_args()))
