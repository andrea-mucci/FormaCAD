"""Apply the generator's observation screen to a completed real field evaluation."""

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np

from . import field29, grid28, observations23, organic16 as o, repair29
from .benchmark28 import digest
from .generate28 import read
from .organic16_mesh import check, targets


def screen(root, field, output):
    manifest = read(field / "manifest.json")
    check(manifest["index"] == digest(root / "bounded/index.jsonl"), "changed evaluation cohort")
    items = grid28.cohort(root)
    check(read(field / "summary.json")["projects"] == len(items), "incomplete field run")
    output.parent.mkdir(parents=True, exist_ok=True)
    check(not output.exists(), "choose fresh output")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "checked"
        stage.mkdir()
        rows = []
        for i, item in enumerate(items):
            key = f"case-{i:03}"
            project, tri = grid28.source(root, item)
            arrays = targets(tri)[1]
            *_, center, span = observations23.frame(arrays)
            score = read(field / (key + ".json"))
            path = field / (key + ".npz")
            check(score["project"] == project and digest(path) == score["sha256"], "changed case")
            with np.load(path, allow_pickle=False) as data:
                check(
                    np.allclose(data["center_mm"], center) and np.allclose(data["span_mm"], span),
                    "different registration",
                )
                mesh = data["triangles_mm"]
            check(len(mesh) == score["triangles"], "changed triangle count")
            row = dict(exported=False, source_sha256=score["sha256"])
            if len(mesh):
                audit = repair29.support(arrays["points_mm"], arrays["normals"], span, mesh)
                row["audit"] = audit
                if audit["accepted"]:
                    dest = stage / (key + ".stl")
                    try:
                        field29.write_stl(dest, mesh)
                    except ValueError as exc:
                        dest.unlink(missing_ok=True)
                        row["error"] = str(exc)
                    else:
                        row.update(exported=True, sha256=digest(dest))
            rows.append(row)
        report = dict(projects=len(rows), exported=sum(r["exported"] for r in rows), cases=rows)
        o.write(stage / "summary.json", report)
        stage.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "field", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    os.umask(0o077)
    print(screen(**vars(parser.parse_args())))
