"""Compare a smooth candidate with the two Gen-23 full-mesh candidates."""

import argparse
import json
import os
from pathlib import Path
import shutil

import cadquery as cq
import numpy as np

from . import loft19, loft19_eval as scan, recovery23, sections20, sections23, smooth24
from .organic16 import write
from .organic16_mesh import check


def replay(tri, cache, dest):
    decision = json.loads((cache / "decision.json").read_text())
    check(decision["source_genus"] == recovery23.source_genus(tri), "changed source genus")
    rows = decision["candidates"]
    check(set(rows) == {"loft", "layers"}, "expected Gen-23 candidates")
    meshes = {}
    dest.mkdir(parents=True)
    for name, row in rows.items():
        if "failure" in row:
            continue
        folder = cache / name
        shape = cq.importers.importStep(str(folder / "part.step")).val()
        check(shape.isValid() and sections23.genus(shape) == row["genus"], "changed STEP")
        meshes[name] = sections20.world(folder) if name == "loft" else scan.triangles(shape)
        (dest / name).mkdir()
        for file in ("recipe.json", "part.step"):
            shutil.copyfile(folder / file, dest / name / file)
    if meshes:
        for name, score in scan.compare(tri, meshes, 64).items():
            check(
                all(np.isclose(rows[name][k], v, rtol=1e-6, atol=1e-6) for k, v in score.items()),
                "changed baseline measurements",
            )
    check(
        recovery23.select(rows, decision["source_genus"]) == decision["candidate"],
        "changed baseline selection",
    )
    return decision, meshes


def recover(tri, output, cache=None):
    old, meshes = replay(tri, cache, output) if cache else recovery23.recover(tri, output)
    # Measure the additional candidate independently so it cannot change the old grid.
    rows = dict(old["candidates"])
    try:
        mesh, genus = smooth24.recover(tri, output / "smooth")
        score = scan.compare(tri, {"smooth": mesh}, 64)["smooth"]
        rows["smooth"] = dict(genus=genus, **score)
        meshes["smooth"] = mesh
    except OSError:
        raise
    except Exception as exc:
        # Native OCCT failures include exceptions outside the Python ValueError hierarchy.
        rows["smooth"] = dict(failure=f"{type(exc).__name__}: {exc}"[:240])
    choice = recovery23.select(rows, old["source_genus"])
    report = dict(
        source_genus=old["source_genus"],
        previous=old["candidate"],
        candidate=choice,
        action="propose" if choice else "ask",
        review_required=True,
        candidates=rows,
    )
    write(output / "decision.json", report)
    return report, meshes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(recover(loft19.read(args.source), args.output)[0], indent=2))
