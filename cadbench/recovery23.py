"""Full-mesh recovery with a topology check and an independent scoring grid."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from . import loft19, loft19_eval as scan, organic20, sections20
from .organic16 import write
from .organic16_mesh import BINARY_LIMIT, check, inspect


def source_genus(tri):
    meta, _, _ = inspect(tri, limit=BINARY_LIMIT)
    # One closed, connected, orientable triangular shell has E = 3F/2.
    return int(1 - (meta["vertices"] - len(tri) // 2) // 2)


def build(tri, folder, method):
    import cadquery as cq

    if method == "loft":
        recipe = organic20.fit(tri, axis="z", sections=13, sides=32)
        loft19.export(recipe, folder)
        shape = cq.importers.importStep(str(folder / "part.step")).val()
        return shape, sections20.world(folder)
    from . import sections23

    check(method == "layers", "unknown recovery method")
    recipe = sections23.extract(tri, layers=8)
    folder.mkdir()
    write(folder / "recipe.json", recipe)
    shape = sections23.export(recipe, folder / "part.step")
    return shape, scan.triangles(shape)


def select(candidates, genus):
    eligible = [
        k for k, r in candidates.items() if r.get("genus") == genus and r.get("iou", 0) >= 0.65
    ]
    return max(eligible, key=lambda k: (candidates[k]["iou"], k == "loft"), default=None)


def recover(tri, output, weights=None):
    from . import sections23

    g = source_genus(tri)
    output.mkdir(parents=True)
    rows, meshes = {}, {}
    for name in ("loft", "layers"):
        try:
            shape, mesh = build(tri, output / name, name)
            rows[name] = dict(genus=sections23.genus(shape))
            meshes[name] = mesh
        except OSError:
            raise
        except Exception as exc:
            # OCCT raises several native exception classes. Keep failed candidates visible.
            rows[name] = dict(failure=f"{type(exc).__name__}: {exc}"[:240])
    if meshes:
        for name, score in scan.compare(tri, meshes, 64).items():
            rows[name].update(score)
    chosen = select(rows, g)
    report = dict(
        source_genus=g,
        candidates=rows,
        candidate=chosen,
        action="propose" if chosen else "ask",
        review_required=True,
    )
    if weights:
        from . import topology23 as t

        prediction = np.asarray(t.predict(t.load(weights), tri)).tolist()
        report["predicted_sections"] = prediction
        report["inspect_sections"] = [i for i, (n, h) in enumerate(prediction) if n != 1 or h > 1]
    write(output / "decision.json", report)
    return report, meshes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    os.umask(0o077)
    print(json.dumps(recover(loft19.read(a.source), a.output, a.weights)[0], indent=2))
