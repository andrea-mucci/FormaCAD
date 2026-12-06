"""Full-mesh recovery with a topology check and an independent scoring grid."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

import formacad.kernel.loft as loft_module
import formacad.eval.loft_scores as loft_scores_module
import formacad.data.edit_sources as edit_sources_module
import formacad.kernel.edit_sections as edit_sections_module
from formacad.data.sources import write
from formacad.data.mesh_io import BINARY_LIMIT, check, inspect


def source_genus(tri):
    meta, _, _ = inspect(tri, limit=BINARY_LIMIT)
    # One closed, connected, orientable triangular shell has E = 3F/2.
    return int(1 - (meta["vertices"] - len(tri) // 2) // 2)


def build(tri, folder, method):
    import cadquery as cq

    if method == "loft":
        recipe = edit_sources_module.fit(tri, axis="z", sections=13, sides=32)
        loft_module.export(recipe, folder)
        shape = cq.importers.importStep(str(folder / "part.step")).val()
        return shape, edit_sections_module.world(folder)
    import formacad.kernel.sections as sections_module

    check(method == "layers", "unknown recovery method")
    recipe = sections_module.extract(tri, layers=8)
    folder.mkdir()
    write(folder / "recipe.json", recipe)
    shape = sections_module.export(recipe, folder / "part.step")
    return shape, loft_scores_module.triangles(shape)


def select(candidates, genus):
    eligible = [
        k for k, r in candidates.items() if r.get("genus") == genus and r.get("iou", 0) >= 0.65
    ]
    return max(eligible, key=lambda k: (candidates[k]["iou"], k == "loft"), default=None)


def recover(tri, output, weights=None):
    import formacad.kernel.sections as sections_module

    g = source_genus(tri)
    output.mkdir(parents=True)
    rows, meshes = {}, {}
    for name in ("loft", "layers"):
        try:
            shape, mesh = build(tri, output / name, name)
            rows[name] = dict(genus=sections_module.genus(shape))
            meshes[name] = mesh
        except OSError:
            raise
        except Exception as exc:
            # OCCT raises several native exception classes. Keep failed candidates visible.
            rows[name] = dict(failure=f"{type(exc).__name__}: {exc}"[:240])
    if meshes:
        for name, score in loft_scores_module.compare(tri, meshes, 64).items():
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
        import formacad.inspect.topology as topology_module

        prediction = np.asarray(
            topology_module.predict(topology_module.load(weights), tri)
        ).tolist()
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
    print(json.dumps(recover(loft_module.read(a.source), a.output, a.weights)[0], indent=2))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "loft19": "loft_module",
        "scan": "loft_scores_module",
        "organic20": "edit_sources_module",
        "sections20": "edit_sections_module",
    },
)
