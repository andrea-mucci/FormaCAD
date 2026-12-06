"""Reconstruct a review candidate from registered sensors without a reference mesh."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage as ndi

import formacad.cli.topology_generation as topology_generation_module
import formacad.eval.loft_scores as loft_scores_module
import formacad.data.observations as observations_module
import formacad.kernel.sections as sections_module
import formacad.inspect.topology as topology_module
from formacad.data.sources import write
from formacad.data.mesh_io import check


def signature(mask):
    return (ndi.label(mask)[1], ndi.label(~np.pad(mask, 1), np.ones((3, 3)))[1] - 1)


def tunnels(stack):
    """Euler inclusion/exclusion for face contacts, assuming a single shell.

    Point contacts do not join material. CAD checks reject non-manifold results
    and enclosed cavities, where this single-shell estimate need not apply.
    """
    check(ndi.label(stack)[1] == 1, "disconnected stack")

    def chi(mask):
        n, h = signature(mask)
        return n - h

    value = 1 - sum(map(chi, stack)) + sum(map(chi, stack[:-1] & stack[1:]))
    check(value >= 0, "incompatible stack characteristic")
    return value


def options(p, v, target):
    base = topology_generation_module.choose(p, v, None)
    seen = set()
    for raw in (topology_generation_module.choose(p, v, target), v, base, p, p & v, p | v):
        for mask in (raw, topology_generation_module.retain(raw, max(1, target[0]))):
            key = mask.tobytes()
            if not mask.any() or key in seen:
                continue
            seen.add(key)
            # Treat predicted counts as soft evidence. A hidden hole can
            # disappear in silhouettes and a sparse point scan can fragment.
            mismatch = sum(
                abs(a - b) for a, b in zip(topology_module.counts(mask), target, strict=True)
            )
            cost = 0.55 * np.mean(mask != base) + 0.45 * np.mean(mask != v) + 0.065 * mismatch
            yield cost, mask


def stacks(points, views, profile):
    beam = [(0, [])]
    for p, v, target in zip(points, views, profile, strict=True):
        paths = []
        for local, mask in options(p, v, target):
            for cost, layers in beam:
                if layers and not (layers[-1] & mask).any():
                    continue
                change = np.mean(layers[-1] != mask) if layers else 0
                paths.append((cost + local + 0.12 * change, layers + [mask]))
        beam = sorted(paths, key=lambda x: x[0])[:32]
    # Also consider coherent single-sensor paths outside the beam.
    for layers in (views, points):
        beam.append((10, list(layers)))
    candidates = {}
    for cost, layers in beam:
        stack = np.asarray(layers)
        labels, n = ndi.label(stack)
        if not n:
            continue
        kept = labels == (1 + np.argmax(np.bincount(labels.ravel())[1:]))
        lost = int((stack ^ kept).sum())
        if lost > 0.08 * stack.sum() or not kept.any(axis=(1, 2)).all():
            continue
        score = cost + 8 * lost / stack.sum()
        key = kept.tobytes()
        if key not in candidates or score < candidates[key][0]:
            candidates[key] = (score, lost, kept)
    return sorted(candidates.values(), key=lambda x: x[0])


def polygon(stack, center, span, folder):
    expected = tunnels(stack)
    layers = [topology_generation_module.polygons(m, center, span) for m in stack]
    for mask, layer in zip(stack, layers, strict=True):
        check(signature(mask) == (len(layer), sum(len(r["holes"]) for r in layer)), "lost contour")
    recipe = dict(
        schema=sections_module.SCHEMA,
        layers=layers,
        levels_mm=(center[2] + span[2] * np.linspace(-0.5, 0.5, len(stack) + 1)).tolist(),
    )
    sections_module.validate(recipe)
    shape = sections_module.export(recipe, folder / "part.step")
    check(sections_module.genus(shape) == expected, "polygon changed tunnel count")
    mesh = loft_scores_module.triangles(shape)
    from formacad.kernel.spline import verify_sections

    verify_sections(mesh, recipe)
    write(folder / "recipe.json", recipe)
    return recipe, mesh, expected


def generate(arrays, profile, spline, output):
    import formacad.kernel.spline as spline_module

    points, normals, front, center, span = observations_module.frame(arrays)
    pred = np.asarray(profile)
    check(
        pred.shape == (8, 2) and pred.dtype.kind in "iu" and np.all((pred >= 0) & (pred <= 3)),
        "invalid profile",
    )
    output.mkdir(parents=True)
    report = dict(action="ask", review_required=True, predicted=pred.tolist(), rejections=[])
    meshes = {}
    candidates = stacks(
        topology_module.point_masks(points, normals), topology_module.view_masks(front), pred
    )
    for _, lost, stack in candidates[:4]:
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            try:
                recipe, mesh, g = polygon(stack, center, span, Path(tmp) / "polygon")
            except ValueError as exc:
                report["rejections"].append(str(exc)[:180])
                continue
            (Path(tmp) / "polygon").rename(output / "polygon")
            meshes["polygon"] = mesh
            decoded = [topology_module.counts(m) for m in stack]
            report.update(
                action="review",
                candidate="polygon",
                genus=g,
                discarded_cells=lost,
                decoded=decoded,
                disagreements=np.flatnonzero((pred != decoded).any(axis=1)).tolist(),
            )
            if spline is not None:
                try:
                    smooth, actual = spline_module.generate(
                        spline, arrays, recipe, Path(tmp) / "spline", expected_genus=g
                    )
                    check(actual == g, "spline changed tunnel count")
                except ValueError as exc:
                    report["spline_failure"] = str(exc)[:180]
                else:
                    (Path(tmp) / "spline").rename(output / "spline")
                    meshes["spline"] = smooth
                    report["candidate"] = "spline"
            break
    if not meshes:
        report["reason"] = (
            "No connected checked reconstruction. Supply more views or a complete mesh."
        )
    write(output / "decision.json", report)
    return report, meshes


if __name__ == "__main__":
    import formacad.models.adaptive as adaptive_module
    import formacad.kernel.spline as spline_module

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--attention", required=True, type=Path)
    parser.add_argument("--spline", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with np.load(args.input, allow_pickle=False) as src:
        arrays = dict(src)
    pred = adaptive_module.predict_registered(adaptive_module.load(args.attention), arrays)
    print(
        json.dumps(
            generate(
                arrays, pred, spline_module.load(args.spline) if args.spline else None, args.output
            )[0],
            indent=2,
        )
    )


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "old": "topology_generation_module",
        "scan": "loft_scores_module",
        "observations23": "observations_module",
        "cad": "sections_module",
        "top": "topology_module",
        "adaptive25": "adaptive_module",
        "spline25": "spline_module",
    },
)
