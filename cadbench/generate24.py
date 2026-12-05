"""Decode section topology into editable CAD using only registered observations."""

import argparse
import json
import os
import shutil
from pathlib import Path

import contourpy
import numpy as np
from scipy import ndimage as ndi

from . import observations23, sections23 as cad, topology23 as top, loft19_eval as scan
from .organic16 import write
from .organic16_mesh import check


def retain(mask, count, holes=False):
    # Preserve the largest supported regions. Three is a lower bound in the vocabulary.
    if count == 3:
        return mask
    labels, n = ndi.label(mask, np.ones((3, 3)) if holes else None)
    size = np.bincount(labels.ravel(), minlength=n + 1)
    keep = np.argsort(-size[1:], kind="stable")[:count] + 1
    return np.isin(labels, keep)


def choose(points, views, target):
    """Only remove or join evidence-backed regions. Never invent a missing hole."""
    base = ndi.binary_closing(np.pad(points, 1))[1:-1, 1:-1]
    if target is None:
        return base
    n, h = target
    candidates = [base, points, points & views, views]
    for mask in list(candidates):
        material = retain(mask, max(1, n))
        void = ndi.binary_fill_holes(material, structure=np.ones((3, 3))) & ~material
        candidates.append(material | (void & ~retain(void, h, True)))

    def cost(mask):
        mismatch = sum(abs(a - b) for a, b in zip(top.counts(mask), target, strict=True))
        return np.count_nonzero(mask != base) / mask.size + 0.06 * mismatch

    return min((m for m in candidates if m.any()), key=cost, default=base)


def polygons(mask, center, span):
    field = ndi.gaussian_filter(np.pad(mask.astype(float), 2), 0.55)
    # The sensor masks index X first. ContourPy indexes rows by Y.
    # Pixel centres in the normalized observation frame, including the two-pixel border.
    u = (np.arange(len(field)) - 1.5) / len(mask) - 0.5
    generator = contourpy.contour_generator(
        x=center[0] + span[0] * u, y=center[1] + span[1] * u, z=field.T, fill_type="OuterOffset"
    )
    paths, offsets = generator.filled(0.5, 2.0)
    regions = []
    for path, starts in zip(paths, offsets, strict=True):
        rings = []
        for start, end in zip(starts[:-1], starts[1:], strict=True):
            ring = cad.corners(
                path[start : end - 1], 20, tolerance=min(span[:2]) * 0.004, minimum=3
            )
            rings.append((ring if cad.signed(ring) > 0 else ring[::-1]).round(7).tolist())
        regions.append(dict(outer=rings[0], holes=rings[1:]))
    check(regions, "no measured contour")
    return regions


def decode(arrays, profile=None):
    points, normals, front, center, span = observations23.frame(arrays)
    if profile is not None:
        values = np.asarray(profile)
        check(
            values.shape == (8, 2)
            and values.dtype.kind in "iu"
            and ((values >= 0) & (values <= 3)).all(),
            "invalid section profile",
        )
    layers = []
    for i, (p, v) in enumerate(
        zip(top.point_masks(points, normals), top.view_masks(front), strict=True)
    ):
        mask = choose(p, v, None if profile is None else profile[i])
        layers.append(polygons(mask, center, span))
    levels = center[2] + span[2] * np.linspace(-0.5, 0.5, 9)
    recipe = dict(schema=cad.SCHEMA, layers=layers, levels_mm=levels.tolist())
    cad.validate(recipe)
    return recipe


def generate(arrays, profile, output, *, reuse=None):
    output.mkdir(parents=True)
    report = dict(action="review", review_required=True, predicted=profile)
    try:
        recipe = decode(arrays, profile)
        actual = [
            [min(3, len(layer)), min(3, sum(len(r["holes"]) for r in layer))]
            for layer in recipe["layers"]
        ]
        report.update(
            decoded=actual,
            disagreements=None
            if profile is None
            else [i for i in range(8) if actual[i] != list(profile[i])],
        )
        # Within a single benchmark case two policies may decode the identical recipe.
        key = json.dumps(recipe, sort_keys=True)
        if reuse is not None and key in reuse:
            src, mesh, genus = reuse[key]
            shutil.copyfile(src / "part.step", output / "part.step")
            report["identical_to"] = src.name
        else:
            shape = cad.export(recipe, output / "part.step")
            mesh = scan.triangles(shape)
            genus = cad.genus(shape)
            if reuse is not None:
                reuse[key] = (output, mesh, genus)
        report.update(genus=genus, step_reopened=True)
        write(output / "recipe.json", recipe)
    except ValueError as exc:
        report.update(action="ask", failure=str(exc)[:240])
        mesh = None
    write(output / "decision.json", report)
    return report, mesh


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--weights", type=Path, help="Unified checkpoint. Omit for the point baseline.")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    os.umask(0o077)
    with np.load(a.input, allow_pickle=False) as src:
        arrays = dict(src)
    profile = None
    if a.weights:
        from . import unified24

        profile = unified24.predict_registered(unified24.load(a.weights), arrays)
    print(json.dumps(generate(arrays, profile, a.output)[0], indent=2))
