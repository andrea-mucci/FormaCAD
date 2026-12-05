"""Synthetic tests of adaptive recovery with measured missing and extra material."""

import argparse
import json
from pathlib import Path

import cadquery as cq
import numpy as np

from . import loft19 as loft, loft19_eval as measure, organic20 as fit
from .organic16 import write


def shell(kind):
    """Closed cup with an eccentric neck and either smooth or scalloped sections."""
    if kind not in ("neck", "petals"):
        raise ValueError("unknown fixture")
    angles = np.arange(96) * np.pi / 48
    z = np.linspace(0, 40, 41)

    def ring(h, inside):
        r = 18 - 6 * np.exp(-(((h - 27) / 4) ** 2)) + 0.045 * h
        if kind == "petals":
            r += 1.6 * np.cos(5 * angles + 0.02 * h)
        r -= 0.85 if inside else 0
        return np.column_stack(
            [r * np.cos(angles) + 0.06 * h, r * np.sin(angles), np.full_like(angles, h)]
        )

    outer = [ring(h, False) for h in z]
    inner = [ring(h, True) for h in z[:1:-1]]
    rings = [*outer, *inner]
    faces = []
    for a, b in zip(rings, rings[1:]):
        for i in range(len(a)):
            j = (i + 1) % len(a)
            faces.extend([[a[i], a[j], b[j]], [a[i], b[j], b[i]]])
    for p in [outer[0][::-1], inner[-1]]:
        center = p.mean(0)
        faces.extend([[center, p[i - 1], p[i]] for i in range(len(p))])
    return np.array(faces)


def benchmark(out, native):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for kind in ("neck", "petals"):
        t = shell(kind)
        shapes = {}
        checks = {}
        for name, fn in [("gen19", loft.fit), ("gen20", fit.fit)]:
            r = fn(t, sections=9, sides=32)
            root = out / kind / name
            checks[name] = dict(
                method=r["source"]["sampling"],
                levels=len(r["levels"]),
                **loft.export(r, root, native),
            )
            shapes[name] = measure.triangles(cq.importers.importStep(str(root / "part.step")).val())
        scores = measure.compare(measure.source_frame(t, r), shapes, 160)
        rows.append(dict(kind=kind, checks=checks, scores=scores))
    report = dict(
        scope="Project-generated shape approximations on a common 160 by 160 scanline grid. Both methods request nine sections and 32 sides. The adaptive circle branch can use more levels.",
        rows=rows,
    )
    write(out / "results.json", report)
    return report


def compare_exports(source, folders):
    """Compare trusted local exports in a common source frame."""
    t = loft.read(source)
    candidates = {}
    for i, folder in enumerate(folders):
        r = json.loads((folder / "recipe.json").read_text())
        loft.validate(r)
        s = r["source"]
        order = s["local_order"]
        if sorted(order) != [0, 1, 2]:
            raise ValueError("invalid source permutation")
        checks = json.loads((folder / "checks.json").read_text())
        mesh = measure.triangles(loft.reopen(folder / "part.step", checks["volume_mm3"]))
        candidates[str(i)] = (mesh + np.asarray(s["origin_in_permuted_mm"]))[
            :, :, np.argsort(order)
        ]
    return {str(n): measure.compare(t, candidates, n) for n in (160, 320)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--fits", type=Path, nargs="+")
    args = parser.parse_args()
    if args.source or args.fits:
        if not (args.source and args.fits) or args.native:
            parser.error("supply both --source and --fits without --native for a comparison")
        scores = compare_exports(args.source, args.fits)
        args.output.mkdir(parents=True, exist_ok=False)
        write(args.output / "comparison.json", scores)
        print(json.dumps(scores, indent=2))
    else:
        print(json.dumps(benchmark(args.output, args.native), indent=2))
