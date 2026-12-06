"""Compare occupied material on identical deterministic scanlines in a shared frame."""

import argparse
import json
from pathlib import Path

import cadquery as cq
import numpy as np

import formacad.kernel.loft as loft_module
import formacad.kernel.revolve as revolve_module
from formacad.data.mesh_io import BINARY_LIMIT, check, targets
from formacad.data.sources import write


def triangles(shape):
    vertices, faces = shape.tessellate(0.01, 0.08)
    return np.asarray([v.toTuple() for v in vertices])[np.asarray(faces)]


def intercepts(t, z, ys):
    """X coordinates where a fixed Z plane and each Y scanline cross the surface."""
    if not len(t):
        return np.array([], int), np.array([])
    above = t[:, :, 2] > z
    change = np.roll(above, -1, axis=1).astype(int) - above
    i = np.arange(len(t))
    points = []
    for j in (change.argmin(1), change.argmax(1)):
        a, b = t[i, j], t[i, (j + 1) % 3]
        points.append(
            a[:, :2] + (b[:, :2] - a[:, :2]) * ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
        )
    a, b = points
    lo, hi = np.sort(np.searchsorted(ys, np.stack((a[:, 1], b[:, 1])), side="left"), axis=0)
    counts = hi - lo
    check(counts.sum() < 2000000, "scanline work limit")
    rows = np.repeat(i, counts)
    y = np.repeat(lo + counts - counts.cumsum(), counts) + np.arange(len(rows))
    a, b = a[rows], b[rows]
    x = a[:, 0] + (b[:, 0] - a[:, 0]) * (ys[y] - a[:, 1]) / (b[:, 1] - a[:, 1])
    check(not np.any(np.bincount(y) % 2), "unpaired surface crossings")
    return y, x


def compare(source, candidates, resolution=160):
    """Integrate interval overlap. Fractions use sampled source volume as denominator."""
    check(16 <= resolution <= 512 and candidates, "invalid scanline configuration")
    meshes = [source, *candidates.values()]
    bounds = [(t[:, :, 2].min(1), t[:, :, 2].max(1)) for t in meshes]
    low = np.min([t.min((0, 1)) for t in meshes], axis=0)
    high = np.max([t.max((0, 1)) for t in meshes], axis=0)
    dy, dz = (high - low)[1:] / resolution
    ys = low[1] + dy * (np.arange(resolution) + 0.471397)
    totals = np.zeros((len(candidates), 4))
    for z in low[2] + dz * (np.arange(resolution) + 0.537291):
        events = [intercepts(t[(a < z) & (z < b)], z, ys) for t, (a, b) in zip(meshes, bounds)]
        for k, (y, x) in enumerate(events[1:]):
            sy, sx = events[0]
            ids = np.r_[sy, y]
            xx = np.r_[sx, x]
            bits = np.r_[np.ones(len(sx), int), np.full(len(x), 2, int)]
            order = np.lexsort((xx, ids))
            # Each paired row resets XOR parity to zero before the next row.
            state = np.bitwise_xor.accumulate(bits[order])
            lengths = np.diff(xx[order], append=0.0)
            totals[k] += np.bincount(state, weights=lengths, minlength=4)
    result = {}
    for key, (_, missing, extra, common) in zip(candidates, totals * dy * dz):
        ref = missing + common
        check(ref > 0, "scanlines missed source")
        result[key] = dict(
            source_mm3=float(ref),
            missing_mm3=float(missing),
            extra_mm3=float(extra),
            missing_fraction=float(missing / ref),
            extra_fraction=float(extra / ref),
            iou=float(common / (ref + extra)),
        )
    return result


def source_frame(t, recipe):
    source = recipe["source"]
    return t[:, :, source["local_order"]] - source["origin_in_permuted_mm"]


def baseline_frame(t, fit):
    return t @ np.asarray(fit["basis_columns"]).T + fit["origin_mm"]


def fixture(kind):
    # Build analytic polygon rings independently from the fitter.
    n = 20
    a = np.arange(n) * 2 * np.pi / n

    def wire(z, scale, offset=0):
        return cq.Wire.makePolygon(
            [
                (
                    2 * z / 5 + offset + scale * (15 + z / 6) * np.cos(t),
                    scale * (10 - z / 12) * np.sin(t),
                    z,
                )
                for t in a
            ],
            close=True,
        )

    def lofted(z0, z1, scale, offset=0):
        return cq.Solid.makeLoft([wire(z, scale, offset) for z in [z0, z1]], ruled=True)

    shape = lofted(0, 24, 1)
    if kind == "cup":
        shape = shape.cut(lofted(4, 25, 0.6, 1))
    if kind == "through":
        shape = shape.cut(lofted(-1, 25, 0.35, -2))
    if kind == "sealed":
        shape = shape.cut(lofted(4, 18, 0.45))
    return np.round(triangles(shape), 9)


def benchmark(out, native=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for kind in ["solid", "cup", "through"]:
        t = fixture(kind)
        recipe = loft_module.fit(t, sections=5, sides=24)
        report = loft_module.export(recipe, out / kind, native)
        _, arr = targets(t, n=2048)
        baseline, frame = revolve_module.fit(arr["points_mm"])
        step = out / kind / "baseline.step"
        revolve_module.body(baseline).exportStep(str(step))
        ref = source_frame(t, recipe)
        models = {
            "gen18": source_frame(
                baseline_frame(triangles(cq.importers.importStep(str(step)).val()), frame), recipe
            ),
            "gen19": triangles(cq.importers.importStep(str(out / kind / "part.step")).val()),
        }
        rows.append(dict(kind=kind, checks=report, errors=compare(ref, models)))
    try:
        loft_module.fit(fixture("sealed"))
    except ValueError:
        pass
    else:
        raise AssertionError("sealed cavity must be refused")
    result = dict(
        scope="Synthetic shape recovery. Gen18 uses sampled points and Gen19 uses full triangles. Estimated volumes on 160 squared scanlines.",
        rows=rows,
        sealed_refused=True,
    )
    write(out / "results.json", result)
    return result


def compare_file(source, out, axis, sections, sides, native):
    tri = loft_module.read(source)
    recipe = loft_module.fit(tri, axis, sections, sides)
    report = loft_module.export(recipe, out, native)
    _, arrays = targets(tri, n=2048, limit=BINARY_LIMIT)
    prior, frame = revolve_module.fit(arrays["points_mm"], axis=axis)
    path = out / "baseline.step"
    revolve_module.body(prior).exportStep(str(path))
    reference = source_frame(tri, recipe)
    models = {
        "gen18": source_frame(
            baseline_frame(triangles(cq.importers.importStep(str(path)).val()), frame), recipe
        ),
        "gen19": triangles(cq.importers.importStep(str(out / "part.step")).val()),
    }
    result = dict(
        checks=report,
        baseline=frame,
        errors={str(n): compare(reference, models, n) for n in (160, 320)},
    )
    write(out / "comparison.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--axis", choices=list("xyz"), default="z")
    parser.add_argument("--sections", type=int, default=9)
    parser.add_argument("--sides", type=int, default=16)
    args = parser.parse_args()
    result = (
        compare_file(args.source, args.output, args.axis, args.sections, args.sides, args.native)
        if args.source
        else benchmark(args.output, args.native)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"loft": "loft_module", "revolve18": "revolve_module"})
