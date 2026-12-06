"""Recover an editable stack of planar extrusions from a complete closed mesh."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import cadquery as cq
import numpy as np

import formacad.kernel.loft as loft_module
import formacad.data.sources as sources_module
from formacad.kernel.loft_sections import area, corners, cross, inside, trace
from formacad.data.mesh_io import BINARY_LIMIT, check, inspect

SCHEMA = "formacad.sections23.v1"
MAX_LAYERS = 24
MAX_LOOPS = 16
MAX_POINTS = 1600


def boundaries(tri, count):
    """Anchor broad horizontal ledges, then divide the remaining spans proportionally."""
    z = tri[:, :, 2]
    lo, hi = z.min(), z.max()
    flat = tri[(z.min(1) == z.max(1)) & (z[:, 0] > lo) & (z[:, 0] < hi)]
    heights, idx = np.unique(flat[:, 0, 2], return_inverse=True)
    a, b, c = flat[:, 0, :2], flat[:, 1, :2], flat[:, 2, :2]
    order = np.argsort(-np.bincount(idx, weights=abs(cross(b - a, c - a))), kind="stable")
    anchors = [lo, hi]
    for z in heights[order]:
        if len(anchors) == count + 1:
            break
        if min(abs(z - np.array(anchors))) > (hi - lo) * 1e-5:
            anchors.append(z)
    anchors.sort()
    bins = np.ones(len(anchors) - 1, dtype=int)
    while bins.sum() < count:
        bins[np.argmax(np.diff(anchors) / bins)] += 1
    return [
        float(lo),
        *[
            float(x)
            for a, b, n in zip(anchors[:-1], anchors[1:], bins, strict=True)
            for x in np.linspace(a, b, n + 1)[1:]
        ],
    ]


def signed(p):
    return area(p - p[0])


def parents(loops):
    """Closest containing loop for disjoint simple boundaries."""
    sizes = [abs(signed(p)) for p in loops]
    return [
        min(
            (j for j, q in enumerate(loops) if sizes[j] > sizes[i] and inside(q, p[0])),
            key=sizes.__getitem__,
            default=None,
        )
        for i, p in enumerate(loops)
    ]


def extract(mesh, layers=12):
    check(type(layers) is int and 1 <= layers <= MAX_LAYERS, "invalid layer count")
    tri = np.asarray(getattr(mesh, "triangles", mesh), dtype=float)
    meta = inspect(tri, limit=BINARY_LIMIT)[0]
    v, idx = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    f = idx.reshape(-1, 3)
    low, high = v[f, 2].min(1), v[f, 2].max(1)
    levels = boundaries(tri, layers)
    recipe = dict(
        schema=SCHEMA,
        source_genus=1 - (meta["vertices"] - len(f) // 2) // 2,
        levels_mm=levels,
        layers=[],
    )
    for a, b in zip(levels, levels[1:]):
        z = (a + b) / 2
        if np.any(v[:, 2] == z):
            # Keep the probe off mesh vertices, including nearly coplanar subdivisions.
            z += min((b - a) * 0.001, (v[v[:, 2] > z, 2].min() - z) / 2)
        raw = trace(v, f[(low < z) & (high > z)], z, MAX_LOOPS)
        owner = parents(raw)
        rings = [
            corners(p, 32, tolerance=max(np.ptp(p, axis=0)) * 0.001, minimum=3).round(8)
            for p in raw
        ]
        check(owner == parents(rings), "simplification changed nesting")
        regions = []
        for i, p in enumerate(rings):
            positive = signed(p) > 0
            check(positive == (signed(raw[i]) > 0), "collapsed contour")
            parent = owner[i]
            check(positive == (parent is None or signed(rings[parent]) < 0), "invalid winding")
            if positive:
                regions.append(
                    dict(
                        outer=p.tolist(),
                        holes=[q[::-1].tolist() for j, q in enumerate(rings) if owner[j] == i],
                    )
                )
        recipe["layers"].append(regions)
    validate(recipe)
    return recipe


def _number(x):
    return type(x) in (float, int) and -1e6 <= x <= 1e6


def disjoint(loops):
    # Reject contacts as well as crossings. Adjacent edges share just one endpoint.
    p = np.concatenate(loops)
    q = np.concatenate([np.roll(r, -1, axis=0) for r in loops])
    nxt = np.concatenate(
        [
            np.roll(np.arange(len(r)) + offset, -1)
            for r, offset in zip(loops, np.cumsum([0] + list(map(len, loops[:-1]))), strict=True)
        ]
    )
    d = q - p
    check(np.all(np.linalg.norm(d, axis=1) > 1e-6), "tiny edge")
    check(not np.any((cross(d, d[nxt]) == 0) & ((d * d[nxt]).sum(1) < 0)), "backtracking edge")
    i, j = np.triu_indices(len(p), 1)
    lo, hi = np.minimum(p, q), np.maximum(p, q)
    possible = (nxt[i] != j) & (nxt[j] != i) & (lo[i] <= hi[j]).all(1) & (lo[j] <= hi[i]).all(1)
    i, j = i[possible], j[possible]

    def straddles(a, b):
        return cross(d[a], p[b] - p[a]) * cross(d[a], q[b] - p[a]) <= 0

    check(not np.any(straddles(i, j) & straddles(j, i)), "intersecting section edges")


def validate(recipe):
    check(isinstance(recipe, dict) and recipe.get("schema") == SCHEMA, "invalid recipe")
    levels, layers = recipe.get("levels_mm"), recipe.get("layers")
    check(type(layers) is list and 1 <= len(layers) <= MAX_LAYERS, "invalid layers")
    check(
        type(levels) is list
        and len(levels) == len(layers) + 1
        and all(map(_number, levels))
        and np.all(np.diff(levels) > 1e-6),
        "invalid heights",
    )
    count = 0
    for layer in layers:
        check(type(layer) is list and 1 <= len(layer) <= MAX_LOOPS, "invalid regions")
        rings, owners = [], []
        for region in layer:
            check(
                type(region) is dict
                and set(region) == {"outer", "holes"}
                and type(region["holes"]) is list
                and len(region["holes"]) < MAX_LOOPS,
                "invalid region",
            )
            outer = len(rings)
            for i, r in enumerate([region["outer"], *region["holes"]]):
                check(
                    type(r) is list
                    and 3 <= len(r) <= 64
                    and all(type(p) is list and len(p) == 2 and all(map(_number, p)) for p in r),
                    "invalid polygon",
                )
                count += len(r)
                check(count <= MAX_POINTS and len(rings) < MAX_LOOPS, "section complexity limit")
                rings.append(np.asarray(r, dtype=float))
                check(signed(rings[-1]) > 1e-10, "expected counterclockwise polygon")
                owners.append(outer if i else None)
        disjoint(rings)
        for parent, owner in zip(parents(rings), owners, strict=True):
            if owner is None:
                check(parent is None or owners[parent] is not None, "overlapping regions")
            else:
                check(parent == owner, "misplaced opening")


def genus(shape):
    """Euler characteristic of a single closed polyhedral shell, counting face holes."""
    check(len(shape.Solids()) == len(shape.Shells()) == 1, "expected one solid and one shell")
    chi = (
        len(shape.Vertices())
        - len(shape.Edges())
        + sum(2 - len(face.Wires()) for face in shape.Faces())
    )
    check(chi <= 2 and chi % 2 == 0, "invalid shell characteristic")
    return 1 - chi // 2


def checked(shape, volume):
    check(
        shape.isValid() and np.isclose(shape.Volume(), volume, rtol=1e-6, atol=1e-9),
        "invalid CAD or volume mismatch",
    )
    return genus(shape)


def build(recipe):
    validate(recipe)
    levels = recipe["levels_mm"]
    pieces = []
    volume = 0.0
    for i, layer in enumerate(recipe["layers"]):
        z, h = levels[i], levels[i + 1] - levels[i]
        for region in layer:
            wires = []
            for j, r in enumerate([region["outer"], *region["holes"]]):
                volume += (-1 if j else 1) * h * signed(np.asarray(r, dtype=float))
                wires.append(cq.Wire.makePolygon([(x, y, z) for x, y in r], close=True))
            pieces.append(cq.Solid.extrudeLinear(wires[0], wires[1:], (0, 0, h)))
    shape = pieces[0].fuse(*pieces[1:]).clean() if len(pieces) > 1 else pieces[0]
    checked(shape, volume)
    return shape


def export(recipe, path):
    """Return the checked reopened shape, publishing a new STEP only on success."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "part.step"
        try:
            shape = build(recipe)
            shape.exportStep(str(stage))
            actual = cq.importers.importStep(str(stage))
            check(len(actual.vals()) == 1, "multiple STEP roots")
            reopened = actual.val()
            check(checked(reopened, shape.Volume()) == genus(shape), "STEP changed genus")
        except OSError:
            raise
        except Exception as exc:
            raise ValueError(f"section reconstruction failed: {exc}") from exc
        stage.chmod(0o600)
        os.link(stage, path)
    return reopened


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="closed STL or OBJ, or edited recipe JSON")
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.source.suffix.lower() == ".json":
        recipe = json.loads(
            sources_module.blob(args.source.parent, args.source.name, 1024**2),
            object_pairs_hook=sources_module.unique,
        )
    else:
        recipe = extract(loft_module.read(args.source), args.layers)
    args.output.mkdir(parents=True, exist_ok=False)
    shape = export(recipe, args.output / "part.step")
    sources_module.write(args.output / "recipe.json", recipe)
    print(
        json.dumps(
            dict(
                source_genus=recipe.get("source_genus"),
                cad_genus=genus(shape),
                volume_mm3=shape.Volume(),
                review_required=True,
            )
        )
    )


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"loft19": "loft_module", "organic16": "sources_module"}
)
