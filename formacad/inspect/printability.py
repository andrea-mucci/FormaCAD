"""Offline winding correction and six-direction FDM geometry screening."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from formacad.data.sources import blob, digest, LIMIT
from formacad.data.mesh_io import check, inspect, read_mesh, MAX_FACES


def orient(tri):
    """Flip triangles only. Reject open, disconnected, duplicate or ambiguous surfaces."""
    tri = np.asarray(tri, dtype=float)
    check(
        tri.ndim == 3
        and tri.shape[1:] == (3, 3)
        and 4 <= len(tri) <= MAX_FACES
        and np.isfinite(tri).all(),
        "invalid triangle array",
    )
    _, indices = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    edges = defaultdict(list)
    for i, (a, b, c) in enumerate(indices.reshape(-1, 3).tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            bucket = edges[min(u, v), max(u, v)]
            check(u != v and len(bucket) < 2, "degenerate or nonmanifold edge")
            bucket.append((i, u < v))
    neighbors = [[] for _ in tri]
    for pair in edges.values():
        check(len(pair) == 2, "open surface")
        (i, a), (j, b) = pair
        neighbors[i].append((j, a == b))
        neighbors[j].append((i, a == b))
    flips = {0: False}
    stack = [0]
    while stack:
        i = stack.pop()
        for j, different in neighbors[i]:
            value = flips[i] ^ different
            if j not in flips:
                flips[j] = value
                stack.append(j)
            check(flips[j] == value, "inconsistent orientation constraints")
    check(len(flips) == len(tri), "multiple components")
    mask = np.array([flips[i] for i in range(len(tri))])
    out = tri.copy()
    out[mask] = out[mask, ::-1]
    a, b, c = (out - out.min((0, 1))).transpose(1, 0, 2)
    if np.einsum("ij,ij->", a, np.cross(b, c)) < 0:
        mask = ~mask
        out = out[:, ::-1].copy()
    inspect(out)
    return out, int(mask.sum())


def screen(tri, bed, angle=45):
    bed = np.asarray(bed, dtype=float)
    check(
        bed.shape == (3,) and np.isfinite(bed).all() and (bed > 0).all(),
        "invalid rectangular build volume",
    )
    check(math.isfinite(angle) and 0 < angle < 90, "angle must be between zero and ninety degrees")
    meta, normals, weights = inspect(tri)
    area = weights * meta["area_mm2"]
    rows = []
    for axis in range(3):
        for sign in (1, -1):
            x = np.eye(3)[(axis + 1) % 3]
            z = np.eye(3)[axis] * sign
            y = np.cross(z, x)
            rotation = np.stack([x, y, z])
            heights = tri[:, :, axis] * sign
            contact = heights.max(1) <= heights.min() + 1e-6
            nz = normals @ z
            base = area[contact & (nz < 0)].sum()
            steep = (nz <= -math.cos(math.radians(angle)) + 1e-12) & ~contact
            extent = np.abs(rotation) @ meta["extent_mm"]
            if not (extent <= bed + 1e-7).all() and (extent[[1, 0, 2]] <= bed + 1e-7).all():
                rotation = np.stack([y, -x, z])
                extent = extent[[1, 0, 2]]
            shift = -(tri @ rotation.T).min((0, 1))
            rows.append(
                dict(
                    up=("+" if sign > 0 else "-") + "XYZ"[axis],
                    rotation=rotation.tolist(),
                    translation_mm=shift.tolist(),
                    extent_mm=extent.tolist(),
                    fits=bool((extent <= bed + 1e-7).all()),
                    flat_contact_mm2=float(base),
                    flagged_area_mm2=float(area[steep].sum()),
                    projected_sum_mm2=float(area[steep] @ (-nz[steep])),
                )
            )
    rows.sort(
        key=lambda x: (
            not x["fits"],
            x["flat_contact_mm2"] <= 0,
            x["projected_sum_mm2"],
            -x["flat_contact_mm2"],
            x["extent_mm"][2],
        )
    )
    eligible = [x for x in rows if x["fits"] and x["flat_contact_mm2"] > 0]
    return dict(
        geometry=meta,
        bed_mm=bed.tolist(),
        angle_from_horizontal_deg=angle,
        orientations=rows,
        suggested_up=eligible[0]["up"] if eligible else None,
        review_required=True,
        scope="Nominal mm. Projected areas can overlap. No support volume, strength, adhesion, self-intersection, wall thickness or slicer guarantee.",
    )


def obj(tri):
    vertices, index = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    return (
        "".join("v %.17g %.17g %.17g\n" % tuple(v) for v in vertices)
        + "".join("f %d %d %d\n" % tuple(f) for f in index.reshape(-1, 3) + 1)
    ).encode()


def run(source, out, bed, angle, repair):
    raw = blob(source.parent, source.name, LIMIT)
    tri = read_mesh(raw, source.suffix.lower())
    changed = 0
    if repair:
        tri, changed = orient(tri)
    report = screen(tri, bed, angle)
    report.update(source_sha256=digest(raw), flipped_triangles=changed)
    check(not out.exists(), "use a fresh output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)
        if repair:
            data = obj(tri)
            restored = read_mesh(data, ".obj")
            check(np.array_equal(restored, tri), "OBJ round trip changed triangles")
            inspect(restored)
            (root / "review.obj").write_bytes(data)
            report["review_sha256"] = digest(data)
        (root / "screen.json").write_text(json.dumps(report, indent=2) + "\n")
        root.rename(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--bed", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--angle", type=float, default=45)
    parser.add_argument("--repair-winding", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    print(json.dumps(run(a.source, a.output, a.bed, a.angle, a.repair_winding), indent=2))
