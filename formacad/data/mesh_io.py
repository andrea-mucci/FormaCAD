"""Bounded triangle readers and deterministic millimetre-space surface targets."""

from hashlib import sha256
import re

import numpy as np

MAX_FACES = 150_000
BINARY_LIMIT = 300_000
SIDE = 64


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def xyz(parts):
    check(len(parts) == 3, "expected three coordinates")
    try:
        return [float(x) for x in parts]
    except ValueError:
        raise ValueError("invalid coordinate") from None


def obj(text):
    vertices, triangles = [], []
    for line in text.splitlines():
        tokens = line.partition("#")[0].split()
        if not tokens:
            continue
        op, *args = tokens
        if op == "v":
            check(len(vertices) < 3 * MAX_FACES, "vertex limit")
            vertices.append(xyz(args))
        elif op == "f":
            check(
                len(args) == 3 and len(triangles) < MAX_FACES,
                "expected triangular faces within limit",
            )
            face = []
            for arg in args:
                check(
                    re.fullmatch(r"[1-9][0-9]{0,8}(?:/(?:[0-9]+)?(?:/[0-9]+)?)?", arg),
                    "unsupported face index",
                )
                i = int(arg.split("/")[0])
                check(i <= len(vertices), "missing vertex")
                face.append(vertices[i - 1])
            triangles.append(face)
        else:
            check(op in ("vn", "vt", "o", "g", "s"), "unsupported OBJ statement")
    return np.asarray(triangles, dtype=float)


def ascii_stl(text):
    lines = iter(x.split() for x in text.splitlines() if x.strip())
    check(next(lines, [])[:1] == ["solid"], "expected ASCII STL solid")
    triangles = []
    for line in lines:
        if line[0] == "endsolid":
            check(next(lines, None) is None, "expected one STL solid")
            return np.asarray(triangles, dtype=float)
        check(
            len(triangles) < MAX_FACES and line[:2] == ["facet", "normal"],
            "invalid or excessive facets",
        )
        xyz(line[2:])
        check(next(lines, []) == ["outer", "loop"], "missing outer loop")
        face = []
        for _ in range(3):
            vertex = next(lines, [])
            check(vertex[:1] == ["vertex"], "missing STL vertex")
            face.append(xyz(vertex[1:]))
        check(
            next(lines, []) == ["endloop"] and next(lines, []) == ["endfacet"],
            "incomplete STL facet",
        )
        triangles.append(face)
    raise ValueError("missing endsolid")


def read_mesh(raw, suffix, *, binary_limit=MAX_FACES):
    if suffix == ".stl" and len(raw) >= 84:
        n = int.from_bytes(raw[80:84], "little")
        if len(raw) == 84 + 50 * n:
            check(n <= binary_limit <= BINARY_LIMIT, "facet limit")
            dtype = np.dtype(
                [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
            )
            return np.frombuffer(raw, dtype=dtype, offset=84)["vertices"].astype(float)
    check(suffix in (".obj", ".stl"), "unsupported mesh format")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeError:
        raise ValueError("invalid mesh encoding or binary STL length") from None
    return obj(text) if suffix == ".obj" else ascii_stl(text)


def topology(faces, n_vertices):
    # Each directed edge has exactly one reverse. The successor around every
    # vertex must form one cycle. This also rejects two shells pinched at a point.
    reverse = {}
    around = [{} for _ in range(n_vertices)]
    adjacency = [[] for _ in faces]
    for i, (a, b, c) in enumerate(faces.tolist()):
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            check((u, v) not in reverse, "duplicate edge or inconsistent winding")
            reverse[u, v] = i
            around[u][v] = w
            if (v, u) in reverse:
                j = reverse[v, u]
                adjacency[i].append(j)
                adjacency[j].append(i)
    check(all(len(edges) == 3 for edges in adjacency), "open mesh")
    for fan in around:
        start = v = next(iter(fan))
        while v in fan:
            v = fan.pop(v)
        check(v == start and not fan, "nonmanifold vertex")
    visited = set()
    todo = [0]
    while todo:
        i = todo.pop()
        if i not in visited:
            visited.add(i)
            todo.extend(adjacency[i])
    check(len(visited) == len(faces), "separate connected components")


def inspect(tri, *, limit=MAX_FACES):
    check(
        tri.ndim == 3 and tri.shape[1:] == (3, 3) and 4 <= len(tri) <= limit <= BINARY_LIMIT,
        "invalid triangle count",
    )
    check(np.isfinite(tri).all() and np.max(np.abs(tri)) <= 1e6, "invalid or excessive coordinates")
    vertices, index = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    faces = index.reshape(-1, 3)
    low, high = vertices.min(0), vertices.max(0)
    extent = high - low
    check(np.min(extent) > 1e-6, "flat or tiny mesh")
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    double = np.linalg.norm(cross, axis=1)
    check(np.all(double > extent.max() ** 2 * 1e-14), "degenerate triangle")
    check(len(np.unique(np.sort(faces, axis=1), axis=0)) == len(faces), "duplicate triangle")
    topology(faces, len(vertices))
    volume = float(np.einsum("ij,ij->", tri[:, 0] - low, cross) / 6)
    check(volume > 0, "inward winding or nonpositive volume")
    # Normalize before sorting. Vertex and face order can differ across exports.
    quant = np.rint((tri - low) / extent.max() * 1e6).astype("<i8")
    canonical = np.sort(
        np.sort(quant.view("V24").reshape(-1, 3), axis=1).copy().view("V72").ravel()
    )
    meta = dict(
        vertices=len(vertices),
        faces=len(faces),
        extent_mm=extent.tolist(),
        center_mm=((low + high) / 2).tolist(),
        area_mm2=float(double.sum() / 2),
        volume_mm3=volume,
        normalized_sha256=sha256(canonical.tobytes()).hexdigest(),
    )
    return meta, cross / double[:, None], double / double.sum()


def depth_views(tri, meta, resolution=SIDE):
    """Frontmost signed distance from box center, measured along +X, +Y, +Z.
    Camera looks down each positive axis. Rows increase along the second projected axis.
    """
    check(type(resolution) is int and resolution in (64, 128), "unsupported ray grid")
    centered = tri - np.array(meta["center_mm"])
    pitch = max(meta["extent_mm"]) / (resolution - 2)
    depth = np.full((3, resolution, resolution), -np.inf)
    budget = 20_000_000 * (resolution // SIDE) ** 2
    for axis, plane in enumerate(depth):
        # Bound intermediate allocations even when many triangles span the entire image.
        for start in range(0, len(centered), 64):
            projected = np.roll(centered[start : start + 64], -(axis + 1), axis=2)
            projected[:, :, :2] = projected[:, :, :2] / pitch + (resolution - 1) / 2
            first, second, third = projected.transpose(1, 0, 2)
            x, y, z = first.T
            a, b, c = (second - first).T
            d, e, f = (third - first).T
            det = a * e - b * d
            lo = np.ceil(projected[:, :, :2].min(1)).astype(int).clip(0, resolution)
            hi = (np.floor(projected[:, :, :2].max(1)).astype(int) + 1).clip(0, resolution)
            size = hi - lo
            count = size.prod(1)
            count[np.abs(det) < 1e-14] = 0
            total = int(count.sum())
            budget -= total
            check(budget >= 0, "depth raster work limit")
            if not total:
                continue
            # Flatten each bounding rectangle in row order, retaining its triangle index.
            i = np.repeat(np.arange(len(count)), count)
            offset = np.arange(total) - (count.cumsum() - count)[i]
            col = lo[i, 0] + offset % size[i, 0]
            row = lo[i, 1] + offset // size[i, 0]
            dx, dy = col - x[i], row - y[i]
            u = (dx * e[i] - dy * d[i]) / det[i]
            v = (dy * a[i] - dx * b[i]) / det[i]
            inside = (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1 + 1e-10)
            values = z[i] + u * c[i] + v * f[i]
            np.maximum.at(plane, (row[inside], col[inside]), values[inside])
        check(np.isfinite(plane).any(), "empty depth view at current resolution")
    mask = np.isfinite(depth)
    return np.where(mask, depth, 0).astype("<f4"), mask, float(pitch)


def targets(tri, n=2048, *, limit=MAX_FACES):
    check(type(n) is int and 16 <= n <= 65536, "sample count outside limits")
    meta, normals, p = inspect(tri, limit=limit)
    rng = np.random.default_rng(16)
    indices = rng.choice(len(tri), size=n, p=p)
    u, v = rng.random((2, n, 1))
    r = np.sqrt(u)
    a, b, c = tri[indices].transpose(1, 0, 2)
    points = (1 - r) * a + r * (1 - v) * b + r * v * c
    depth, mask, pitch = depth_views(tri, meta)
    arrays = dict(
        points_mm=points.astype("<f4"),
        normals=normals[indices].astype("<f4"),
        depth_mm=depth,
        mask=mask,
        center_mm=np.array(meta["center_mm"], dtype="<f8"),
        pitch_mm=np.array(pitch, dtype="<f8"),
    )
    return meta, arrays


def large_worker():
    """Read a bounded binary STL from stdin in a separate Linux process."""
    import json
    import resource
    import sys

    for kind, cap in [
        (resource.RLIMIT_AS, 1024**3),
        (resource.RLIMIT_CPU, 60),
        (resource.RLIMIT_CORE, 0),
    ]:
        soft, hard = resource.getrlimit(kind)
        ceiling = min([cap] + [x for x in (soft, hard) if x != resource.RLIM_INFINITY])
        resource.setrlimit(kind, (ceiling, ceiling))
    output, scale, samples, limit = sys.argv[1:]
    raw = sys.stdin.buffer.read(84 + 50 * BINARY_LIMIT + 1)
    check(
        len(raw) >= 84 and len(raw) == 84 + 50 * int.from_bytes(raw[80:84], "little"),
        "expected binary STL",
    )
    tri = read_mesh(raw, ".stl", binary_limit=int(limit)) * float(scale)
    meta, arrays = targets(tri, int(samples), limit=int(limit))
    with open(output, "xb") as stream:
        np.savez_compressed(stream, **arrays)
    print(json.dumps(meta, allow_nan=False))


if __name__ == "__main__":
    import sys

    try:
        large_worker()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
