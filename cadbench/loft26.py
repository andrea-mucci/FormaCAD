"""Construct editable periodic cubic surfaces through matched section profiles."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import cadquery as cq
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.Geom import Geom_BSplineSurface
from OCP.gp import gp_Pnt
from OCP.TColgp import TColgp_Array2OfPnt
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

from . import organic16 as o, sections23 as cad, spline25
from .organic16_mesh import check

SCHEMA = "formacad.loft26.v1"
COUNT = 20


def sample(ring):
    """Sample equal perimeter distances and solve for interpolating periodic poles."""
    points = np.asarray(ring, float)
    start = np.lexsort((points[:, 1], points[:, 0]))[0]
    points = np.roll(points, -start, axis=0)
    points = np.vstack((points, points[0]))
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    t = np.arange(COUNT) * distance[-1] / COUNT
    samples = np.column_stack([np.interp(t, distance, axis) for axis in points.T])
    eye = np.eye(COUNT)
    basis = (np.roll(eye, 1, 0) + 4 * eye + np.roll(eye, -1, 0)) / 6
    return np.linalg.solve(basis, samples)


def align(a, b):
    options = np.stack([np.roll(b, j, axis=0) for j in range(COUNT)])
    costs = np.mean((options - a) ** 2, axis=(1, 2))
    i = int(np.argmin(costs))
    return costs[i], options[i]


def match(previous, current):
    """Minimum cost one-to-one correspondence, constrained by hole count."""
    if sorted(map(len, previous)) != sorted(map(len, current)):
        return None
    costs = np.full((len(previous), len(current)), np.inf)
    candidates = {}
    for i, left in enumerate(previous):
        for j, right in enumerate(current):
            if len(left) != len(right):
                continue
            cost, outer = align(left[0], right[0])
            result = [outer]
            if len(left) > 1:
                pairs = [[align(a, b) for b in right[1:]] for a in left[1:]]
                matrix = np.array([[v[0] for v in row] for row in pairs])
                for u, v in zip(*linear_sum_assignment(matrix), strict=True):
                    cost += matrix[u, v]
                    result.append(pairs[u][v][1])
            costs[i, j] = cost
            candidates[i, j] = result
    return [candidates[i, j] for i, j in zip(*linear_sum_assignment(costs), strict=True)]


def runs(layers):
    group = []
    for layer in layers:
        current = [[sample(r) for r in [region["outer"], *region["holes"]]] for region in layer]
        if group:
            matched = match(group[-1], current)
            if matched is None:
                yield group
                group = []
            else:
                current = matched
        group.append(current)
    yield group


def array(kind, values):
    result = kind(1, len(values))
    for i, v in enumerate(values, 1):
        result.SetValue(i, v)
    return result


def wall(levels, profiles):
    """Periodic in perimeter, shape-preserving cubic Hermite along physical height."""
    z = np.r_[levels[0], (levels[:-1] + levels[1:]) / 2, levels[-1]]
    p = np.stack([profiles[0], *profiles, profiles[-1]])
    spline = PchipInterpolator(z, p, axis=0)
    slopes = spline.derivative()(z)
    poles = [(z[0], p[0])]
    volume = 0.0
    nodes, weights = np.polynomial.legendre.leggauss(4)
    for i, h in enumerate(np.diff(z)):
        # Hermite endpoint values and derivatives give cubic Bezier poles.
        poles.extend(
            [
                (z[i] + h / 3, p[i] + slopes[i] * h / 3),
                (z[i + 1] - h / 3, p[i + 1] - slopes[i + 1] * h / 3),
                (z[i + 1], p[i + 1]),
            ]
        )
        # Section area is degree six in height. Four Gauss points integrate it exactly.
        for t, w in zip(nodes, weights, strict=True):
            area = spline25.area(spline(z[i] + (t + 1) * h / 2))
            check(area > 0, "collapsed loft section")
            volume += w * h * area / 2
    grid = TColgp_Array2OfPnt(1, COUNT, 1, len(poles))
    for j, (height, ring) in enumerate(poles, 1):
        for i, (x, y) in enumerate(ring, 1):
            grid.SetValue(i, j, gp_Pnt(x, y, height))
    surface = Geom_BSplineSurface(
        grid,
        array(TColStd_Array1OfReal, list(map(float, range(COUNT + 1)))),
        array(TColStd_Array1OfReal, z.tolist()),
        array(TColStd_Array1OfInteger, [1] * (COUNT + 1)),
        array(TColStd_Array1OfInteger, [4] + [3] * (len(z) - 2) + [4]),
        3,
        3,
        True,
        False,
    )
    face = cq.Face(BRepBuilderAPI_MakeFace(surface, 1e-7).Face())
    ends = []
    for height in z[[0, -1]]:
        edges = [e for e in face.Edges() if all(abs(v.Z - height) < 1e-6 for v in e.Vertices())]
        ends.append(cq.Wire.assembleEdges(edges))
    return face, ends, float(volume)


def piece(levels, regions):
    faces = []
    caps = [[], []]
    volume = 0.0
    for j, profiles in enumerate(zip(*regions, strict=True)):
        face, ends, v = wall(levels, profiles)
        volume += v if j == 0 else -v
        faces.append(face)
        for cap, end in zip(caps, ends, strict=True):
            cap.append(end)
    faces.extend(cq.Face.makeFromWires(cap[0], cap[1:]) for cap in caps)
    solid = cq.Solid.makeSolid(cq.Shell.makeShell(faces))
    check(solid.isValid() and volume > 0, "invalid loft piece")
    return solid, volume


def build(recipe):
    check(type(recipe) is dict and recipe.get("schema") == SCHEMA, "invalid loft recipe")
    cad.validate(dict(recipe, schema=cad.SCHEMA))
    g = recipe.get("expected_genus")
    check(type(g) is int and g >= 0, "invalid expected tunnel count")
    levels = np.asarray(recipe["levels_mm"], float)
    layers = recipe["layers"]
    check(sum(1 + len(r["holes"]) for layer in layers for r in layer) <= 48, "loft work limit")
    pieces = []
    volume = 0.0
    lengths = []
    start = 0
    for group in runs(layers):
        end = start + len(group)
        lengths.append(len(group))
        for regions in zip(*group, strict=True):
            part, v = piece(levels[start : end + 1], regions)
            volume += v
            pieces.append(part)
        start = end
    shape = pieces[0] if len(pieces) == 1 else pieces[0].fuse(*pieces[1:])
    check(shape.isValid() and cad.genus(shape) == g, "invalid loft fusion or changed tunnel count")
    return shape, volume, lengths


def tessellate(actual):
    # STEP can give the two representations of a periodic seam coordinates
    # separated by roundoff. Join only numerically coincident edge endpoints.
    vertices, faces = actual.tessellate(0.01, 0.13)
    points = np.asarray([v.toTuple() for v in vertices])
    radius = min(1e-7, 1e-9 * np.ptp(points, axis=0).max())
    parent = np.arange(len(points))
    for i, j in cKDTree(points).query_pairs(radius):
        while parent[i] != i:
            i = parent[i]
        while parent[j] != j:
            j = parent[j]
        parent[max(i, j)] = min(i, j)
    while np.any(parent != parent[parent]):
        parent = parent[parent]
    ids = parent[np.asarray(faces)]
    other = np.roll(ids, -1, axis=1)
    check(np.all(ids != other), "collapsed mesh edge")
    edges = ids * len(points) + other
    reversed_edges = other * len(points) + ids
    check(
        np.unique(edges).size == ids.size
        and np.array_equal(np.sort(edges.ravel()), np.sort(reversed_edges.ravel())),
        "open or nonmanifold tessellation",
    )
    return points[ids]


def verify_sections(mesh, recipe):
    vertices, index = np.unique(mesh.reshape(-1, 3), axis=0, return_inverse=True)
    faces = index.reshape(-1, 3)
    low, high = mesh[:, :, 2].min(1), mesh[:, :, 2].max(1)
    heights = vertices[:, 2]
    for i, layer in enumerate(recipe["layers"]):
        a, b = recipe["levels_mm"][i : i + 2]
        # Avoid probes at a tessellation vertex, including vertices separated
        # by only one floating-point step near the exact midpoint.
        for fraction in (0.25, 0.5, 0.75):
            mid = a + fraction * (b - a)
            epsilon = (b - a) * 1e-5
            near = heights[np.abs(heights - mid) < epsilon]
            bounds = np.unique(np.r_[mid - epsilon, near, mid + epsilon])
            j = np.argmax(np.diff(bounds))
            z = (bounds[j] + bounds[j + 1]) / 2
            check(not np.any(heights == z), "insufficient section precision")
            loops = cad.trace(vertices, faces[(low < z) & (z < high)], z, limit=cad.MAX_LOOPS)
            owners = cad.parents(loops)
            actual = sorted(owners.count(k) for k, ring in enumerate(loops) if cad.signed(ring) > 0)
            expected = sorted(len(r["holes"]) for r in layer)
            check(
                actual == expected and len(loops) == len(layer) + sum(expected),
                "changed section topology",
            )


def export(recipe, folder):
    folder = Path(folder)
    check(not folder.exists(), "choose a fresh loft destination")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "cad"
        stage.mkdir()
        try:
            shape, volume, lengths = build(recipe)
            g = recipe["expected_genus"]
            path = stage / "part.step"
            shape.exportStep(str(path))
            imported = cq.importers.importStep(str(path))
            check(len(imported.vals()) == 1, "multiple STEP roots")
            actual = imported.val()
            check(
                actual.isValid() and cad.genus(actual) == g, "invalid STEP or changed tunnel count"
            )
            mesh = tessellate(actual)
            check(
                np.isclose(spline25.measured(mesh), volume, rtol=0.005, atol=1e-10),
                "STEP volume mismatch",
            )
            verify_sections(mesh, recipe)
        except OSError:
            raise
        except Exception as exc:
            raise ValueError(f"loft reconstruction rejected: {exc}") from exc
        o.write(stage / "recipe.json", recipe)
        o.write(
            stage / "checks.json",
            dict(
                genus=g,
                run_lengths=lengths,
                volume_mm3=volume,
                step_reopened=True,
                section_counts_checked=True,
                review_required=True,
            ),
        )
        stage.rename(folder)
    return mesh, g


def generate(recipe, folder, expected_genus):
    cad.validate(recipe)
    return export(dict(recipe, schema=SCHEMA, expected_genus=expected_genus), folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--genus", type=int, help="Expected tunnel count when converting a polygon recipe"
    )
    args = parser.parse_args()
    os.umask(0o077)
    recipe = json.loads(
        o.blob(args.recipe.parent, args.recipe.name, 1024**2), object_pairs_hook=o.unique
    )
    if args.genus is None:
        export(recipe, args.output)
    else:
        generate(recipe, args.output, args.genus)
