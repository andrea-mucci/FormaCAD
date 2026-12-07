"""Generate periodic cubic B-spline poles from oriented samples and measured section polygons."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile

import cadquery as cq
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

import formacad.eval.loft_scores as loft_scores_module
import formacad.kernel.loft_sections as loft_sections_module
import formacad.data.sources as sources_module
import formacad.kernel.sections as sections_module
from formacad.data.mesh_io import check

SCHEMA = "formacad.spline25.v1"
N = 20


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(12, 32, 3, padding=1, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(32, 24, 3, padding=1, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(24, 1, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        return 0.55 * self.net(x.transpose(1, 2)).squeeze(1)


def load(path):
    s = torch.load(path, map_location="cpu", weights_only=True)
    check(s.get("schema") == SCHEMA and s.get("poles") == N, "invalid spline checkpoint")
    model = Model()
    model.load_state_dict(s["model"])
    return model.eval()


def sample(ring):
    p = np.asarray(ring, float)
    closed = np.vstack([p, p[0]])
    distance = np.r_[0, np.linalg.norm(np.diff(closed, axis=0), axis=1).cumsum()]
    step = distance[-1] / N
    q = np.column_stack([np.interp(np.arange(N) * step, distance, a) for a in closed.T])
    return q, step


def contours(recipe):
    levels = recipe["levels_mm"]
    for i, layer in enumerate(recipe["layers"]):
        for region in layer:
            for j, r in enumerate([region["outer"], *region["holes"]]):
                yield i, (levels[i] + levels[i + 1]) / 2, r, bool(j)


def features(arrays, recipe):
    sections_module.validate(recipe)
    check(
        len(recipe["layers"]) <= 8 and sum(1 for _ in contours(recipe)) <= 32, "spline work limit"
    )
    p, n = (np.asarray(arrays[k], float) for k in ("points_mm", "normals"))
    check(
        p.ndim == 2
        and p.shape == n.shape
        and p.shape[1] == 3
        and 16 <= len(p) <= 65536
        and np.isfinite(p).all()
        and np.isfinite(n).all(),
        "expected oriented samples",
    )
    length = np.linalg.norm(n, axis=1, keepdims=True)
    check((length > 1e-8).all(), "missing normal")
    n = n / length
    tree = cKDTree(p)
    inputs = []
    frames = []
    for _, z, r, hole in contours(recipe):
        q, step = sample(r)
        left, right = np.roll(q, 1, axis=0) - q, np.roll(q, -1, axis=0) - q
        tangent = right - left
        normal = tangent[:, ::-1] * [1, -1]
        normal /= np.maximum(1e-9, np.linalg.norm(normal, axis=1, keepdims=True))
        query = np.column_stack([q, np.full(N, z)])
        d, idx = tree.query(query, k=16)
        a = n[idx]
        alignment = (a[:, :, :2] * normal[:, None]).sum(-1)
        residual = ((p[idx] - query[:, None]) * a).sum(-1) / step
        valid = alignment * (-1 if hole else 1) > 0.45
        offset = np.clip(residual / np.where(valid, alignment, 1), -1, 1)
        w = valid / (0.1 + (d / step) ** 2)
        w /= np.maximum(1e-9, w.sum(1, keepdims=True))
        mean = (w * offset).sum(1)
        x = np.column_stack(
            [
                mean,
                (w * (offset - mean[:, None]) ** 2).sum(1) ** 0.5,
                valid.mean(1),
                (w * alignment).sum(1),
                (w * a[:, :, 2]).sum(1),
                np.minimum(3, d[:, 0] / step),
                np.minimum(4, d[:, -1] / step),
                hole * np.ones(N),
                np.linalg.norm(left, axis=1) / step,
                np.linalg.norm(right, axis=1) / step,
                ((left + right) * normal).sum(1) / step,
                (w * abs(a[:, :, 2])).sum(1),
            ]
        )
        inputs.append(x)
        frames.append((q, step, normal))
    return np.asarray(inputs, np.float32), frames


@torch.inference_mode()
def predict(model, arrays, recipe):
    x, frames = features(arrays, recipe)
    shift = model(torch.from_numpy(x)).numpy()
    for fraction in (1.0, 0.5, 0.25, 0.125):
        result = deepcopy(recipe)
        for (_, _, ring, _), (q, s, n), offset in zip(contours(result), frames, shift, strict=True):
            ring[:] = (q + fraction * s * n * offset[:, None]).round(8).tolist()
        try:
            sections_module.validate(result)
        except ValueError:
            continue
        result.update(schema=SCHEMA, offset_fraction=fraction)
        return result
    raise ValueError("intersecting or invalid spline control polygons")


def wire(ring, z):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.Geom import Geom_BSplineCurve
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array1OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

    count = len(ring)
    poles = TColgp_Array1OfPnt(1, count)
    knots = TColStd_Array1OfReal(1, count + 1)
    multiplicities = TColStd_Array1OfInteger(1, count + 1)
    for i, (x, y) in enumerate(ring):
        poles.SetValue(i + 1, gp_Pnt(float(x), float(y), float(z)))
    for i in range(count + 1):
        knots.SetValue(i + 1, float(i))
        multiplicities.SetValue(i + 1, 1)
    curve = Geom_BSplineCurve(poles, knots, multiplicities, 3, True)
    # Trim at every second knot so kernel volume integration resolves the full loop.
    edges = [
        cq.Edge(BRepBuilderAPI_MakeEdge(curve, float(i), float(min(i + 2, count))).Edge())
        for i in range(0, count, 2)
    ]
    return cq.Wire.assembleEdges(edges)


def area(ring):
    # Three-point Gauss integration is exact for a cubic span crossed with its derivative.
    b = np.asarray(ring, float)
    b = b - b[0]
    a, c, d = np.roll(b, 1, 0), np.roll(b, -1, 0), np.roll(b, -2, 0)
    p0 = (a + 4 * b + c) / 6
    p1 = (c - a) / 2
    p2 = (a - 2 * b + c) / 2
    p3 = (-a + 3 * b - 3 * c + d) / 6
    total = 0.0
    for x, w in zip(*np.polynomial.legendre.leggauss(3), strict=True):
        t = (1 + x) / 2
        total += (
            w
            * loft_sections_module.cross(
                p0 + t * (p1 + t * (p2 + t * p3)), p1 + t * (2 * p2 + 3 * t * p3)
            ).sum()
            / 4
        )
    return float(total)


def measured(mesh):
    t = mesh - mesh[0, 0]
    return float(np.einsum("ij,ij->", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6)


def build(recipe):
    check(isinstance(recipe, dict) and recipe.get("schema") == SCHEMA, "invalid spline recipe")
    sections_module.validate(dict(recipe, schema=sections_module.SCHEMA))
    check(
        len(recipe["layers"]) <= 8 and sum(1 for _ in contours(recipe)) <= 32, "spline work limit"
    )
    pieces = []
    volume = 0.0
    for i, layer in enumerate(recipe["layers"]):
        z, h = recipe["levels_mm"][i : i + 2]
        for region in layer:
            loops = [wire(r, z) for r in [region["outer"], *region["holes"]]]
            face = cq.Face.makeFromWires(loops[0], loops[1:])
            check(face.isValid() and face.Area() > 0, "invalid spline face")
            piece = cq.Solid.extrudeLinear(loops[0], loops[1:], (0, 0, h - z))
            check(piece.isValid() and piece.Volume(1e-6) > 0, "invalid spline extrusion")
            pieces.append(piece)
            section = area(region["outer"]) - sum(area(r) for r in region["holes"])
            check(section > 0, "nonpositive spline area")
            volume += (h - z) * section
    shape = pieces[0].fuse(*pieces[1:]).clean() if len(pieces) > 1 else pieces[0]
    check(
        shape.isValid()
        and np.isclose(
            measured(loft_scores_module.triangles(shape)), volume, rtol=0.005, atol=1e-10
        ),
        "invalid spline fusion",
    )
    sections_module.genus(shape)
    return shape, volume


def verify_sections(mesh, recipe):
    v, idx = np.unique(mesh.reshape(-1, 3), axis=0, return_inverse=True)
    faces = idx.reshape(-1, 3)
    lo, hi = mesh[:, :, 2].min(1), mesh[:, :, 2].max(1)
    for i, layer in enumerate(recipe["layers"]):
        a, b = recipe["levels_mm"][i : i + 2]
        z = (a + b) / 2
        if (v[:, 2] == z).any():
            z += min((b - a) * 1e-4, (v[v[:, 2] > z, 2].min() - z) / 2)
        loops = loft_sections_module.trace(
            v, faces[(lo < z) & (z < hi)], z, limit=sections_module.MAX_LOOPS
        )
        parents = sections_module.parents(loops)
        actual = sorted(
            parents.count(j) for j, r in enumerate(loops) if loft_sections_module.area(r) > 0
        )
        expected = sorted(len(r["holes"]) for r in layer)
        check(
            actual == expected and len(loops) == len(layer) + sum(expected),
            "reopened section topology changed",
        )


def export(recipe, folder):
    folder = Path(folder)
    check(not folder.exists(), "choose a fresh spline destination")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "cad"
        stage.mkdir()
        try:
            shape, volume = build(recipe)
            genus = sections_module.genus(shape)
            check(recipe.get("expected_genus", genus) == genus, "spline changed tunnel count")
            path = stage / "part.step"
            shape.exportStep(str(path))
            imported = cq.importers.importStep(str(path))
            check(len(imported.vals()) == 1, "multiple STEP roots")
            actual = imported.val()
            check(
                actual.isValid()
                and sections_module.genus(actual) == genus
                and np.isclose(actual.Volume(1e-6), volume, rtol=0.005, atol=1e-10),
                "invalid STEP replay",
            )
            mesh = loft_scores_module.triangles(actual)
            check(np.isclose(measured(mesh), volume, rtol=0.005, atol=1e-10), "STEP changed volume")
            verify_sections(mesh, recipe)
        except OSError:
            raise
        except Exception as exc:
            raise ValueError(f"spline reconstruction rejected: {exc}") from exc
        sources_module.write(stage / "recipe.json", recipe)
        sources_module.write(
            stage / "checks.json",
            dict(
                genus=genus,
                step_reopened=True,
                section_counts_checked=True,
                volume_mm3=volume,
                review_required=True,
            ),
        )
        stage.rename(folder)
    return mesh, genus


def generate(model, arrays, recipe, folder, *, expected_genus=None):
    result = predict(model, arrays, recipe)
    if expected_genus is None:
        try:
            expected_genus = sections_module.genus(sections_module.build(recipe))
        except Exception as exc:
            raise ValueError(f"need valid polygon reference: {exc}") from exc
    check(type(expected_genus) is int and expected_genus >= 0, "invalid reference genus")
    result["expected_genus"] = expected_genus
    return export(result, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    os.umask(0o077)
    recipe = json.loads(
        sources_module.blob(a.recipe.parent, a.recipe.name, 1024**2),
        object_pairs_hook=sources_module.unique,
    )
    if a.input and a.weights:
        with np.load(a.input, allow_pickle=False) as raw:
            generate(load(a.weights), dict(raw), recipe, a.output)
    else:
        check(not (a.input or a.weights), "supply both observations and weights")
        export(recipe, a.output)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "scan": "loft_scores_module",
        "sec": "loft_sections_module",
        "o": "sources_module",
        "cad": "sections_module",
    },
)
