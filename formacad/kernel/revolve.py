"""Fit a reviewable axisymmetric envelope to a trusted local surface sample."""

import argparse
import json
import math
from pathlib import Path
import tempfile
import subprocess

import cadquery as cq
import numpy as np
from scipy.spatial import cKDTree

from formacad.data.mesh_io import check, inspect, read_mesh, targets


def local_frame(points, axis):
    """Use training points only. Keep the transform so errors share a frame."""
    origin = points.mean(0)
    if axis == "pca":
        direction = np.linalg.eigh(np.cov(points.T))[1][:, -1]
        if direction[np.argmax(abs(direction))] < 0:
            direction *= -1
    else:
        check(axis in ("x", "y", "z"), "unknown axis")
        direction = np.eye(3)["xyz".index(axis)]
    side = np.cross(np.eye(3)[np.argmin(abs(direction))], direction)
    side /= np.linalg.norm(side)
    frame = np.column_stack([side, np.cross(direction, side), direction])
    local = (points - origin) @ frame
    shift = (local.min(0) + local.max(0)) / 2
    shift[2] = local[:, 2].min()
    return origin + frame @ shift, frame


def profile(recipe):
    check(
        isinstance(recipe, dict)
        and set(recipe) == {"height_mm", "radii_mm", "wall_mm", "floor_mm"},
        "invalid recipe",
    )
    radii = recipe["radii_mm"]
    h, w, b = (recipe[k] for k in ("height_mm", "wall_mm", "floor_mm"))
    check(isinstance(radii, list) and 3 <= len(radii) <= 33, "use 3 to 33 radius controls")
    check(
        all(type(x) in (int, float) and math.isfinite(x) for x in [h, w, b, *radii]),
        "invalid dimension",
    )
    check(0.1 <= h <= 5000 and 0.02 <= min(radii) <= max(radii) <= 2500, "dimension outside range")
    z = np.linspace(0, h, len(radii))
    outer = list(zip(radii, z.tolist(), strict=True))
    if w == 0 and b == 0:
        return [(0, 0), *outer, (0, h)]
    check(0.02 <= w <= min(radii) - 0.02 and 0.02 <= b <= h - 0.02, "invalid radial wall or floor")
    inner = [(r - w, t) for r, t in reversed(outer) if t > b + 1e-8]
    return [(0, 0), *outer, *inner, (float(np.interp(b, z, radii)) - w, b), (0, b)]


def body(recipe):
    part = cq.Workplane("XZ").polyline(profile(recipe)).close().revolve(360, (0, 0), (0, 1)).val()
    check(
        part.isValid() and len(part.Solids()) == 1 and part.Volume() > 0, "invalid revolved solid"
    )
    return part


def errors(test, recipe, scale):
    # Distance to the swept polyline is exact in the meridian plane.
    # The closing axis segment is internal and must not count as a surface.
    rz = np.column_stack([np.linalg.norm(test[:, :2], axis=1), test[:, 2]])
    best = np.full(len(test), np.inf)
    line = np.asarray(profile(recipe))
    for a, b in zip(line[:-1], line[1:], strict=True):
        d = b - a
        t = np.clip(((rz - a) @ d) / (d @ d), 0, 1)
        best = np.minimum(best, np.linalg.norm(rz - a - t[:, None] * d, axis=1))
    return dict(
        mean_mm=float(best.mean()),
        p95_mm=float(np.quantile(best, 0.95)),
        mean_fraction=float(best.mean() / scale),
    )


def fit(points, axis="z", rings=11):
    points = np.asarray(points, dtype=float)
    check(
        points.ndim == 2
        and points.shape[1] == 3
        and 256 <= len(points) <= 65536
        and np.isfinite(points).all(),
        "expected 256 to 65536 finite XYZ points",
    )
    check(type(rings) is int and 3 <= rings <= 33, "invalid ring count")
    order = np.random.default_rng(18).permutation(len(points))
    test, train = points[order[::5]], points[order[np.arange(len(points)) % 5 != 0]]
    origin, frame = local_frame(train, axis)
    train, test = ((x - origin) @ frame for x in (train, test))
    h = float(train[:, 2].max())
    scale = float(np.linalg.norm(np.ptp(train, axis=0)))
    check(h >= 0.1 and np.linalg.matrix_rank(train - train.mean(0)) == 3, "flat or tiny sample")
    radius = np.linalg.norm(train[:, :2], axis=1)
    # Estimate the outer envelope even when inner wall samples are present.
    grid = np.linspace(0, h, rings)
    controls = []
    for z in grid:
        delta = abs(train[:, 2] - z)
        near = delta <= max(0.55 * h / (rings - 1), np.partition(delta, 15)[15])
        controls.append(float(np.quantile(radius[near], 0.80)))
    recipe = dict(height_mm=h, radii_mm=controls, wall_mm=0.0, floor_mm=0.0)
    cylinder = dict(recipe, radii_mm=[float(np.median(radius))] * 3)
    return recipe, dict(
        axis=axis,
        origin_mm=origin.tolist(),
        basis_columns=frame.tolist(),
        fit_points=len(train),
        held_points=len(test),
        training_box_diagonal_mm=scale,
        envelope=errors(test, recipe, scale),
        cylinder=errors(test, cylinder, scale),
        warning="Outer envelope only. Inspect missing cavities, openings, asymmetric features and scale. A low one-way residual cannot establish equivalence.",
    )


def native_checks(root, recipe):
    script = Path(__file__).resolve()
    with (root / "native.log").open("w") as log:
        run = subprocess.run(
            [
                script.parents[2] / "scripts/freecad-python",
                script.parents[2] / "cadbench/revolve18_fc.py",
                root.resolve(),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=120,
        )
    if run.returncode or not (root / "native.json").is_file():
        raise ValueError(
            "FreeCAD reconstruction failed. "
            + (root / "native.log").read_text(errors="replace")[-600:]
        )
    rows = json.loads((root / "native.json").read_text())
    check([r["key"] for r in rows] == [None, "Height", "Radius1"], "missing native checks")
    for row in rows:
        changed = dict(recipe, radii_mm=recipe["radii_mm"].copy())
        if row["key"] == "Height":
            changed["height_mm"] *= row["factor"]
            changed["floor_mm"] *= row["factor"]
        elif row["key"] == "Radius1":
            changed["radii_mm"][1] *= row["factor"]
        expected = body(changed)
        actual = cq.importers.importStep(str(root / row["file"])).val()
        check(actual.isValid() and len(actual.Solids()) == 1, "invalid native STEP")
        error = (expected.cut(actual).Volume() + actual.cut(expected).Volume()) / expected.Volume()
        check(
            abs(error) < 1e-6 and math.isclose(actual.Volume(), expected.Volume(), rel_tol=1e-7),
            "native shape mismatch",
        )
        row["relative_difference"] = error
    return rows


def export(recipe, out, native=False):
    part = body(recipe)
    out = Path(out)
    check(not out.exists(), "use a fresh output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)
        part.exportStep(str(root / "part.step"))
        reopened = cq.importers.importStep(str(root / "part.step")).val()
        check(
            reopened.isValid()
            and len(reopened.Solids()) == 1
            and math.isclose(reopened.Volume(), part.Volume(), rel_tol=1e-7),
            "STEP mismatch",
        )
        part.exportStl(str(root / "part.stl"), tolerance=0.02, angularTolerance=0.12)
        tri = read_mesh((root / "part.stl").read_bytes(), ".stl")
        meta = inspect(tri)[0]
        check(math.isclose(meta["volume_mm3"], part.Volume(), rel_tol=0.005), "STL volume mismatch")
        report = dict(volume_mm3=part.Volume(), stl_faces=len(tri), step_reopened=True)
        for name, obj in (("recipe", recipe), ("checks", report)):
            (root / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n")
        if native:
            report["native_checks"] = native_checks(root, recipe)
            (root / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
        root.rename(out)
    return report


def reverse_gap(points, report, stl):
    """Approximate coverage diagnostic with finite sampling in both directions."""
    tri = read_mesh(Path(stl).read_bytes(), ".stl")
    samples = targets(tri, n=2048)[1]["points_mm"]
    local = (points - np.array(report["origin_mm"])) @ np.array(report["basis_columns"])
    return float(cKDTree(local).query(samples)[0].mean() / report["training_box_diagonal_mm"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    f = sub.add_parser("fit")
    f.add_argument("sample", type=Path)
    f.add_argument("--axis", choices=("x", "y", "z", "pca"), default="z")
    f.add_argument("--rings", type=int, default=11)
    f.add_argument("--output", type=Path, required=True)
    b = sub.add_parser("build")
    b.add_argument("recipe", type=Path)
    b.add_argument("--native", action="store_true")
    b.add_argument("--output", type=Path, required=True)
    b.add_argument("--height-mm", type=float)
    b.add_argument("--wall-mm", type=float)
    b.add_argument("--floor-mm", type=float)
    a = parser.parse_args()
    if a.action == "fit":
        with np.load(a.sample, allow_pickle=False) as data:
            recipe, report = fit(data["points_mm"], a.axis, a.rings)
        a.output.mkdir(parents=True)
        for name, obj in (("recipe", recipe), ("fit", report)):
            (a.output / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n")
    else:
        recipe = json.loads(a.recipe.read_text())
        for key in ("height_mm", "wall_mm", "floor_mm"):
            if getattr(a, key) is not None:
                recipe[key] = getattr(a, key)
        report = export(recipe, a.output, a.native)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
