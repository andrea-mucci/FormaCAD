"""Observation-only STEP screening and editable fits for closed rotational shapes."""

import json
from pathlib import Path
import shutil
import tempfile

import cadquery as cq
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

import formacad.kernel.section_loft as section_loft_module
import formacad.eval.loft_scores as loft_scores_module
import formacad.data.observations as observations_module
import formacad.data.sources as sources_module
import formacad.inspect.occupancy_review as occupancy_review_module
import formacad.kernel.sections as sections_module
from formacad.data.mesh_io import check


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def sample(tri, count=32768):
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    check(np.isfinite(area).all() and area.sum() > 0, "empty or invalid surface")
    rng = np.random.default_rng(2901)
    ids = rng.choice(len(area), count, p=area / area.sum())
    a, b, c = tri[ids].transpose(1, 0, 2)
    u, v = rng.random((2, count, 1))
    r = np.sqrt(u)
    return a + r * ((1 - v) * (b - a) + v * (c - a)), unit(cross[ids])


def support(points, normals, span, tri):
    """Compare both directions in an anisotropic observation frame.

    Dense candidate samples approximate nearest points. Reverse distance has a
    wider tolerance because the observation cloud is usually much sparser.
    """
    surface, sn = sample(tri)
    origin = points.mean(0)
    p, s = (points - origin) / span, (surface - origin) / span
    d, idx = cKDTree(s).query(p)
    reverse = cKDTree(p).query(s)[0]
    cosine = (unit(normals) * sn[idx]).sum(1)
    outside = ((p < s.min(0) - 1 / 64) | (p > s.max(0) + 1 / 64)).any(1)
    near = float((d <= 0.065).mean())
    back = float((reverse <= 0.10).mean())
    aligned = float((cosine > 0.5).mean())
    error = float(d.mean() + reverse.mean() + 0.025 * (1 - aligned))
    ok = outside.mean() <= 0.2 and min(near, back) >= 0.78 and aligned >= 0.60
    return dict(
        accepted=bool(ok),
        outside=float(outside.mean()),
        observed=near,
        supported=back,
        aligned=aligned,
        error=error,
    )


def fits(points, normals):
    """Fit in dimensionless units. No shape labels, reference mesh or scores."""
    center = (points.max(0) + points.min(0)) / 2
    scale = np.ptp(points, axis=0).max()
    check(scale > 0, "zero span")
    p = (points - center) / scale
    n = unit(normals)

    def position(c):
        return (center + scale * c).tolist()

    c, *_ = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p * p).sum(1), rcond=None)
    radius = np.linalg.norm(p - c[:3], axis=1)
    if 0.1 < radius.mean() < 1 and radius.std() < 0.015:
        yield dict(kind="sphere", center=position(c[:3]), radius=float(scale * radius.mean()))

    # A torus is a circle swept around a second circle. Optimize the axis
    # alongside the common center, so a tilted ring needs no special frame.
    def residual(x):
        q = p - x[:3]
        z = q @ unit(x[3:6])
        radial = np.sqrt(np.maximum(0, (q * q).sum(1) - z * z))
        return np.hypot(radial - x[6], z) - x[7]

    for axis in np.linalg.eigh(p.T @ p)[1].T:
        z = p @ axis
        radial = np.linalg.norm(p - z[:, None] * axis, axis=1)
        major = np.median(radial)
        x0 = np.r_[np.zeros(3), axis, major, np.median(np.hypot(radial - major, z))]
        if np.mean(np.abs(residual(x0))) > 0.09:
            continue
        x = least_squares(residual, x0, max_nfev=32).x
        if 0.002 < x[7] < x[6] < 0.75 and np.mean(np.abs(residual(x))) < 0.012:
            yield dict(
                kind="torus",
                center=position(x[:3]),
                axis=unit(x[3:6]).tolist(),
                major=float(scale * x[6]),
                minor=float(scale * x[7]),
            )
            break

    # Opposed planar caps identify the cylinder axis even for a short washer.
    # Separate inward normals before estimating an optional bore.
    axes, counts = np.unique(np.round(n, 3), axis=0, return_counts=True)
    for axis in unit(axes[np.argsort(-counts)[:6]]):
        z = p @ axis
        flat = np.abs(n @ axis) > 0.999
        side = ~flat
        if flat.mean() < 0.03 or side.sum() < 24 or np.mean(np.abs(n[side] @ axis)) > 0.04:
            continue
        if np.mean(np.minimum(z[flat] - z.min(), z.max() - z[flat])) > 0.005:
            continue
        q = p[side] - z[side, None] * axis
        v = unit(n[side] - (n[side] @ axis)[:, None] * axis)
        # Intersect projected normal lines by least squares.
        a = np.eye(3) - v[:, :, None] * v[:, None, :]
        c = np.linalg.lstsq(a.sum(0), np.einsum("ijk,ik->j", a, q), rcond=None)[0]
        signed = ((q - c) * v).sum(1)
        if (signed > 0).sum() < 12:
            continue
        outer = np.median(signed[signed > 0])
        inner = -np.median(signed[signed < 0]) if (signed < 0).sum() >= 8 else 0.0
        if (
            not 0 <= inner < outer < 1
            or np.abs(signed - np.where(signed > 0, outer, -inner)).mean() > 0.008
        ):
            continue
        yield dict(
            kind="cylinder",
            center=position(c + axis * z.min()),
            axis=axis.tolist(),
            radius=float(scale * outer),
            bore=float(scale * inner),
            height=float(scale * np.ptp(z)),
        )
        break


def build(recipe):
    """Rebuild edited dimensions in millimetres."""
    r = recipe
    c = np.asarray(r["center"], float)
    check(c.shape == (3,) and np.isfinite(c).all(), "invalid center")

    def size(name):
        value = float(r[name])
        check(1e-6 < value < 1e6, "invalid dimension")
        return value

    if r["kind"] == "sphere":
        return cq.Solid.makeSphere(size("radius"), tuple(c), angleDegrees1=-90)
    axis = np.asarray(r["axis"], float)
    check(
        axis.shape == (3,) and np.isfinite(axis).all() and np.linalg.norm(axis) > 1e-8,
        "invalid axis",
    )
    direction = tuple(unit(axis))
    if r["kind"] == "torus":
        check(size("major") > size("minor"), "self-intersecting ring")
        return cq.Solid.makeTorus(size("major"), size("minor"), tuple(c), direction)
    check(r["kind"] == "cylinder" and 0 <= r["bore"] < size("radius"), "invalid cylinder")

    def cylinder(radius):
        return cq.Solid.makeCylinder(radius, size("height"), tuple(c), direction)

    shape = cylinder(size("radius"))
    return shape.cut(cylinder(size("bore"))) if r["bore"] else shape


def reopen(path):
    loaded = cq.importers.importStep(str(path))
    check(len(loaded.vals()) == 1, "multiple STEP roots")
    shape = loaded.val()
    check(shape.isValid() and shape.Volume() > 0 and len(shape.Solids()) == 1, "invalid solid")
    return shape


def select(audits, previous):
    valid = [k for k, v in audits.items() if v["accepted"]]
    if not valid:
        return None
    best = min(valid, key=lambda k: audits[k]["error"])
    if previous in valid:
        # Preserve a supported incumbent and its openings unless an analytic
        # replacement has particularly strong evidence on both surfaces.
        b = audits[best]
        if not (
            best.startswith("fit-")
            and min(b["observed"], b["supported"], b["aligned"]) >= 0.96
            and b["error"] < 0.80 * audits[previous]["error"]
        ):
            return previous
    return best


def repair(arrays, baseline, output):
    *_, span = observations_module.frame(arrays)
    p, n = (np.asarray(arrays[k], float) for k in ("points_mm", "normals"))
    old = json.loads((baseline / "decision.json").read_text())
    previous = old["candidate"]
    check(previous is None or previous in old["genus"], "missing incumbent")
    output.mkdir(parents=True)
    paths, audits, meshes, genus = {}, {}, {}, {}

    def inspect(key, path, expected):
        shape = reopen(path)
        if key in ("loft", "curved"):
            tri = section_loft_module.replay_mesh(
                shape, json.loads(path.with_name("recipe.json").read_text())
            )[0]
        else:
            tri = loft_scores_module.triangles(shape)
        if key in old["genus"]:
            check(sections_module.genus(shape) == expected, "changed STEP topology")
        audits[key] = support(p, n, span, tri)
        paths[key], meshes[key], genus[key] = path, tri, expected

    for key, g in old["genus"].items():
        inspect(key, occupancy_review_module.selected(baseline, key), g)
    failures = []
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        for recipe in fits(p, n):
            key = "fit-" + recipe["kind"]
            folder = Path(tmp) / key
            folder.mkdir()
            path = folder / "part.step"
            try:
                solid = build(recipe)
                check(solid.isValid() and solid.Volume() > 0, "fit failed")
                cq.exporters.export(solid, str(path))
                reopened = reopen(path)
                check(
                    np.isclose(reopened.Volume(), solid.Volume(), rtol=1e-5), "STEP volume changed"
                )
                # A sphere has degenerate pole edges. Its genus follows from
                # construction, independent of seam counting in the STEP kernel.
                g = int(recipe["kind"] == "torus" or recipe.get("bore", 0) > 0)
                if recipe["kind"] != "sphere":
                    check(sections_module.genus(reopened) == g, "changed fit topology")
                inspect(key, path, g)
            except (ValueError, RuntimeError) as exc:
                failures.append(dict(candidate=key, reason=str(exc)))
                continue
            sources_module.write(folder / "recipe.json", recipe)
        chosen = select(audits, previous)
        if chosen is not None:
            for name in ("part.step", "recipe.json"):
                shutil.copyfile(paths[chosen].with_name(name), output / name)
    report = dict(
        previous=previous,
        candidate=chosen,
        genus=genus,
        audits=audits,
        failures=failures,
        action="review" if chosen else "request_more_observations",
        repaired=chosen is not None and chosen != previous,
    )
    sources_module.write(output / "decision.json", report)
    return report, meshes


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "loft26": "section_loft_module",
        "loft19_eval": "loft_scores_module",
        "observations23": "observations_module",
        "o": "sources_module",
        "review28": "occupancy_review_module",
        "sections23": "sections_module",
    },
)
