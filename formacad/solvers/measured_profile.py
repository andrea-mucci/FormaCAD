"""Recover a registered fluted recipe from measured sections of a trusted STEP solid."""

import formacad.solvers.channel_repair as channel_repair_module
import argparse
import math
import os
from pathlib import Path
import tempfile

import cadquery as cq
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import cKDTree

import formacad.kernel.channel_step as channel_step_module
import formacad.data.sources as sources_module
import formacad.data.fluted as fluted_module
import formacad.solvers.metric_fit as metric_fit_module
from formacad.eval.occupancy_benchmark import digest
from formacad.data.mesh_io import check

FIT = (0.0, 0.125, 0.5)
VERIFY = (0.067, 0.283, 0.467, 0.713, 0.937)


def section(shape, z, spacing):
    wires = cq.Workplane("XY", origin=(0, 0, float(z))).add(shape).section().wires().vals()
    check(wires and all(w.IsClosed() for w in wires), "open or missing section")
    wires.sort(key=lambda w: -w.Length())
    loops = [np.asarray([v.toTuple()[:2] for v in w.sample(spacing)[0]]) for w in wires]
    check(all(len(x) >= 8 and np.isfinite(x).all() for x in loops), "insufficient section samples")
    return loops


def basis(lobes):
    t = np.arange(49) * 2 * np.pi / 48
    u = np.exp(1j * t)
    xy = np.stack((u, u * np.cos(lobes * t)), axis=1)
    xy[-1] = xy[0]
    return CubicSpline(t, xy, bc_type="periodic")(np.arange(4096) * 2 * np.pi / 4096)


def radial(curve, points):
    angle = np.unwrap(np.angle(curve))
    check(np.all(np.diff(angle) > 0), "nonradial profile")
    r = np.interp(
        (np.angle(points) - angle[0]) % (2 * np.pi) + angle[0],
        np.r_[angle, angle[0] + 2 * np.pi],
        np.abs(np.r_[curve, curve[0]]),
    )
    return np.abs(points) - r


def fit(measured, profiles):
    """Infer shape from XY points alone plus cap and floor measurements in the same datum."""
    top = np.asarray(measured["top"])
    height = float(np.mean(top[:, 2]))
    aspect = float(np.median(top[:, 4] / top[:, 3]))
    check(0.59 < aspect < 1.31 and height > 0, "unsupported datum or aspect")
    rings = [p[:, 0] + 1j * p[:, 1] / aspect for p in profiles]
    trials = []
    for lobes in range(3, 11):
        b = basis(lobes)

        def residual(v):
            return radial((b[:, 0] + v[1] * b[:, 1]) * v[0], rings[0])

        result = least_squares(
            residual, [np.median(abs(rings[0])), 0.065], bounds=([0.99, 0], [501, 0.151])
        )
        trials.append((result.cost, lobes, *result.x))
    _, lobes, radius, flute = min(trials)
    check(flute > 1e-4, "orientation underdetermined on nearly round profile")
    b = basis(lobes)
    curve = radius * (b[:, 0] + flute * b[:, 1])

    def residual(v):
        bend, waist, twist = v
        errors = []
        for h, ring in zip(FIT[1:], rings[1:], strict=True):
            wave = np.sin(np.pi * h)
            local = (ring - radius * bend * wave) * np.exp(-1j * twist * h) / (1 + waist * wave)
            errors.append(radial(curve, local))
        return np.concatenate(errors)

    mid = rings[-1]
    bend0 = np.clip((mid.real.min() + mid.real.max()) / (2 * radius), -0.4, 0.4)
    waist0 = np.clip(np.ptp(mid.imag) / np.ptp(rings[0].imag) - 1, -0.2, 0.2)
    trials = [
        least_squares(residual, [bend0, waist0, t], bounds=([-0.4, -0.2, -1.2], [0.4, 0.2, 1.2]))
        for t in np.linspace(-1.15, 1.15, 5)
    ]
    bend, waist, twist = min(trials, key=lambda x: x.cost).x
    floors = measured["floors"]
    floor = float(np.mean([v[2] for v in floors]) / height) if floors else 0.2
    width = float(np.mean(top[:, 3]))
    r = dict(
        schema=fluted_module.SCHEMA,
        channels=len(top),
        through=measured["genus"],
        lobes=lobes,
        radius_mm=float(radius),
        height_mm=height,
        aspect=aspect,
        flute=float(flute),
        waist=float(waist),
        bend=float(bend),
        twist=float(twist),
        floor_fraction=floor,
        bore_fraction=float(width / (2 * radius)),
    )
    # Account for the tiny width change of the interpolated periodic bore.
    actual = metric_fit_module.nominal(r)
    r["bore_fraction"] = float(
        r["bore_fraction"] * width / np.mean(np.asarray(actual["top"])[:, 3])
    )
    return r


def directed(a, b):
    # Project onto incident segments of nearby vertices. This is a sampled diagnostic.
    ids = cKDTree(b).query(a, k=min(6, len(b)))[1]
    ids = np.concatenate((ids, ids - 1), axis=1)
    start = b[ids]
    delta = b[(ids + 1) % len(b)] - start
    diff = a[:, None] - start
    t = ((diff * delta).sum(2) / np.maximum((delta * delta).sum(2), 1e-30)).clip(0, 1)
    return float(np.linalg.norm(diff - t[:, :, None] * delta, axis=2).min(1).max())


def compare_loops(a, b):
    check(len(a) == len(b) > 0, "section loop count mismatch")

    def centers(loops):
        return np.array([(v.min(0) + v.max(0)) / 2 for v in loops])

    # The first loop is the exterior in this family. A concentric bore shares
    # its center and must never be assigned to the exterior.
    i, j = linear_sum_assignment(np.linalg.norm(centers(a)[1:, None] - centers(b)[1:], axis=2))
    i, j = np.r_[0, i + 1], np.r_[0, j + 1]
    return max(max(directed(a[u], b[v]), directed(b[v], a[u])) for u, v in zip(i, j, strict=True))


def inspect(reference, actual, tolerance):
    a, b = map(metric_fit_module.measure, (reference, actual))
    delta = metric_fit_module.compare(a, b)
    check(
        metric_fit_module.passes(delta, tolerance),
        "reopened dimensions or topology outside tolerance",
    )
    height = np.mean(np.asarray(a["top"])[:, 2])
    deviations = []
    for h in VERIFY:
        # Different arc-length grids prevent agreement merely from matching sample phases.
        n = max(2048, math.ceil(2048 * math.sqrt(0.01 / tolerance)))
        loops = [section(reference, height * h, n), section(actual, height * h, n + n // 8)]
        deviations.append(compare_loops(*loops))
    check(max(deviations) <= tolerance, "independent section deviation outside tolerance")
    return dict(dimensions=delta, section_heights=list(VERIFY), section_errors_mm=deviations)


def run(source, output, tolerance):
    check(math.isfinite(tolerance) and 0.001 <= tolerance <= 0.5, "choose 0.001 to 0.5 mm")
    check(not output.exists(), "choose a fresh output")
    before = digest(source)
    shape = channel_repair_module.reopen(source)
    measured = metric_fit_module.measure(shape)
    height = np.mean(np.asarray(measured["top"])[:, 2])
    profiles = [section(shape, h * height, 192)[0] for h in FIT]
    recipe = fit(measured, profiles)
    meta, _ = fluted_module.sample(recipe)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "draft"
        stage.mkdir(mode=0o700)
        step = stage / "part.step"
        channel_step_module.export(recipe, meta, step)
        result = inspect(shape, channel_repair_module.reopen(step), tolerance)
        sources_module.write(
            stage / "record.json", dict(recipe=recipe, mesh=meta, origin="profile41")
        )
        check(before == digest(source), "source changed")
        report = dict(
            private=True,
            review_required=True,
            source=before,
            step=digest(step),
            record=digest(stage / "record.json"),
            tolerance_mm=tolerance,
            unobserved=[] if measured["floors"] else ["floor_fraction"],
            **result,
        )
        sources_module.write(stage / "review.json", report)
        stage.rename(output)
    return report


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tolerance", type=float, required=True)
    a = p.parse_args()
    print(run(**vars(a))["section_errors_mm"])


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "multi29_step": "channel_step_module",
        "organic16": "sources_module",
        "organic28": "fluted_module",
        "audit": "metric_fit_module",
    },
)
