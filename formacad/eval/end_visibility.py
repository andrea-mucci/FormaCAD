"""Paired review of simulated terminal losses. Print aggregate counts only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import cadquery as cq
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import binomtest

from formacad.data import camera, fluted, mesh_io, opposing, private_io, sensor
from formacad.eval import end_height as historical
from formacad.solvers import end_height

PROTOCOL = "458cccc98ac7a1d486872b89f5cd10df4df6ebd3ce56cb11827a7385d0052a05"
FRESH = {"fluted": range(54071000, 54071192), "rail": range(54072000, 54072192)}
BASIC = ("complete", "upper", "lower")
STRESS = ("matched", "slip", "tilt", "scale")


def geometry(family, seed):
    if family == "fluted":
        recipe = fluted.design(seed)
        shift = np.random.default_rng([5304, seed]).uniform(-8, 8, 3)
        return recipe["height_mm"], fluted.mesh(recipe) + shift
    if family != "rail":
        raise ValueError("unknown family")
    draw = np.random.default_rng([5407, seed]).uniform
    length, width, base = draw(85, 120), draw(48, 70), draw(22, 58)
    rise, strip = draw(1.45, 2.3), draw(6, 11)
    slab = cq.Workplane("XY").box(length, width, base)
    part = (
        slab.faces(">Z")
        .workplane()
        .pushPoints([(0, -width / 4), (0, width / 4)])
        .rect(length - 8, strip)
        .extrude(rise)
        .val()
    )
    if not part.isValid() or len(part.Solids()) != 1:
        raise ValueError("invalid reference")
    vertices, faces = part.tessellate(0.012, 0.11)
    triangles = np.asarray([v.toTuple() for v in vertices])[np.asarray(faces)]
    return base + rise, triangles + draw(-20, 20, 3)


def rays(triangles, seed):
    both = opposing.capture_triangles(triangles, seed)[1]
    return {k: both[k] for k in camera.CAMERA_FIELDS}


def slip(obs, triangles, seed):
    rng = np.random.default_rng([450, seed])
    rotation, shift = sensor.pose(rng)
    rear = triangles @ rotation.T + shift - obs["center_mm"] + [0, 0, 1]
    frame = dict(center_mm=np.zeros(3), extent_mm=[62 * float(obs["pitch_mm"])] * 3)
    depth, mask, _ = mesh_io.depth_views(-rear, frame)
    depth, mask = sensor.disturb_rays(
        -depth[:, ::-1, ::-1], mask[:, ::-1, ::-1], np.random.default_rng([547, seed])
    )
    return dict(obs, negative_depth_mm=depth, negative_mask=mask)


def conditions(family, seed, regression):
    if regression:
        truth, obs = historical.capture(family, seed)
        obs = {k: obs[k] for k in camera.CAMERA_FIELDS}
    else:
        truth, triangles = geometry(family, seed)
        obs = rays(triangles, seed)
    upper = historical.outage(obs, "upper_extreme")
    views = dict(complete=obs, upper=upper, lower=historical.outage(obs, "lower_extreme"))
    if not regression:
        matched = {key: np.array(v, copy=True) for key, v in upper.items()}
        removed = obs["mask"][2] & ~upper["mask"][2]
        matched["negative_mask"][2, removed] = False
        matched["negative_depth_mm"][2, removed] = 0
        rotation = Rotation.from_euler("x", 3, degrees=True).as_matrix()
        pivot = triangles.mean((0, 1))
        views.update(
            matched=matched,
            slip=slip(obs, triangles, seed),
            tilt=rays((triangles - pivot) @ rotation.T + pivot, seed),
            scale=dict(
                obs,
                **{key: obs[key] * 1.02 for key in ("pitch_mm", "depth_mm", "negative_depth_mm")},
            ),
        )
    return truth, views


def score(truth, obs):
    # Hash even an empty mask. It is a failed attempt and cannot pass camera validation.
    digest = hashlib.sha256()
    for key in camera.CAMERA_FIELDS:
        value = np.asarray(obs[key])
        digest.update(repr((key, value.dtype.str, value.shape)).encode() + value.tobytes())
    row = dict(capture=digest.hexdigest())
    for arm, fn in (("original", end_height.measure), ("review", end_height.review)):
        try:
            height = fn(obs)["height_mm"]
        except ValueError:
            row[arm] = None
        else:
            if not np.isfinite(height):
                raise ValueError("invalid measurement")
            row[arm] = float(abs(height - truth))
    if row["review"] is not None and row["review"] != row["original"]:
        raise ValueError("review must only abstain")
    return row


def evaluate(job):
    truth, views = conditions(*job)
    return {name: score(truth, obs) for name, obs in views.items()}


def interval(count, n, alternative="two-sided"):
    bounds = binomtest(count, n, alternative=alternative).proportion_ci(method="exact")
    return dict(count=count, designs=n, lower=float(bounds.low), upper=float(bounds.high))


def rates(errors):
    observed = errors[np.isfinite(errors)]
    wrong = int((observed > 0.5).sum())
    return dict(
        attempted=len(errors),
        returned=len(observed),
        correct=len(observed) - wrong,
        wrong=interval(wrong, len(errors)),
        risk=wrong / len(observed) if len(observed) else None,
        mae_mm=float(observed.mean()) if len(observed) else None,
    )


def summarize(rows, regression):
    expected = BASIC if regression else BASIC + STRESS
    if not rows or any(set(row) != set(expected) for row in rows):
        raise ValueError("incomplete conditions")
    if len({row["complete"]["capture"] for row in rows}) != len(rows):
        raise ValueError("duplicate design")
    wrong_any = {arm: np.zeros(len(rows), bool) for arm in ("original", "review")}
    result = {}
    for condition in expected:
        values = {arm: np.asarray([r[condition][arm] for r in rows], float) for arm in wrong_any}
        original, review = values["original"], values["review"]
        if np.isinf(original).any() or np.any(~np.isnan(review) & (review != original)):
            raise ValueError("invalid pair")
        lost = int(np.sum((original <= 0.5) & np.isnan(review)))
        result[condition] = dict(
            original=rates(original),
            review=rates(review),
            correct_lost=lost,
            wrong_removed=interval(int(np.sum((original > 0.5) & np.isnan(review))), len(rows)),
        )
        if condition in ("upper", "lower"):
            for arm in wrong_any:
                wrong_any[arm] |= values[arm] > 0.5
    removed = int((wrong_any["original"] & ~wrong_any["review"]).sum())
    reduction = interval(removed, len(rows), "greater")
    loss = interval(result["complete"]["correct_lost"], len(rows), "less")
    return dict(
        conditions=result,
        wrong_designs={key: int(val.sum()) for key, val in wrong_any.items()},
        reduction=reduction,
        loss=loss,
    )


def run(output, workers, verify):
    protocol = Path(__file__).resolve().parents[2] / "VISIBILITY_PROTOCOL.md"
    if hashlib.sha256(protocol.read_bytes()).hexdigest() != PROTOCOL:
        raise ValueError("changed protocol")
    if not verify:
        private_io.private_output(output)
    rows, summary = {}, {}
    with ProcessPoolExecutor(workers) as pool:
        for regression, panels in ((True, historical.PANELS), (False, FRESH)):
            for family, seeds in panels.items():
                key = ("regression_" if regression else "fresh_") + family
                jobs = [(family, seed, regression) for seed in seeds]
                rows[key] = list(pool.map(evaluate, jobs))
                if len(rows[key]) != len(seeds):
                    raise ValueError("missing attempts")
                summary[key] = summarize(rows[key], regression)
    primary = summary["fresh_fluted"]
    summary["primary_pass"] = (
        primary["reduction"]["lower"] > 0.05 and primary["loss"]["upper"] < 0.025
    )
    private_io.study_results(output, dict(protocol=PROTOCOL, panels=rows), summary, verify=verify)
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--verify", action="store_true")
    try:
        print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False))
    except Exception:
        raise SystemExit("Visibility study failed. Check local inputs and destination.") from None
