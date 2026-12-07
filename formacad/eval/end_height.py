"""Fresh visible height study. Keep all evidence outside version control."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from formacad.data import camera, fluted, opposing, private_io
from formacad.eval import baselines, report
from formacad.eval.bench_v1 import families
from formacad.eval.height import interval
from formacad.kernel.section_loft import tessellate
from formacad.models import feedback_encoder, height_probe
from formacad.solvers import end_height

TRAIN = range(53040000, 53040512)
PANELS = dict(
    fluted=range(53041000, 53041128),
    turned=range(53042000, 53042048),
    enclosure=range(53042048, 53042096),
)
PROTOCOL = "5ab481b1189443493d54e1497780b1ff8b4ba59e4c826a5b3ae67108364300a0"
OUTAGES = ("upper", "lower", "upper_extreme", "lower_extreme")


def capture(family, seed):
    rng = np.random.default_rng([5304, seed])
    translation = rng.uniform(-8, 8, 3)
    if family == "fluted":
        recipe = fluted.design(seed)
        height = recipe["height_mm"]
        tri = fluted.mesh(recipe)
    else:
        uniform = rng.uniform
        if family == "turned":
            height = uniform(40, 81)
            solid = families.turned(
                uniform(25, 42), height, uniform(5, 10), bool(seed % 2), uniform(8, 15)
            )
        elif family == "enclosure":
            height = uniform(27, 51)
            solid = families.enclosure(
                uniform(68, 103),
                uniform(51, 72),
                height,
                uniform(2, 5),
                uniform(4, 8),
                seed % 3,
                uniform(6, 12),
            )
        else:
            raise ValueError("unknown family")
        tri = tessellate(solid.val())
    obs = opposing.capture_triangles(tri + translation, seed)[1]
    return height, obs


def outage(obs, condition):
    if condition not in OUTAGES:
        raise ValueError("unknown end loss")
    result = {k: np.array(obs[k], copy=True) for k in camera.CAMERA_FIELDS}
    upper = condition.startswith("upper")
    prefix = "" if upper else "negative_"
    mask = result[prefix + "mask"][2]
    depth = result[prefix + "depth_mm"][2]
    if condition.endswith("extreme"):
        outward = depth if upper else -depth
        mask &= outward < np.quantile(outward[mask], 0.985) - 1.2
    else:
        mask[:] = False
    depth[~mask] = 0
    return result


def attempt(fn, *args):
    try:
        value = float(fn(*args)["height_mm"])
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
        return None
    return value if np.isfinite(value) else None


def training():
    stamps, heights, boxes = [], [], []
    inputs = {mode: [] for mode in height_probe.MODES}
    for seed in TRAIN:
        height, obs = capture("fluted", seed)
        stamps.append(camera.camera_digest(obs))
        heights.append(height)
        boxes.append(baselines.spans(obs))
        for mode in inputs:
            inputs[mode].append(height_probe.features(obs, mode))
    models = {
        mode: [height_probe.fit(x, heights, seed) for seed in height_probe.SEEDS]
        for mode, x in inputs.items()
    }
    return stamps, np.array(heights), np.array(boxes), models


def evaluate(family, seed, heights, boxes, models, nets):
    truth, obs = capture(family, seed)
    spans = baselines.spans(obs)
    closest = np.linalg.norm((boxes - spans) / boxes.std(0), axis=1).argmin()
    raw = [attempt(feedback_encoder.predict, net, obs) for net in nets]
    fitted = attempt(end_height.measure, obs)
    values = dict(
        median=[float(np.median(heights))],
        box=[float(spans[2])],
        nearest=[float(heights[closest])],
        solver=[fitted],
        network=raw,
        network_solver=[fitted if h is not None else None for h in raw],
    )
    for mode, probes in models.items():
        values[mode] = [height_probe.predict(net, obs, mode) for net in probes]
    for condition in OUTAGES:
        values[condition] = [attempt(end_height.measure, outage(obs, condition))]
    return dict(truth=truth, capture=camera.camera_digest(obs), values=values)


def summarize(rows):
    truth = np.asarray([row["truth"] for row in rows])
    if not len(rows) or not np.isfinite(truth).all():
        raise ValueError("missing height references")
    errors, stats = {}, {}
    for key in (*report.RUNGS, *height_probe.MODES, *OUTAGES):
        width = 2 if key in ("network", "network_solver", *height_probe.MODES) else 1
        values = np.asarray([row["values"][key] for row in rows], float)
        if values.shape != (len(rows), width) or np.isinf(values).any():
            raise ValueError("invalid comparison")
        err = errors[key] = abs(values - truth[:, None])
        valid = np.isfinite(err)
        if key in ("box", *height_probe.MODES) and not valid.all():
            raise ValueError("missing paired control")
        stats[key] = dict(
            attempts=err.size,
            returned=int(valid.sum()),
            passed=int((err <= 0.5).sum()),
            mae=float(err[valid].mean()) if valid.any() else None,
            seed_mae=[
                float(col[np.isfinite(col)].mean()) if np.isfinite(col).any() else None
                for col in err.T
            ],
        )
    pairs = {}
    for name, reference in (
        ("solver", "box"),
        ("solver", "network"),
        ("native", "pooled"),
        ("network", "box"),
    ):
        diff = errors[name].mean(1) - errors[reference].mean(1)
        valid = np.isfinite(diff)
        pairs[name + "_minus_" + reference] = dict(
            designs=int(valid.sum()),
            mae_interval=interval(diff[valid]),
            pass_interval=interval(
                (errors[name] <= 0.5).mean(1) - (errors[reference] <= 0.5).mean(1)
            ),
        )
    return dict(designs=len(rows), estimates=stats, paired=pairs)


def run(shared, output, *, legacy=False, verify=False):
    if legacy is not True:
        raise ValueError("historical replay requires explicit consent")
    protocol = Path(__file__).resolve().parents[2] / "HEIGHT_PROTOCOL.md"
    if baselines.digest(protocol) != PROTOCOL:
        raise ValueError("changed protocol")
    paths = [shared / f"study{i}" / "feedback.pt" for i in (1, 2)]
    baselines.verified_weights(paths, shared / "data")
    stamps = list(map(baselines.digest, paths))
    nets = list(map(feedback_encoder.load, paths))
    if not verify:
        private_io.private_output(output)
    train, heights, boxes, models = training()
    weights = {}
    for mode, probes in models.items():
        for seed, net in zip(height_probe.SEEDS, probes, strict=True):
            name = f"{mode}-{seed}"
            path = output / (name + ".pt")
            if verify:
                state = torch.load(path, map_location="cpu", weights_only=True)
                if state.keys() != net.state_dict().keys() or any(
                    not torch.equal(value, state[key]) for key, value in net.state_dict().items()
                ):
                    raise ValueError("changed probe")
            else:
                torch.save(net.state_dict(), path)
            weights[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    panels = {
        name: [evaluate(name, seed, heights, boxes, models, nets) for seed in seeds]
        for name, seeds in PANELS.items()
    }
    all_stamps = train + [row["capture"] for rows in panels.values() for row in rows]
    if len(set(all_stamps)) != len(all_stamps) or stamps != list(map(baselines.digest, paths)):
        raise ValueError("repeated capture or changed inputs")
    summary = {name: summarize(rows) for name, rows in panels.items()}
    evidence = dict(
        protocol=PROTOCOL,
        legacy_registered_priors=True,
        historical=stamps,
        probes=weights,
        training=train,
        panels=panels,
    )
    private_io.study_results(output, evidence, summary, verify=verify)
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shared", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-legacy-priors", dest="legacy", required=True, action="store_true")
    parser.add_argument("--verify", action="store_true")
    try:
        print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False))
    except Exception:
        raise SystemExit("Height study failed. Check local inputs, protocol and output.") from None
