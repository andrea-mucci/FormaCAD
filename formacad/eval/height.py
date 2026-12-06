"""Paired height diagnostics on the previously evaluated alignment confirmation panel."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from formacad.data import opposing, private_io
from formacad.eval import alignment, axial_confirmation, metrology, report
from formacad.eval.axial_report import LABELS
from formacad.kernel.section_loft import tessellate
from formacad.models import axial
from formacad.solvers import axial_fit

ARMS = ("aligned", "shifted", "front")
EXTRAS = ("point_span", "pooled_caps")


def pooled_caps(obs):
    """Replace valid top/bottom depths by their masked 8x8 tile mean. Keep hit counts."""
    result = dict(obs)
    for prefix in ("", "negative_") if "negative_mask" in obs else ("",):
        mask = obs[prefix + "mask"][2]
        key = prefix + "depth_mm"
        depth = np.array(obs[key], dtype=float)
        counts = mask.reshape(8, 8, 8, 8).sum((1, 3))
        sums = depth[2].reshape(8, 8, 8, 8).sum((1, 3))
        means = sums / np.maximum(counts, 1)
        depth[2] = mask * means.repeat(8, 0).repeat(8, 1)
        result[key] = depth
    return result


def estimates(obs, controls, nets):
    measured = float(opposing.measure(obs)[0][2])
    predictions = controls.predict(obs, nets)
    if len(predictions) != len(metrology.SEEDS) or any(
        set(p) != set(report.RUNGS) for p in predictions
    ):
        raise ValueError("incomplete comparison")
    result = {}
    for key in report.RUNGS:
        heights = [None if p[key] is None else float(p[key]["height"]) for p in predictions]
        if key in report.RUNGS[:4]:
            if heights[0] != heights[1]:
                raise ValueError("unpaired controls")
            heights = heights[:1]
        if key in ("box", "solver", "network", "network_solver") and any(
            h is not None and h != measured for h in heights
        ):
            raise ValueError("height attribution changed")
        result[key] = heights
    result["point_span"] = [float(axial_fit.envelope(obs)[1][2])]
    result["pooled_caps"] = [float(opposing.measure(pooled_caps(obs))[0][2])]
    return result


def evaluate(seed, truth, controls, nets):
    triangles = tessellate(axial_confirmation.reference(truth))
    front, aligned = opposing.capture_triangles(triangles, seed)
    shifted = opposing.capture_triangles(triangles, seed, rear_registration_error=True)[1]
    for key in ("mask", "depth_mm", "center_mm", "pitch_mm"):
        if not all(np.array_equal(front[key], obs[key]) for obs in (aligned, shifted)):
            raise ValueError("front views changed")
    return dict(
        truth=truth["height"],
        arms={
            name: estimates(obs, controls, nets)
            for name, obs in zip(ARMS, (aligned, shifted, front), strict=True)
        },
    )


def interval(delta):
    """One value per paired design. Resample designs, never individual fits."""
    if not len(delta):
        return None
    indices = np.random.default_rng(4704).integers(len(delta), size=(5000, len(delta)))
    lo, hi = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
    return [float(delta.mean()), float(lo), float(hi)]


def summarize(cases):
    if not cases or any(set(c["arms"]) != set(ARMS) for c in cases):
        raise ValueError("missing cases or arms")
    truth = np.array([c["truth"] for c in cases], float)
    results = {}
    boxes = {}
    for name in ARMS:
        rows = [c["arms"][name] for c in cases]
        box = np.abs(np.array([r["box"][0] for r in rows], float) - truth)
        if not np.isfinite(box).all():
            raise ValueError("missing reference height")
        boxes[name] = box
        summary = {}
        for key in (*report.RUNGS, *EXTRAS):
            raw = [r[key] for r in rows]
            width = len(metrology.SEEDS) if key in report.RUNGS[4:] else 1
            if any(
                len(row) != width or any(v is not None and not np.isfinite(v) for v in row)
                for row in raw
            ):
                raise ValueError("invalid heights")
            error = np.abs(np.asarray(raw, float) - truth[:, None])
            valid = np.isfinite(error)
            paired = valid.all(axis=1)
            summary[key] = dict(
                attempts=error.size,
                measured=int(valid.sum()),
                passed=int((error <= 0.5).sum()),
                mae=float(error[valid].mean()) if valid.any() else None,
                paired_designs=int(paired.sum()),
                minus_box=interval(error[paired].mean(axis=1) - box[paired]),
            )
        results[name] = summary
    return dict(
        stage="after solver or direct measurement, no learned height",
        designs=len(cases),
        arms=results,
        box_minus_aligned={name: interval(boxes[name] - boxes["aligned"]) for name in ARMS[1:]},
    )


def render(summary):
    def cell(row):
        return f"{report.number(row['mae'])} ({report.counts(row['passed'], row['attempts'])})"

    rows = {key: [cell(summary["arms"][name][key]) for name in ARMS] for key in report.RUNGS}
    return report.table(
        rows, [f"{name} MAE mm (within 0.50 mm)" for name in ARMS], lambda row: row, labels=LABELS
    )


def run(root, models, output, verify=False):
    panel = {"confirmation": alignment.frozen()["confirmation"]}
    paths, stamp = metrology.inputs(root, models, panel)
    if not verify:
        private_io.private_output(output)
    nets = [axial.load(path) for path in paths]
    controls = metrology.Controls()
    cases = [evaluate(seed, truth, controls, nets) for seed, truth in panel["confirmation"]]
    summary = summarize(cases)
    for key, record in (("evidence", dict(inputs=stamp, cases=cases)), ("summary", summary)):
        if verify:
            if private_io.read_unique(output / f"{key}.json") != record:
                raise ValueError("replay mismatch")
        else:
            metrology.write(output, key, record)
    return render(summary)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "models", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    try:
        print(run(**vars(args)))
    except Exception:
        raise SystemExit(
            "Height study failed. Check local inputs, output and environment."
        ) from None
