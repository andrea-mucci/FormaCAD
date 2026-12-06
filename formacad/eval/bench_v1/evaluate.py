"""Score the original fluted estimators on independent OCCT families without alignment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from formacad.cli import field_generation
from formacad.kernel import section_loft, channel_step, sections
from formacad.solvers import metric_fit
from formacad.data.mesh_io import depth_views
from formacad.eval.baselines import Baselines, RUNGS, risk_curve
from . import families, sensor

STAGES = dict(
    median="constant",
    box="bounding-box estimate",
    nearest="retrieval",
    solver="after solver",
    network="raw network",
    network_solver="after solver",
)
LIMIT_MM = 0.5


def measure(shape):
    if not shape.isValid() or shape.Volume() <= 0:
        raise ValueError("invalid solid")
    box = metric_fit.bounds(shape)
    holes = [0, 0]
    for face in shape.Faces():
        if face.geomType() != "PLANE":
            continue
        z = metric_fit.bounds(face)[:, 2]
        for side, level in enumerate(box[:, 2]):
            if np.max(abs(z - level)) < 1e-5:
                holes[side] += len(face.innerWires())
    # genus() refuses anything except one solid with one closed shell.
    return dict(bounds=box, betti=(1, sections.genus(shape), 0), caps=tuple(holes))


def agreement(tri, obs):
    """Observable confidence only. Score silhouettes and depth jointly, with no label or pose correction."""
    pitch = float(obs["pitch_mm"])
    depth, mask, _ = depth_views(tri, dict(center_mm=obs["center_mm"], extent_mm=[62 * pitch] * 3))
    hits = mask & obs["mask"] & (abs(depth - obs["depth_mm"]) <= pitch)
    return float(hits.sum() / (mask | obs["mask"]).sum())


def diagnostic_overlap(reference, prediction, boxes):
    import warnings

    low = boxes[:, 0].min(0)
    high = boxes[:, 1].max(0)
    center = (high + low) / 2
    span = high - low
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        a, b = [field_generation.raster(tri, center, span, 48) for tri in (reference, prediction)]
    return float((a & b).sum() / max(1, (a | b).sum()))


def score(reference, tri, obs, recipe):
    shape = channel_step.build(recipe)
    measured = measure(shape)
    candidate = section_loft.tessellate(shape)
    boxes = np.stack([reference["bounds"], measured["bounds"]])
    errors = abs(np.ptp(boxes[0], axis=0) - np.ptp(boxes[1], axis=0))
    topology = measured["betti"] == reference["betti"]
    layout = topology and measured["caps"] == reference["caps"]
    # A missing projection is evidence of poor fit. It must not erase a measurable solid.
    try:
        confidence = agreement(candidate, obs)
    except (ValueError, RuntimeError):
        confidence = 0.0
    return dict(
        errors=errors.tolist(),
        topology=topology,
        layout=layout,
        passed=bool(layout and errors.max() <= LIMIT_MM),
        confidence=confidence,
        iou48=diagnostic_overlap(tri, candidate, boxes),
    )


@lru_cache(maxsize=1)
def load_network(weights):
    from formacad.models import feedback_encoder

    net = feedback_encoder.load(weights)
    if net.arm != "feedback":
        raise ValueError("expected frozen feedback checkpoint")
    return net


def estimates(baseline, obs, weights, allow_legacy_priors):
    """Keep exact-normal and zero-datum features behind explicit opt-in on every call path."""
    result = {"median": baseline.median}
    for key, fn in (("box", baseline.box), ("nearest", baseline.nearest)):
        try:
            result[key] = fn(obs)
        except (ValueError, RuntimeError, ArithmeticError):
            pass
    if allow_legacy_priors is not True:
        return result
    from formacad.solvers import fluted_fit
    from formacad.models import feedback_encoder

    net = load_network(weights)
    try:
        result["network"] = feedback_encoder.predict(net, obs)
    except (ValueError, RuntimeError, ArithmeticError):
        pass
    for start, end in (("median", "solver"), ("network", "network_solver")):
        if start in result:
            try:
                result[end] = fluted_fit.refine(obs, result[start])[0]
            except (ValueError, RuntimeError, ArithmeticError):
                pass
    return result


def initialize(baseline, weights, legacy):
    global SETTINGS
    torch.set_num_threads(1)
    SETTINGS = (baseline, weights, legacy)


def one(case):
    baseline, weights, legacy = SETTINGS
    # Reference construction failure invalidates the benchmark. Never replace a difficult case.
    shape = families.build(case)
    measured = measure(shape)
    tri = section_loft.tessellate(shape)
    obs = sensor.observe(tri, case["seed"])
    guesses = estimates(baseline, obs, weights, legacy)
    row = {}
    for name, recipe in guesses.items():
        try:
            row[name] = score(measured, tri, obs, recipe)
        except (ValueError, RuntimeError, ArithmeticError):
            pass
    return case["family"], row


def summarize(rows, legacy):
    attempts = len(rows)
    if not attempts or set(STAGES) != set(RUNGS):
        raise ValueError("incomplete protocol")
    summary = {}
    for name in RUNGS:
        enabled = legacy or name in ("median", "box", "nearest")
        values = [r[name] for r in rows if name in r]
        n = len(values)
        pairs = [(r[name], r["box"]) for r in rows if name in r and "box" in r]
        delta = [np.subtract(v["errors"], b["errors"]) for v, b in pairs]
        scores = [v["confidence"] for v in values]
        curves = {
            k: risk_curve(scores, [v[k] for v in values], attempts) for k in ("passed", "topology")
        }
        summary[name] = dict(
            stage=STAGES[name],
            enabled=enabled,
            attempts=attempts,
            measured=n,
            failures=attempts - n if enabled else None,
            exact_betti=sum(v["topology"] for v in values),
            matching_caps_and_betti=sum(v["layout"] for v in values),
            within_limit=sum(v["passed"] for v in values),
            measured_mae_mm=np.mean([v["errors"] for v in values], axis=0).tolist() if n else None,
            matched_box_cases=len(pairs),
            minus_box_mae_mm=np.mean(delta, axis=0).tolist() if pairs else None,
            spans_within_limit=np.sum(
                [np.asarray(v["errors"]) <= LIMIT_MM for v in values], axis=0
            ).tolist()
            if n
            else [0] * 3,
            diagnostic_iou48_zero_on_failure=sum(v["iou48"] for v in values) / attempts
            if enabled
            else None,
            risk_coverage=curves,
        )
    return summary


def run(output, workers, dataset=None, weights=None, allow_legacy_priors=False):
    if not 1 <= workers <= 8 or bool(weights) is not allow_legacy_priors:
        raise ValueError("legacy rows require both explicit opt-in and weights")
    if output.exists() or families.fingerprint() != families.FINGERPRINT:
        raise ValueError("choose fresh output and frozen cases")
    baseline = Baselines(dataset)
    if allow_legacy_priors:
        load_network(weights)
    cases = list(families.cases())
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(baseline, weights, allow_legacy_priors)
    ) as pool:
        rows = list(pool.map(one, cases))
    by_family = {
        k: summarize([r for family, r in rows if family == k], allow_legacy_priors)
        for k in families.FAMILIES
    }
    report = dict(
        version=families.VERSION,
        sensor=sensor.SETTINGS,
        allow_legacy_priors=allow_legacy_priors,
        gated_features=["near-exact normal thresholds", "zero base elevation"],
        constrained_output_frame="unchanged historical fluted family for every row",
        supplied_measurements=False,
        step_round_trip=False,
        languages_evaluated=False,
        limit_mm=LIMIT_MM,
        families=by_family,
        aggregate=summarize([r for _, r in rows], allow_legacy_priors),
    )
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    return len(rows)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--allow-legacy-priors", action="store_true")
    try:
        count = run(**vars(parser.parse_args()))
    except Exception as exc:
        print("Benchmark incomplete.", type(exc).__name__, file=sys.stderr)
        return 1
    print("Completed", count, "attempts per rung. Disabled rows remain explicitly marked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
