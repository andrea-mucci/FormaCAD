"""Paired six-rung evaluation on new axial designs and a separate unsupported-shape challenge."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from formacad.data import axial_examples as data, visible_samples
from formacad.eval.baselines import RUNGS, risk_curve
from formacad.eval.bench_v1 import families, sensor
from formacad.kernel import axial_program as kernel
from formacad.kernel.section_loft import tessellate
from formacad.models import axial, train_axial
from formacad.solvers import axial_fit

FIELDS = (*kernel.DIMENSIONS, "x", "y", "z")
FAILURES = (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)
LIMIT = 0.5


def values(program):
    return np.array([*(program[k] for k in kernel.DIMENSIONS), *program["center"]])


def measure(obs, proposal, truth=None, exchange=False):
    actual = kernel.measure(kernel.build(proposal))
    score = axial_fit.confidence(obs, proposal)
    if not np.isfinite(score):
        raise ValueError("invalid discrepancy")
    result = dict(score=float(score))
    if truth is None:
        return result
    errors = abs(values(actual) - values(truth))
    topology = actual["genus"] == int(truth["through"])
    operations = topology and actual["solid"] == truth["solid"]
    result.update(
        errors=errors.tolist(),
        topology=topology,
        operations=operations,
        passed=bool(operations and errors.max() <= LIMIT),
        blind=not truth["through"],
    )
    if exchange:
        result.update(reopened=False, edited=False)
        try:
            with tempfile.TemporaryDirectory() as folder:
                kernel.export(proposal, Path(folder) / "draft")
                result["reopened"] = True
                edited = kernel.edit(
                    proposal, width=proposal["width"] * 1.1, height=proposal["height"] * 1.1
                )
                kernel.export(edited, Path(folder) / "edit")
                result["edited"] = True
        except FAILURES:
            pass
    return result


def attempt(fn):
    try:
        return fn()
    except FAILURES:
        return None


def case(controls, nets, obs, truth=None):
    # Only the scoring function ever receives the reference. Keep failed attempts.
    neutral = controls.median(obs)
    fixed = {
        key: attempt(lambda: measure(obs, getattr(controls, key)(obs), truth)) for key in RUNGS[:3]
    }
    fixed["solver"] = attempt(lambda: measure(obs, axial_fit.refine(obs, neutral), truth))
    rows = []
    for net in nets:
        draft = attempt(lambda: axial.predict(net, obs))
        raw = fitted = None
        if draft is not None:
            raw = attempt(lambda: measure(obs, draft, truth, exchange=truth is not None))
            fitted = attempt(lambda: measure(obs, axial_fit.refine(obs, draft), truth))
        rows.append(dict(**fixed, network=raw, network_solver=fitted))
    return rows


def thresholds(validation):
    """Select the top quarter by discrepancy on validation alone. Include boundary ties."""
    limits = []
    for lineage in zip(*validation, strict=True):
        row = {}
        for key in RUNGS:
            scores = sorted((r[key]["score"] for r in lineage if r[key]), reverse=True)
            row[key] = scores[min(len(scores), max(1, len(lineage) // 4)) - 1] if scores else None
        limits.append(row)
    return limits


def selected(cases, limits, key):
    return [
        r[key]
        for paired in cases
        for r, cut in zip(paired, limits, strict=True)
        if r[key] and cut[key] is not None and r[key]["score"] >= cut[key]
    ]


def average(rows):
    return np.mean(rows, axis=0).tolist() if rows else None


def summary(cases, unsupported, limits):
    flat = [r for pair in cases for r in pair]
    n = len(flat)
    if not n or any(set(r) != set(RUNGS) for r in flat):
        raise ValueError("incomplete ladder")
    output = {}
    for key in RUNGS:
        valid = [r[key] for r in flat if r[key]]
        paired = [
            np.subtract(r[key]["errors"], r["box"]["errors"]) for r in flat if r[key] and r["box"]
        ]
        accepted = selected(cases, limits, key)
        blind = [v["errors"][4] for v in valid if v["blind"]]
        output[key] = dict(
            attempts=n,
            measured=len(valid),
            mae=average([r["errors"] for r in valid]),
            paired=len(paired),
            minus_box=average(paired),
            blind_depth_mae=average(blind),
            blind_count=len(blind),
            **{k: sum(int(r[k]) for r in valid) for k in ("topology", "operations", "passed")},
            risk_curve=risk_curve(
                [v["score"] for v in valid], np.asarray([v["passed"] for v in valid], dtype=bool), n
            ),
            selected=len(accepted),
            wrong=sum(not v["passed"] for v in accepted),
            unsupported_attempts=sum(map(len, unsupported)),
            unsupported_selected=len(selected(unsupported, limits, key)),
            unsupported_measured=sum(bool(r[key]) for pair in unsupported for r in pair),
        )
    raw = [r["network"] for r in flat if r["network"]]
    exchange = {k: sum(r[k] for r in raw) for k in ("reopened", "edited")}
    # Both fits see each design. Resample designs, preserving all within-design correlations.
    rng = np.random.default_rng(4403)
    idx = rng.integers(len(cases), size=(5000, len(cases)))
    contrasts = {}
    for metric in ("passed", "operations"):
        scores = np.array(
            [
                [np.mean([int(bool(r[k] and r[k][metric])) for r in pair]) for k in RUNGS]
                for pair in cases
            ]
        )
        delta = scores[:, 4, None] - scores[:, [1, 2, 3]]
        ci = np.quantile(delta[idx].mean(1), [0.025, 0.975], axis=0)
        contrasts[metric] = {
            k: [float(delta[:, i].mean()), *ci[:, i].tolist()] for i, k in enumerate(RUNGS[1:4])
        }
    return dict(rungs=output, step_round_trip=exchange, network_minus=contrasts)


@torch.inference_mode()
def ablation(net, obs, truth):
    cloud, profile, aspect = (v[None] for v in axial.features(obs))
    rows = []
    for points, rays in (
        (cloud, profile),
        (torch.zeros_like(cloud), profile),
        (cloud, torch.zeros_like(profile)),
    ):
        prediction = axial.decode(obs, net(points, rays, aspect)[0])
        rows.append(
            [
                int(
                    prediction["solid"] == truth["solid"]
                    and prediction["through"] == truth["through"]
                ),
                abs(prediction["diameter"] - truth["diameter"]),
            ]
        )
    return rows


def run(root, models, output, rays_only=False):
    train_axial.private_output(output)
    if data.verify(root) != data.COUNTS:
        raise ValueError("full release required")
    stamp = train_axial.fingerprint(root)
    nets = []
    for seed in (4401, 4402):
        path = models / f"{seed}.pt"
        meta = torch.load(path, map_location="cpu", weights_only=True)
        if meta.get("rays_only", False) or meta["seed"] != seed or meta["training_sha256"] != stamp:
            raise ValueError("wrong lineage")
        nets.append(axial.load(path))
    controls = axial_fit.Controls(
        [data.load(root, "train", i) for i in range(data.COUNTS["train"])]
    )
    validation = [
        case(controls, nets, data.load(root, "validation", i)[1])
        for i in range(data.COUNTS["validation"])
    ]
    cases = []
    ablations = []
    for i in range(data.COUNTS["test"]):
        truth, obs = data.load(root, "test", i)
        if rays_only:
            obs = visible_samples.from_rays(obs, [4404, i])
        cases.append(case(controls, nets, obs, truth))
        ablations.extend(ablation(net, obs, truth) for net in nets)
    unsupported = []
    for spec in families.cases():
        obs = sensor.observe(tessellate(families.build(spec)), spec["seed"])
        if rays_only:
            obs = visible_samples.from_rays(obs, [4405, spec["seed"]])
        unsupported.append(case(controls, nets, obs))
    if len(unsupported) != 54 or families.fingerprint() != families.FINGERPRINT:
        raise ValueError("changed challenge")
    evidence = dict(
        rays_only=rays_only,
        private=True,
        release=data.digest(root / "manifest.json"),
        weights=[data.digest(models / f"{s}.pt") for s in (4401, 4402)],
        validation=validation,
        cases=cases,
        unsupported=unsupported,
        ablations=ablations,
    )
    result = aggregate(evidence)
    for name, value in (("evidence", evidence), ("summary", result)):
        (output / f"{name}.json").write_text(json.dumps(value, allow_nan=False, indent=2))
    return {k: [r["passed"], r["attempts"]] for k, r in result["rungs"].items()}


def aggregate(evidence):
    validation, cases, unsupported, ablations = (
        evidence[k] for k in ("validation", "cases", "unsupported", "ablations")
    )
    rays_only = evidence["rays_only"]
    if type(rays_only) is not bool or (
        len(validation),
        len(cases),
        len(unsupported),
        len(ablations),
    ) != (96, 128, 54, 256):
        raise ValueError("missing evaluation cases")
    for pair in validation + cases + unsupported:
        if (
            len(pair) != 2
            or any(set(r) != set(RUNGS) for r in pair)
            or any(pair[0][k] != pair[1][k] for k in RUNGS[:4])
        ):
            raise ValueError("inconsistent paired controls")
    limits = thresholds(validation)
    return dict(
        rays_only=rays_only,
        designs=len(cases),
        fits=2,
        fields=list(FIELDS),
        limit_mm=LIMIT,
        legacy_priors=False,
        supplied_measurements=False,
        automatic_actions=False,
        thresholds=limits,
        ablation=dict(
            zip(
                ("full", "zero_points", "zero_profile"),
                np.mean(ablations, axis=0).tolist(),
                strict=True,
            )
        ),
        by_seed=[
            {k: sum(bool(pair[i][k] and pair[i][k]["passed"]) for pair in cases) for k in RUNGS}
            for i in range(2)
        ],
        **summary(cases, unsupported, limits),
    )


def verify(root, models, output):
    evidence = json.loads((output / "evidence.json").read_text())
    if (
        data.verify(root) != data.COUNTS
        or evidence["private"] is not True
        or evidence["release"] != data.digest(root / "manifest.json")
        or evidence["weights"] != [data.digest(models / f"{s}.pt") for s in (4401, 4402)]
        or aggregate(evidence) != json.loads((output / "summary.json").read_text())
    ):
        raise ValueError("changed evaluation evidence")
    return dict(verified=True, rays_only=evidence["rays_only"])


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "models", "output"):
        parser.add_argument(k, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--rays-only",
        action="store_true",
        help="Replace test and challenge samples with unprojected observed rays. Keep training and validation fixed.",
    )
    modes.add_argument(
        "--verify",
        action="store_true",
        help="Check retained input hashes and recompute the aggregate without inference.",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            verify(args.root, args.models, args.output)
            if args.verify
            else run(args.root, args.models, args.output, args.rays_only)
        )
    )
