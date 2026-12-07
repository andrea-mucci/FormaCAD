"""Replay the historical height head against a two-plane measurement on two frozen panels."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from formacad.data import fluted, private_io
from formacad.eval import baselines, report
from formacad.eval.bench_v1 import families, sensor
from formacad.eval.height import interval
from formacad.kernel.section_loft import tessellate
from formacad.models import feedback_encoder
from formacad.solvers import cap_height


def observations(dataset):
    groups = baselines.archive(dataset)
    for index in baselines.TEST:
        yield (
            "historical",
            fluted.design(index)["height_mm"],
            baselines.capture(index, dataset, groups),
        )
    if families.fingerprint() != families.FINGERPRINT:
        raise ValueError("independent panel changed")
    for spec in families.cases():
        obs = sensor.observe(tessellate(families.build(spec)), spec["seed"])
        # The original sensor perturbs rays and normals but leaves XYZ exact.
        rng = np.random.default_rng([4804, spec["seed"]])
        obs["points_mm"] += rng.normal(0, 0.10, obs["points_mm"].shape)
        yield spec["family"], spec["params"]["height"], obs


def attempt(fn):
    try:
        return float(fn())
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
        return None


def one(obs, controls, nets, *, legacy):
    if legacy is not True:
        raise ValueError("historical inputs require explicit opt-in")
    drafts = []
    for net in nets:
        try:
            drafts.append(feedback_encoder.predict(net, obs))
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError):
            drafts.append(None)
    absent = obs["normals"][:, 2] > -0.9
    partial = {k: obs[k][absent] for k in ("points_mm", "normals")}
    return dict(
        median=[controls.median["height_mm"]],
        box=[controls.box(obs)["height_mm"]],
        nearest=[controls.nearest(obs)["height_mm"]],
        solver=[attempt(lambda: cap_height.measure(obs)["height_mm"])],
        network=[draft["height_mm"] if draft else None for draft in drafts],
        network_solver=[
            attempt(lambda d=draft: cap_height.reviewed_height(obs, d)["candidate"]["height_mm"])
            if draft
            else None
            for draft in drafts
        ],
        missing_lower=[attempt(lambda: cap_height.measure(partial)["height_mm"])],
    )


def summarize(cases):
    if not cases:
        raise ValueError("empty panel")
    results = {}
    truth = np.array([r["truth"] for r in cases])
    box = abs(np.array([r["values"]["box"][0] for r in cases]) - truth)
    if not np.isfinite(box).all():
        raise ValueError("missing control")
    for key in (*report.RUNGS, "missing_lower"):
        values = np.asarray([r["values"][key] for r in cases], float)
        if (
            values.shape != (len(cases), 2 if key in ("network", "network_solver") else 1)
            or np.isinf(values).any()
        ):
            raise ValueError("wrong attempt count or invalid value")
        errors = abs(values - truth[:, None])
        valid = np.isfinite(errors)
        paired = valid.all(axis=1)
        results[key] = dict(
            attempts=errors.size,
            returned=int(valid.sum()),
            passed=int((errors <= 0.5).sum()),
            mae=float(errors[valid].mean()) if valid.any() else None,
            paired_designs=int(paired.sum()),
            minus_box=interval(errors[paired].mean(1) - box[paired]),
        )
    return results


def run(study, output, *, legacy=False, verify=False):
    if legacy is not True:
        raise ValueError("historical priors require consent")
    dataset = study / "data"
    paths = [study / f"study{i}" / "feedback.pt" for i in (1, 2)]
    baselines.verified_weights(paths, dataset)
    inputs = [dataset / "manifest.json", *paths]
    stamp = list(map(baselines.digest, inputs))
    if not verify:
        private_io.private_output(output)
    controls = baselines.Baselines(dataset)
    nets = list(map(feedback_encoder.load, paths))
    rows = [
        dict(family=name, truth=truth, values=one(obs, controls, nets, legacy=legacy))
        for name, truth, obs in observations(dataset)
    ]
    if stamp != list(map(baselines.digest, inputs)):
        raise ValueError("inputs changed")
    panels = {
        name: [r for r in rows if r["family"] == name]
        for name in ("historical", *families.FAMILIES)
    }
    if [len(v) for v in panels.values()] != [96, 18, 18, 18]:
        raise ValueError("incomplete panels")
    panels["independent"] = [r for r in rows if r["family"] != "historical"]
    summary = {name: summarize(group) for name, group in panels.items()}
    for key, value in dict(
        evidence=dict(inputs=stamp, legacy_network_priors=True, rows=rows), summary=summary
    ).items():
        path = output / f"{key}.json"
        if verify:
            if private_io.read_unique(path) != value:
                raise ValueError("replay mismatch")
        else:
            path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-legacy-priors", required=True, dest="legacy", action="store_true")
    parser.add_argument("--verify", action="store_true")
    try:
        print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False))
    except Exception:
        raise SystemExit("Height replay failed. Check private inputs and destination.") from None
