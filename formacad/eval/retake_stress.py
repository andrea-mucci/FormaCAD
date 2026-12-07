"""Diagnostic stress on a fixed policy's requested axial retake. Never refit or reroute."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from formacad.data import recapture
from formacad.data.private_io import private_output, read_unique
from formacad.eval import cut_study, visibility
from formacad.eval import recapture as study
from formacad.models import view_request

ARMS = ("initial", "ideal", "persistent", "shift_one", "shift_two")


def perturb(views, action, arm):
    """Only the chosen image changes. Keep calibration fixed even for shifted returns."""
    if action not in (0, 1, 2) or arm not in ARMS:
        raise ValueError("unknown action or condition")
    initial = views[0]
    if action == 0 or arm == "initial":
        return initial
    repeat = views[action]
    if arm == "ideal":
        return repeat
    prefix = recapture.VIEWS[action - 1]
    mask = repeat[prefix + "mask"][2]
    depth = repeat[prefix + "depth_mm"][2]
    if arm == "persistent":
        keep = mask & initial[prefix + "mask"][2]
        values = np.where(keep, depth, 0)
    else:
        shift = 1 if arm == "shift_one" else 2
        keep, values = np.zeros_like(mask), np.zeros_like(depth)
        keep[:, shift:] = mask[:, :-shift]
        values[:, shift:] = depth[:, :-shift]
    return recapture.replace_view(initial, prefix, values, keep)


def run(original, expanded, weights, root, policy, output, verify=False):
    if not verify:
        private_output(output)
    torch.set_num_threads(1)
    net, fit = view_request.restore(policy / "request.pt", recapture.verify(root))
    controls, nets = study.frozen(original, expanded, weights)
    actions = []
    cases = {arm: [] for arm in ARMS}
    for index in range(recapture.COUNTS["test"]):
        target, views = recapture.load(root, "test", index)
        action = view_request.decide(view_request.evidence(views[0]), net, fit["threshold"])
        actions.append(action)
        for arm in ARMS:
            obs = perturb(views, action, arm)
            cases[arm].append(study.classify(target, obs, controls, nets))
    original_run = read_unique(policy / "evidence.json")
    if actions != original_run["actions"]["learned"] or any(
        json.loads(json.dumps(cases[arm], allow_nan=False)) != original_run["cases"][prior]
        for arm, prior in (("initial", "initial"), ("ideal", "learned"))
    ):
        raise ValueError("frozen policy or control predictions changed")
    summary = dict(
        actions=[actions.count(i) for i in range(3)],
        arms={
            arm: dict(
                spatial_matches=sum(rows[0]["solver"] is not None for _, _, rows in scored),
                score=visibility.score(scored),
                changes=study.transitions(cases["initial"], scored),
                vs_initial=visibility.paired(cases["initial"], scored),
            )
            for arm, scored in cases.items()
        },
    )
    for name, obj in (("evidence", dict(actions=actions, cases=cases)), ("summary", summary)):
        path = output / f"{name}.json"
        payload = json.dumps(obj, allow_nan=False)
        if verify:
            if read_unique(path) != json.loads(payload):
                raise ValueError("changed evidence or summary")
        else:
            path.write_text(payload)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "expanded", "weights", "root", "policy", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--verify", action="store_true")
    os.umask(0o077)
    try:
        result = run(**vars(parser.parse_args()))
    except Exception:
        raise SystemExit(
            "Diagnostic failed. Check private releases, policy replay and destination."
        ) from None
    print(json.dumps(result["actions"]))
    for name, arm in result["arms"].items():
        print(name, arm["spatial_matches"])
        print(cut_study.render(arm["score"]).replace("Correct genus", "Matched genus"))
        print(json.dumps(arm["changes"]))
