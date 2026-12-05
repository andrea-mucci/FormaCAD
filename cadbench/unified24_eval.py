"""Paired synthetic topology, geometry and edit checks with fixed primary checkpoints."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import (
    benchmark22,
    correct22,
    geometry21_data as geo,
    organic16 as o,
    pipeline22,
    topology23 as top,
    topology23_train as old,
    unified22 as base,
    unified22_eval as edits,
    unified22_train as language,
    unified24 as u,
    unified24_train as train,
)


@torch.inference_mode()
def profiles(models, previous, batch):
    x, y, f = batch
    f = np.asarray(f)
    scores = top.profiles(previous, x)
    scores["gen23"] = scores.pop("network")
    for name, m in models.items():
        modes = {"both": [True, True]}
        if name == "primary":
            modes.update(points_only=[True, False], views_only=[False, True])
        for mode, mask in modes.items():
            pred = m.sections(x, torch.tensor(mask).expand(len(x), 2)).argmax(-1)
            scores[name + "_" + mode] = 4 * pred[:, :, 0] + pred[:, :, 1]
    for key, kwargs in (
        ("no_count_bias", dict(prior_bias=False)),
        ("no_previous_pair", dict(feedback=False)),
    ):
        pred = (
            models["primary"]
            .sections(x, torch.ones(len(x), 2, dtype=torch.bool), **kwargs)
            .argmax(-1)
        )
        scores[key] = 4 * pred[:, :, 0] + pred[:, :, 1]
    return {
        k: dict(
            all=old.scores(v, y),
            families={
                family: old.scores(v[f == family], y[f == family])
                for family in sorted(set(f.tolist()))
            },
        )
        for k, v in scores.items()
    }


def reconstruction(model, parent, correction, count=60):
    geometry = {
        k: []
        for k in ("primary", "parent_primary", "primary_corrected", "parent_primary_corrected")
    }
    for i in range(count):
        recipe, label, arrays = geo.example(i, test=True)
        source = geo.mesh(recipe)
        op = label["operation"]
        for key, m in (("primary", model), ("parent_primary", parent)):
            geometry[key].append(
                benchmark22.evaluate(source, op, lambda: pipeline22.initial(m, arrays))
            )
            geometry[key + "_corrected"].append(
                benchmark22.evaluate(
                    source, op, lambda: benchmark22.corrected(m, correction, arrays)
                )
            )
        if (i + 1) % 10 == 0:
            print("lofts", i + 1, flush=True)
    return {
        k: dict(
            mean_iou=float(np.mean([r["iou"] for r in rows])),
            failed=sum("failure" in r for r in rows),
            correct=sum(r["correct"] for r in rows),
        )
        for k, rows in geometry.items()
    }


def regression(models, parents, count=60):
    all_models = {**models, **{"parent_" + k: v for k, v in parents.items()}}
    phrases = [(text, key) for key, bank in language.PROBES.items() for text in bank]
    decisions = {k: [] for k in all_models}
    for i in range(count):
        recipe, label, arrays = geo.example(i, test=True)
        obs = recipe, label["operation"], arrays
        for key, m in all_models.items():
            decisions[key].extend(edits.evaluate(m, obs, phrases, "both"))
    return dict(
        designs=count,
        phrases=len(phrases),
        language={k: edits.summarize(v) for k, v in decisions.items()},
        agreement={
            group: edits.agreement([decisions[prefix + k] for k in models])
            for group, prefix in (("current", ""), ("parent", "parent_"))
        },
    )


def run(weights, parents, previous, correction, data, output):
    o.check(
        not output.exists()
        and 0 < len(weights) == len(parents)
        and len({o.digest(p.read_bytes()) for p in weights}) == len(weights),
        "supply a fresh output, distinct models and corresponding parents in order",
    )
    names = ["primary", *[f"repeat_{i}" for i in range(2, len(weights) + 1)]]
    models = dict(zip(names, map(u.load, weights), strict=True))
    generation22 = dict(zip(names, map(base.load, parents), strict=True))
    generation23 = top.load(previous)
    for w, parent in zip(weights, parents, strict=True):
        meta = json.loads(w.with_suffix(".json").read_text())
        o.check(meta["parent_sha256"] == o.digest(parent.read_bytes()), "parent mismatch")
    result = dict(
        parameters=sum(p.numel() for p in models["primary"].parameters()),
        topology={
            s: profiles(models, generation23, train.read(data / (s + ".pt")))
            for s in ("test", "shift", "novel")
        },
        regression=regression(models, generation22),
        geometry=reconstruction(
            models["primary"], generation22["primary"], correct22.load(correction)
        ),
    )
    o.write(output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "parents"):
        p.add_argument("--" + key, type=Path, nargs="+", required=True)
    for key in ("previous", "correction", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    os.umask(0o077)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
