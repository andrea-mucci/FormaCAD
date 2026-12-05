"""Compare frozen and adaptive count predictions and check inherited geometry and edit paths."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import adaptive25 as a, organic16 as o, topology23_train as t, unified24 as u
from . import unified24_eval as previous, unified24_train as train
from .organic16_mesh import check


def ids(values):
    counts = values.argmax(-1)
    return counts[..., 0] * 4 + counts[..., 1]


@torch.inference_mode()
def score(models, x, y):
    both = torch.ones(len(x), 2, dtype=torch.bool)
    primary = models[0]
    inputs = primary.evidence(x, both)
    estimates = inputs[-1]
    probs, weights = primary.attention25(*inputs)
    predictions = {name: ids(estimates[:, :, :, i]) for i, name in enumerate(a.SOURCES)}
    predictions.update(adaptive=ids(probs), uniform=ids(estimates.mean(-2)))
    for key, mask in [("points_only", [True, False]), ("views_only", [False, True])]:
        predictions[key] = ids(primary.sections(x, torch.tensor(mask).expand(len(x), 2)))
    for i, model in enumerate(models[1:], 2):
        predictions[f"repeat_{i}"] = ids(model.sections(x, both))
    report = {k: t.scores(v, y) for k, v in predictions.items()}
    delta = (
        (predictions["adaptive"] == y).all(1).int() - (predictions["history"] == y).all(1).int()
    ).numpy()
    boot = np.random.default_rng(25).choice(delta, (10000, len(delta))).mean(1)
    return dict(
        scores=report,
        mean_attention=weights.mean((0, 1)).tolist(),
        recovered=int((delta > 0).sum()),
        lost=int((delta < 0).sum()),
        paired_exact_change=float(delta.mean()),
        interval95=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


@torch.inference_mode()
def unchanged(model, parent):
    # Verify every inherited tensor, then exercise both output paths with actual test observations.
    for key, value in parent.state_dict().items():
        check(torch.equal(model.state_dict()[key], value), "changed parent weights")
    for i in range(60):
        _, _, arrays = previous.geo.example(i, test=True)
        x, m, _ = previous.base.g.observe(arrays, ("points", "views"))
        words = torch.from_numpy(previous.base.encode("close this opening"))[None]
        args = torch.from_numpy(x)[None], torch.from_numpy(m)[None], words
        check(
            all(torch.equal(x, y) for x, y in zip(model(*args), parent(*args), strict=True)),
            "loft or edit outputs changed",
        )


def run(weights, parents, data24, extra, output):
    check(
        len(weights) == len(parents) > 0 and not output.exists(),
        "need paired checkpoints and fresh output",
    )
    models = []
    old = []
    for w, p in zip(weights, parents, strict=True):
        check(
            json.loads(w.with_suffix(".json").read_text())["parent"] == o.digest(p.read_bytes()),
            "wrong parent",
        )
        m, b = a.load(w), u.load(p)
        unchanged(m, b)
        models.append(m)
        old.append(b)
    names = [f"fit_{i + 1}" for i in range(len(models))]
    reg = previous.regression(
        dict(zip(names, models, strict=True)), dict(zip(names, old, strict=True))
    )
    check(reg["agreement"]["current"] == reg["agreement"]["parent"], "changed agreement")
    for key in names:
        check(reg["language"][key] == reg["language"]["parent_" + key], "changed edit decisions")
    result = dict(
        parameters=sum(p.numel() for p in models[0].parameters()),
        trainable=sum(p.numel() for p in models[0].parameters() if p.requires_grad),
        sources=list(a.SOURCES),
        unchanged_parent_tensors=True,
        identical_joint_output_designs_per_fit=60,
        edit_regression=reg,
        splits={},
    )
    for name in ("test", "shift", "novel", "stress"):
        path = (extra if name == "stress" else data24) / (name + ".pt")
        r = score(models, *train.read(path)[:2])
        result["splits"][name] = r
        print(name, {k: v["exact_designs"] for k, v in r["scores"].items()}, flush=True)
    o.write(output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "parents"):
        p.add_argument("--" + k, type=Path, nargs="+", required=True)
    for k in ("data24", "extra", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    os.umask(0o077)
    torch.set_num_threads(2)
    run(**vars(p.parse_args()))
