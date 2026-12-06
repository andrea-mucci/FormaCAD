"""Measure sensitivity to initialization and minibatch order on the frozen scaling prompts."""

import argparse
import json
from pathlib import Path

import torch

from . import scaling12 as study
from .hybrid_native import require

PRIMARY = Path(__file__).resolve().parents[1] / "results/gen12/scaling.json"
SEEDS = (1204, 1205)


def repeat(folder, seed, baseline):
    paths = {name: folder / f"{seed}_{name}.pt" for name in study.SIZES}
    checkpoints = {}
    for name, path in paths.items():
        base = baseline["checkpoints"][name]
        obj = torch.load(path, map_location="cpu", weights_only=True)
        require(
            obj["architecture"] == base["architecture"]
            and obj["synthetic"] == base["synthetic"]
            and not obj["extra"],
            "Training setup mismatch",
        )
        require(obj["vocab"] == study.model.load(study.SIZES[name])[1], "Vocabulary mismatch")
        require(len(obj["loss"]) == len(base["loss"]), "Schedule mismatch")
        checkpoints[name] = dict(sha256=study.digest(path), loss=obj["loss"])
    rows = []
    for task in baseline["rows"]:
        scores = {}
        for name, path in paths.items():
            for constrained in (True, False):
                key = name if constrained else name + "_raw"
                scores[key] = study.evaluate(task, study.model, path, constrained)
        rows.append(task | dict(scores=scores))
    return dict(
        seed=seed,
        checkpoints=checkpoints,
        totals=study.summarize(rows),
        scores=[r["scores"] for r in rows],
    )


def run(folder):
    torch.set_num_threads(1)
    base = json.loads(PRIMARY.read_text())
    return dict(
        primary_sha256=study.digest(PRIMARY),
        primary_seed=1202,
        criterion="Scores align by row index with scaling.json. Each repeat refits both sizes on the same synthetic corpus with a different seed. Published weights retain the original seed.",
        repeats=[repeat(folder, seed, base) for seed in SEEDS],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(run(p.parse_args().folder), indent=2, sort_keys=True, allow_nan=False))
