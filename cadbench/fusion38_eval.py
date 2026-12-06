"""Score a frozen private fusion study on a subsequently screened Git release."""

import argparse
import os
from pathlib import Path

import torch

from . import fusion38_data as data, fusion38_prepare as prep, fusion38_train as train
from . import organic16 as o, segment35 as s
from .organic16_mesh import check


def run(dataset, study, git, output, device):
    manifest = s.read(dataset / "manifest.json")
    summary = s.read(study / "summary.json")
    check(
        summary["dataset"] == o.digest((dataset / "manifest.json").read_bytes()), "changed dataset"
    )
    hashes = {(r["seed"], r["method"]): r["weights"] for r in summary["runs"]}
    for seed in train.SEEDS:
        for method in ("topology", "plain"):
            path = study / f"{seed}-{method}.pt"
            check(o.digest(path.read_bytes()) == hashes[seed, method], "changed checkpoint")
    required = manifest["training_indexes"] + manifest["protected_indexes"]
    rows, index = prep.git_rows(git, required, [])
    check(index not in required, "release already used")
    output.mkdir(parents=True)
    cache = output / "cache"
    cache.mkdir()
    fresh = [data.cache((cache, "real", r)) for r in rows]
    train.validate(dict(**manifest["groups"], fresh=fresh))
    results = []
    for seed in train.SEEDS:
        results.extend(train.score(cache, {"fresh": fresh}, study, seed, device, fields=output))
    o.write(
        output / "summary.json",
        dict(
            private=True,
            study=o.digest((study / "summary.json").read_bytes()),
            index=index,
            meshes=len(rows),
            projects=len({r["project_id"] for _, r, _ in rows}),
            results=results,
            means=train.aggregate(results),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "study", "git", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    os.umask(0o077)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
