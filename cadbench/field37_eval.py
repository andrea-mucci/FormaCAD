"""Evaluate frozen occupancy weights on a later, independently screened release."""

import argparse
import os
from pathlib import Path
import torch

from . import field27, field37, field37_train as train, segment35 as s
from .organic16_mesh import check


def frozen(study, base, history):
    summary = s.read(study / "summary.json")
    indexes = s.intake32.indexes(history)
    check(
        len(set(indexes)) == len(history)
        and summary["training_indexes"]
        and set(summary["training_indexes"] + summary["protected_indexes"]) <= set(indexes),
        "incomplete exclusion history",
    )
    check(s.o.digest(base.read_bytes()) == summary["base_sha256"], "changed baseline")
    nets = {"baseline": field37.model(field27.load(base)).eval()}
    for seed in train.SEEDS:
        path = study / f"{seed}.pt"
        check(s.o.digest(path.read_bytes()) == summary["weights"][str(seed)], "changed weights")
        state = torch.load(path, map_location="cpu", weights_only=True)
        check(
            state["seed"] == seed
            and all(
                state[k] == summary[k]
                for k in (
                    "training_indexes",
                    "training_meshes",
                    "protected_indexes",
                    "test_meshes",
                    "base_sha256",
                )
            ),
            "inconsistent checkpoint lineage",
        )
        nets[str(seed)] = field37.load(path)
    return summary, nets


def run(study, base, history, release, reviews, output, git_policy=None):
    check(not output.exists(), "use a fresh report")
    before = s.intake32.indexes(history + [release / "bounded"])
    summary, nets = frozen(study, base, history)
    if git_policy is None:
        count = s.intake33.run(reviews, "evaluation_only", history, release, verify=True)
    else:
        count = s.intake32.verify(
            release, "evaluation_only", history, reviews, policy=s.read(git_policy)
        )
    rows = s.cohort(release, train=False)
    old = set(summary["training_meshes"] + summary["test_meshes"])
    check(
        count == len(rows) > 0 and all(fp not in old for _, fp in rows), "overlap or missing mesh"
    )
    results = train.score([(release, row, fp) for row, fp in rows], nets)
    check(s.intake32.indexes(history + [release / "bounded"]) == before, "changed release")
    s.o.write(
        output,
        dict(
            private=True,
            weights=summary["weights"],
            base_sha256=summary["base_sha256"],
            training_indexes=summary["training_indexes"],
            evaluation_index=before[-1],
            meshes=count,
            creators=len({r["creator_id"] for r, _ in rows}),
            projects=len({r["project_id"] for r, _ in rows}),
            results=results,
            means=train.aggregate(results),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "base", "release", "reviews", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--history", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--git-policy", type=Path, help="For Git releases, pass evidence root as --reviews"
    )
    os.umask(0o077)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
