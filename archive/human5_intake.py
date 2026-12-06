"""Adapt the public Gen-5 adviser on consented, reviewed records for private local use."""

import argparse
import json
from pathlib import Path
import re

import torch

from . import human4 as h, human4_intake as intake, human5
from .hybrid_native import require


def check_public(train, test, public):
    require(all(r["task"] == "intent" for r in train + test), "Use human4_intake for boundary data")

    def key(r):
        return tuple(re.findall("[a-z0-9]+", r["text"].lower()))

    known = {key(r) for r in public}
    require(
        all(key(r) not in known for r in train + test),
        "Do not copy historical training or evaluation examples",
    )


def adapt(train_paths, test_paths, repo, folder=None, out=None, reviewed=False):
    require(out is None or reviewed, "Review labels, rights and split independence before fitting")
    train, test = intake.collect(train_paths, test_paths)
    public = human5.records(repo, folder)
    check_public(train, test, public)
    report = dict(scope="private local use only", train=len(train), test=len(test))
    if out is None:
        return report
    torch.set_num_threads(1)
    base = [r for r in public if r["split"] == "train"]
    checkpoint = h.fit(base + train)
    report.update(
        public_train=len(base),
        before=intake.score_intent(h.load(human5.WEIGHTS), test),
        after=intake.score_intent(h.Adviser(checkpoint), test),
    )
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    torch.save(checkpoint, out / "intent.pt")
    (out / "aggregate.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", nargs="+", type=Path, required=True)
    p.add_argument("--test", nargs="+", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--freecad", type=Path, help="Optional offline checkout of FreeCAD 0.19")
    p.add_argument("--reviewed", action="store_true")
    p.add_argument("--output", type=Path, help="Fresh private directory. Omit to validate only.")
    a = p.parse_args()
    print(json.dumps(adapt(a.train, a.test, a.repo, a.freecad, a.output, a.reviewed), indent=2))
