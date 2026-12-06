"""Replay the procedural split and check checkpoint lineage and native artifacts offline."""

import argparse
import json
from pathlib import Path

import torch

from . import study36, tools34


def require(ok, message):
    if not ok:
        raise ValueError(message)


def partitions(root, counts):
    seen = set()
    for split, n in counts.items():
        with (root / f"{split}.jsonl").open() as stream:
            for i, line in zip(range(n), stream, strict=True):
                row = json.loads(line)
                require(row == study36.example(split, i), "Changed example or wrong partition")
                signature = tools34.encode(row["target"])
                require(signature not in seen, "Repeated source design")
                seen.add(signature)
    return len(seen)


def verify(root):
    root = root.resolve()
    summary = json.loads((root / "summary.json").read_text())
    counts = dict(train=512, test=96)
    total = partitions(root, counts)
    for split in counts:
        require(
            tools34.digest(root / f"{split}.jsonl") == summary[split]["sha256"],
            "Split digest mismatch",
        )
    for seed in (36, 37, 38):
        path = root / f"{seed}.pt"
        require(tools34.digest(path) == summary[str(seed)]["sha256"], "Changed checkpoint")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        require(
            saved["seed"] == seed and saved["train_sha256"] == summary["train"]["sha256"],
            "Wrong lineage",
        )
    results = json.loads((root / "native.json").read_text())
    n = len(results) // 2
    expected = [f"{s}-{i}" for s in counts for i in range(n)]
    require([r["case"] for r in results] == expected and n <= 96, "Unexpected native sample")
    names = {
        "native/" + k
        for k in (
            "part.py",
            "part.FCStd",
            "design.json",
            "result.json",
            "part.step",
            "edit-0.step",
            "edit-1.step",
            "edit-2.step",
        )
    }
    hashes = 0
    for row in results:
        folder = root / row["case"]
        trace = json.loads((folder / "trace.json").read_text())
        (event,) = trace["attempts"]
        require(
            row["passed"]
            and row["states"] == 4
            and trace["accepted"] == "attempt-1/native"
            and event["status"] == "passed"
            and event["inspection"]["ok"]
            and len(event["inspection"]["checks"]) == 4
            and set(event["artifacts"]) == names,
            "Incomplete verification",
        )
        for name, digest in event["artifacts"].items():
            path = folder / "attempt-1" / name
            require(
                path.resolve() == path and tools34.digest(path) == digest, "Changed native artifact"
            )
            hashes += 1
    require(summary["native"] == dict(attempts=2 * n, passed=2 * n, states=8 * n), "Wrong totals")
    return dict(designs=total, checkpoints=3, artifacts=hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(verify(parser.parse_args().root))


if __name__ == "__main__":
    main()
