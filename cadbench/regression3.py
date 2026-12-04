"""Diagnose segmentation changes against historical operation groupings after scoring."""

import argparse
from collections import Counter
import json
from pathlib import Path
import torch
from . import bench3, gen, gen3, general, segment3
from .hybrid_native import require


def audit(root):
    torch.set_num_threads(1)
    saved = json.loads((root / "summary.json").read_text())
    path = root / "scores.jsonl"
    require(
        bench3.b.digest(path) == saved["scores_sha256"] and saved["weights"] == bench3.weights(),
        "Changed comparison",
    )
    old = bench3.baseline(list(bench3.b.trials()))
    parser = segment3.load()
    counts = Counter()
    groups = {}
    failures = []
    for r, previous in zip(bench3.b.read(path), old, strict=True):
        require(bench3.b.key(r) == bench3.b.key(previous), "Different case order")
        if r["suite"] != "historical":
            continue
        group = groups.setdefault(r["group"], Counter())
        strict = r["scores"]["strict"]["all_states"]
        hybrid = r["scores"]["hybrid"]["all_states"]
        prior = previous["scores"]["strict"]["all_states"]
        body = gen3.normalize(gen.split(r["prompt"])[0])

        def sizes(text):
            return [len(m) for _, m in general.parse(text)]

        expected = actual = None
        try:
            expected = sizes(body)
            actual = sizes(". ".join(parser.split(body)))
        except ValueError:
            pass
        status = "unavailable" if actual is None else "same" if expected == actual else "different"
        values = dict(
            n=1,
            previous_strict=prior,
            strict=strict,
            hybrid=hybrid,
            recovered=hybrid and not strict,
            lost=prior and not strict,
        )
        values["grouping_" + status] = 1
        if prior and not strict:
            values["lost_grouping_" + status] = 1
            failures.append(
                dict(
                    id=r["id"],
                    group=r["group"],
                    original=expected,
                    predicted=actual,
                    hybrid_pass=hybrid,
                    pipeline=r["predictions"]["hybrid"].get("pipeline"),
                    error=r["predictions"]["strict"].get("error"),
                )
            )
        group.update(values)
        counts.update(values)
    return dict(
        scores_sha256=saved["scores_sha256"], counts=dict(counts), groups=groups, losses=failures
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    report = audit(a.root)
    bench3.dump(a.output, report)
    print(report["counts"])
