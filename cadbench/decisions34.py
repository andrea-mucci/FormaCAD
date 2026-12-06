"""Derive post-inspection action supervision from locally verified synthetic training runs."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from . import benchmark34, tools34 as t


def decisions(trace):
    examples = list(benchmark34.examples(trace))
    group = hashlib.sha256(t.encode(trace["target"]).encode()).hexdigest()
    for i, row in enumerate(examples):
        label = row["label"]
        following = examples[i + 1]["input"]["call"] if i + 1 < len(examples) else None
        yield dict(
            schema="formacad.decision34.v1",
            split="train",
            source="synthetic",
            design_group=group,
            input=dict(row["input"], observation=label["observation"]),
            label=dict(action=label["action"], next_call=following),
        )


def verified(path, tool, goal, proposal):
    trace = json.loads((path / "trace.json").read_text())
    events = trace["attempts"]
    target = t.dimensions(goal)
    proposals = [t.dimensions(proposal)]
    if proposals[0] != target:
        proposals.append(target)
    if (
        trace["schema"] != t.SCHEMA
        or trace["policy"] != "explicit_dimensions_v1"
        or trace["target"] != target
        or trace["accepted"] != f"attempt-{len(proposals)}"
        or len(events) != len(proposals)
    ):
        raise ValueError("unexpected training trajectory")
    for i, (event, expected) in enumerate(zip(events, proposals, strict=True), 1):
        final = i == len(events)
        if (
            event["tool"] != tool
            or event["proposal"] != expected
            or event["directory"] != f"attempt-{i}"
            or event["status"] != ("passed" if final else "rejected")
            or event["action"] != ("accept" if final else "restore_requested_dimensions")
            or event["inspection"]["ok"] is not final
            or bool(event["inspection"]["errors"]) == final
            or set(event["artifacts"]) != set((*t.FILES[tool], "part.stl"))
        ):
            raise ValueError("unexpected tool, proposal, decision or validation")
        for name, digest in event["artifacts"].items():
            artifact = path / event["directory"] / name
            if artifact.is_symlink() or t.digest(artifact) != digest:
                raise ValueError("changed training artifact")
    return trace


def export(root, out):
    summary = json.loads((root / "summary.json").read_text())
    if (
        summary["schema"] != "formacad.benchmark34.v1"
        or not set(summary["tools"]) <= t.FILES.keys()
    ):
        raise ValueError("unknown benchmark or tool")
    count = summary["requested_training_per_tool"]
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("run benchmark34 with additional training cases")
    # Enumerate the training generator explicitly. Evaluation directories are never scanned.
    rows = []
    for tool in summary["tools"]:
        for name, goal, proposal in benchmark34.train_cases(count, summary["seed"]):
            rows.extend(decisions(verified(root / tool / name, tool, goal, proposal)))
    with out.open("x") as stream:
        for row in rows:
            stream.write(t.encode(row) + "\n")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    print(export(args.root, args.output), "post-inspection decisions")


if __name__ == "__main__":
    main()
