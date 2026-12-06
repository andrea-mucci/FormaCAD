"""Replay reviewed dimension edits and undo, validating each distinct state in native CAD."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

from . import native34, recover36, tools34, unified_geometry as geo


def plan(request, transaction):
    if set(transaction) != {"locked", "steps"} or not isinstance(transaction["locked"], list):
        raise ValueError("Supply persistent locks and a list of steps")
    steps = transaction["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 32:
        raise ValueError("Expected one to 32 steps")
    if request.get("edits"):
        raise ValueError("Start from a single reviewed snapshot")
    initial = deepcopy(request)
    initial.pop("edits", None)
    geo.compile_graph(initial)
    versions = [initial]
    history = [0]
    timeline = [0]
    for step in steps:
        if step == "undo":
            if len(history) == 1:
                raise ValueError("Nothing to undo")
            history.pop()
        else:
            updated = recover36.edit(versions[history[-1]], step, transaction["locked"])
            # Compare against the initial locks too, preventing cumulative tolerance drift.
            diff = {k: v for k, v in updated["parameters"].items() if initial["parameters"][k] != v}
            recover36.edit(initial, diff, transaction["locked"])
            if updated not in versions:
                versions.append(updated)
            if versions.index(updated) == history[-1]:
                raise ValueError("Unchanged edit")
            history.append(versions.index(updated))
        timeline.append(history[-1])
    # Export with the selected final state as the editable document's default.
    final = versions[timeline[-1]]
    replay = [
        {k: v for k, v in other["parameters"].items() if final["parameters"][k] != v}
        for other in versions
        if other != final
    ]
    job = dict(final, edits=replay)
    geo.compile_graph(job)
    return job, dict(
        timeline=timeline,
        versions=versions,
        step_order=[timeline[-1]] + [i for i in range(len(versions)) if i != timeline[-1]],
    )


def execute(request, transaction, root):
    job, history = plan(request, transaction)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    tools34.save(root / "transaction.json", transaction)
    trace = native34.execute(job, root / "build")
    if not trace["accepted"]:
        raise RuntimeError("Native replay failed. No version approved")
    tools34.save(root / "history.json", history)
    tools34.save(root / "current.json", history["versions"][history["timeline"][-1]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("transaction", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    execute(
        json.loads(args.request.read_text()), json.loads(args.transaction.read_text()), args.output
    )


if __name__ == "__main__":
    main()
