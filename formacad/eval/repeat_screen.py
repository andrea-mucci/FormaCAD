"""Exploratory rejection counts on the frozen retake stress evidence."""

import argparse
import json
from pathlib import Path

from formacad.data import compound_examples, recapture, private_io
from formacad.eval import retake_stress
from formacad.eval.baselines import RUNGS
from formacad.inspect.alignment import repeat_screen
from formacad.models import view_request


def run(root, weights, stress):
    net, state = view_request.restore(weights, recapture.verify(root))
    evidence = private_io.read_unique(stress / "evidence.json")
    n = recapture.COUNTS["test"]
    if len(evidence["actions"]) != n or any(len(rows) != n for rows in evidence["cases"].values()):
        raise ValueError("incomplete stress evidence")
    results = {
        arm: dict(attempts=n, requested=0, blocked=0, correct=dict.fromkeys(RUNGS, 0))
        for arm in retake_stress.ARMS
        if arm != "initial"
    }
    for i in range(n):
        target, views = recapture.load(root, "test", i)
        action = view_request.decide(view_request.evidence(views[0]), net, state["threshold"])
        if action != evidence["actions"][i]:
            raise ValueError("policy mismatch")
        for arm, row in results.items():
            truth, _, predictions = evidence["cases"][arm][i]
            if tuple(truth) != compound_examples.signature(target) or len(predictions) != 2:
                raise ValueError("wrong case or fit count")
            if action:
                row["requested"] += 1
                check = repeat_screen(views[0], retake_stress.perturb(views, action, arm), action)
                if check["decision"] != "review":
                    row["blocked"] += 1
                    continue
            for key in RUNGS:
                for fit in predictions[: 2 if key in RUNGS[4:] else 1]:
                    row["correct"][key] += int(fit[key] is not None and fit[key][0] == truth)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "weights", "stress"):
        parser.add_argument(key, type=Path)
    try:
        print(json.dumps(run(**vars(parser.parse_args()))))
    except Exception:
        raise SystemExit(
            "Check the verified private stress evidence, policy and release."
        ) from None
