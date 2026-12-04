"""Compare private evaluation-only responses under the same reviewed conversation context."""

import argparse
from collections import Counter
import json
from pathlib import Path

from . import dialog10, dialog10_eval, dialog11, example9, followup10
from .hybrid_native import require


def score(rows):
    followup10.validate(rows)
    initial = example9.target()
    expected_start = dialog10_eval.expected_change(initial, "f1_y", -8)
    scores = {}
    decisions = {}
    for name, reader in (("gen10", dialog10), ("gen11", dialog11)):
        state = reader.turn(reader.start(initial), "Set the hole Y to -8 mm")
        require(
            state["status"] == "applied" and state["request"] == expected_start,
            "Changed shared context",
        )
        counts = {key: Counter() for key in followup10.TARGETS}
        complete = 0
        labels = []
        for row in rows:
            correct = 0
            for key, target in followup10.TARGETS.items():
                expected = dialog10_eval.expected_change(expected_start, *target)
                answer = reader.turn(state, row["answers"][key])
                outcome = answer["status"]
                if outcome == "applied":
                    outcome = "exact" if answer["request"] == expected else "wrong_edit"
                counts[key][outcome] += 1
                correct += outcome == "exact"
                labels.append(outcome)
            complete += correct == len(followup10.TARGETS)
        decisions[name] = labels
        scores[name] = dict(all_three_exact=complete, by_target=counts)
    changes = Counter(
        f"{a}_to_{b}" for a, b in zip(decisions["gen10"], decisions["gen11"], strict=True)
    )
    return dict(
        study="followup10-v1",
        permission="private evaluation only",
        writers=len(rows),
        scores=scores,
        transitions=changes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument(
        "--reviewed",
        required=True,
        action="store_true",
        help="Confirmed permission, independent writers and unmodified responses",
    )
    args = p.parse_args()
    try:
        print(
            json.dumps(
                score([json.loads(f.read_text()) for f in args.files]), indent=2, sort_keys=True
            )
        )
    except (OSError, ValueError) as exc:
        p.error(str(exc))
