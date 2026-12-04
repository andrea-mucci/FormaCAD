"""Score private follow-up responses against fixed intended edits. Evaluation only."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from . import dialog10, dialog10_eval, example9
from .hybrid_native import require

TARGETS = {
    "position": ("f1_y", -13),
    "size": ("f1_diameter", 9.5),
    "midpoint": ("f2_x", dialog10_eval.pair("f1_x", "f3_x")),
}


def validate(rows):
    require(rows, "No submissions")
    seen = set()
    for row in rows:
        require(
            isinstance(row, dict)
            and set(row) == {"study", "writer", "private_evaluation", "answers"}
            and row["study"] == "followup10-v1"
            and row["private_evaluation"] is True,
            "Expected private evaluation permission",
        )
        code = row["writer"]
        require(
            isinstance(code, str) and re.fullmatch(r"[A-Z][0-9]{2,4}", code) and code not in seen,
            "Missing, invalid or repeated writer code",
        )
        seen.add(code)
        answers = row["answers"]
        require(
            isinstance(answers, dict)
            and answers.keys() == TARGETS.keys()
            and all(isinstance(s, str) and s.strip() and len(s) <= 512 for s in answers.values()),
            "Expected three completed responses",
        )


def score(rows):
    validate(rows)
    state = dialog10.turn(dialog10.start(example9.target()), "Set the hole Y to -8 mm")
    require(state["status"] == "applied", "Missing shared context")
    counts = {k: Counter() for k in TARGETS}
    complete = 0
    for row in rows:
        correct = 0
        for key, target in TARGETS.items():
            expected = dialog10_eval.expected_change(state["request"], *target)
            answer = dialog10.turn(state, row["answers"][key])
            outcome = answer["status"]
            if outcome == "applied":
                outcome = "exact" if answer["request"] == expected else "wrong_edit"
            counts[key][outcome] += 1
            correct += outcome == "exact"
        complete += correct == len(TARGETS)
    return dict(
        study="followup10-v1", writers=len(rows), all_three_exact=complete, by_target=counts
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument(
        "--reviewed",
        action="store_true",
        required=True,
        help="Confirmed permission, distinct writers and unmodified responses",
    )
    args = p.parse_args()
    try:
        print(
            json.dumps(
                score([json.loads(f.read_text()) for f in args.files]), indent=2, sort_keys=True
            )
        )
    except (ValueError, OSError) as exc:
        p.error(str(exc))
