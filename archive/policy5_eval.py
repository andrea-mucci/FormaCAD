"""Isolate the clarification decision on saved Gen-4 candidates and perturb its input."""

import json
from pathlib import Path

from .policy5 import apply


def audit(records):
    summary = {}
    for row in records:
        a = row["predictions"]["gen4"]
        if not a or "request" not in a:
            continue
        prompt = row["prompt"]
        after = apply(prompt, a)
        counts = summary.setdefault(
            row["suite"],
            dict(
                questions=0,
                resolved=0,
                correct_resolutions=0,
                reminders_removed=0,
                alternative_selected_asked=0,
                disjunction_asked=0,
            ),
        )
        counts["questions"] += int(bool(a.get("clarification")))
        resolved = after["policy"]["action"] == "resolve"
        counts["reminders_removed"] += len(after["policy"]["removed"]) - int(resolved)
        if not resolved:
            continue
        counts["resolved"] += 1
        counts["correct_resolutions"] += int(row["scores"]["gen4"]["all_states"])
        # No re-parsing here. Test only whether the gate defers when an alternative
        # is first, or the same description is accompanied by an explicit doubt.
        other = a["candidates"][1]
        changed = a | dict(
            request=other["request"],
            bindings=other["bindings"],
            selection=dict(selected=other["id"]),
        )
        counts["alternative_selected_asked"] += int(bool(apply(prompt, changed)["clarification"]))
        counts["disjunction_asked"] += int(
            bool(apply(prompt + " Or should the other option be used?", a)["clarification"])
        )
    return summary


if __name__ == "__main__":
    source = Path(__file__).resolve().parents[1] / "results/gen4/scores.jsonl"
    with source.open() as f:
        print(json.dumps(audit(map(json.loads, f)), indent=2, sort_keys=True))
