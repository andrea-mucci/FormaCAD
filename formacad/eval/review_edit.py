"""Replay typed requests, stale confirmations and plausible operator errors locally."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from formacad.inspect import review_edit
from formacad.data import metrology_panel
from formacad.kernel import compound_stock


def rejected(call):
    try:
        call()
    except ValueError:
        return True
    return False


def trial(program, field, old, root):
    request = dict(field=field, from_mm=old, to_mm=old + 1)
    plausible = dict(request, to_mm=old + 2)
    source, change, answer = (root / k for k in ("source", "change", "answer"))
    source.write_text(json.dumps(program))
    change.write_text(json.dumps(request))
    review_edit.run(source, change, root / "preview")
    preview = review_edit.read(root / "preview/review/preview.json")
    reply = dict(preview_sha256=preview["preview_sha256"], export_for_review=True)
    answer.write_text(json.dumps(reply))
    review_edit.run(source, change, root / "valid", answer)
    saved = review_edit.read(root / "valid/review/draft/program.json")
    # Independent expectation for these two fixed edits.
    expected = json.loads(json.dumps(program))
    if field == "height":
        expected["height"] += 1
        if expected["through"]:
            expected["depth"] += 1
    else:
        expected["groups"]["pair"]["diameter"] += 1
    change.write_text(json.dumps(plausible))
    stale = rejected(lambda: review_edit.run(source, change, root / "wrong", answer))
    mistaken = review_edit.propose(program, plausible)
    review_edit.check_reply(mistaken, dict(reply, preview_sha256=mistaken["preview_sha256"]))
    return dict(
        step_matches=saved == expected,
        stale_blocked=stale and not (root / "wrong").exists(),
        mismatched_source_blocked=rejected(
            lambda: review_edit.propose(program, dict(request, from_mm=old + 3))
        ),
        invalid_geometry_blocked=rejected(
            lambda: review_edit.propose(program, dict(request, to_mm=0))
        ),
        unsupported_blocked=rejected(
            lambda: review_edit.propose(program, dict(request, field="thread.pitch"))
        ),
        plausible_wrong_confirmation_accepted=mistaken["proposed"] != expected,
    )


def run(n=32):
    results = {}
    for family in ("axial", "compound"):
        counts = dict(attempts=n, failures=0)
        for i in range(n):
            try:
                if family == "axial":
                    program = metrology_panel.recipe(4670000 + i)
                    field, old = "height", program["height"]
                else:
                    program = compound_stock.example(10000 + i)
                    field, old = "groups.pair.diameter", program["groups"]["pair"]["diameter"]
                with TemporaryDirectory() as temp:
                    outcomes = trial(program, field, old, Path(temp))
                for name, value in outcomes.items():
                    counts[name] = counts.get(name, 0) + int(value)
            except Exception:
                counts["failures"] += 1
        results[family] = counts
    return results


if __name__ == "__main__":
    result = run()
    print(json.dumps(result))
    raise SystemExit(
        int(
            any(
                row["failures"]
                or any(
                    row.get(k) != row["attempts"]
                    for k in (
                        "step_matches",
                        "stale_blocked",
                        "mismatched_source_blocked",
                        "invalid_geometry_blocked",
                        "unsupported_blocked",
                    )
                )
                for row in result.values()
            )
        )
    )
