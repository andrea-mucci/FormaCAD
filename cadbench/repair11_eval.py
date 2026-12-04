"""Development checks for tolerance-limited suggestions after rejected edits."""

from copy import deepcopy
import json

from . import dialog11, model11_data, repair11, wording7
from .hybrid_native import require


def cases():
    q = model11_data.target()
    yield "left edge", q, "Set hole X to -73 mm", 4, 1, [-71]
    yield "outside tolerance", q, "Set hole X to -73 mm", 1, 1, []
    yield "linked positions", q, "Set hole Y to 32 mm", 6, 1, [28]
    yield "blind floor", q, "Set pocket depth to 10 mm", 2, 0.5, [9.5]
    yield "zero height", q, "Decrease boss height by 5 mm", 2, 1, [1]
    yield (
        "saved narrower plate",
        q | dict(edits=[dict(width=140)]),
        "Set hole X to -68 mm",
        5,
        1,
        [-64],
    )
    twin = wording7.reference([("hole", -30, 0, 10), ("hole", 0, 0, 10)])
    yield "two equal choices", twin, "Set first hole X to 0 mm", 12, 1, [-11, 11]
    yield "blocked collision", twin, "Set first hole X to 0 mm", 10, 1, []


def run():
    rows = []
    for name, q, text, tol, step, expected in cases():
        start = dialog11.start(q)
        refused = dialog11.turn(start, text)
        require(
            refused["status"] == "refused" and refused["request"] == q, "Expected unchanged refusal"
        )
        before = deepcopy(refused)
        report = repair11.suggest(refused, tol, step)
        require(refused == before, "Search mutated the conversation")
        actual = [v["value_mm"] for v in report["choices"]]
        for i, choice in enumerate(report["choices"], 1):
            changed = dialog11.turn(refused, choice["command"])
            require(
                changed["status"] == "applied"
                and changed["request"]["parameters"][report["field"]] == choice["value_mm"],
                "Alternative failed replay",
            )
            require(dialog11.turn(changed, "undo")["request"] == q, "Undo lost original graph")
        rows.append(
            dict(
                name=name,
                text=text,
                request=q,
                expected=expected,
                ok=actual == expected,
                report=report,
            )
        )
    return dict(n=len(rows), passed=sum(r["ok"] for r in rows), rows=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
