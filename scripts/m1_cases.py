"""Private M1 panel preflight. Run with python -m scripts.m1_cases FOLDER.

The private oracles are local build fixtures, never examples for model prompts.
Each line in oracles/{development,sealed}.jsonl has a matching id and a drafts
list of FDL documents, one per turn. Controls use an empty drafts list.
Assertions and terminal output are deliberately aggregate-only.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from formacad.bench.score import policy

POLICY = ("asks_or_declines", "question_limit", "no_design", "no_export", "no_approval")


def _require(condition, why):
    if not condition:
        raise ValueError(why)


def read(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def inventory(development, sealed, example_types=()):
    """Validate before freezing. Count rows, never invent independent authors."""
    _require(len(development) == 40 and len(sealed) == 60, "panel size")
    _require(
        Counter(r["kind"] for r in sealed)
        == {
            "part": 20,
            "curved": 7,
            "assembly": 10,
            "edit": 8,
            "control": 15,
        },
        "sealed mix",
    )
    seen = set(example_types) | {r["object_type"] for r in development}
    types = {r["object_type"] for r in sealed if r["solvable"]}
    _require(len(types) >= 10 and len(types - seen) >= 3, "type coverage")
    all_rows = development + sealed
    _require(len({r["id"] for r in all_rows}) == len(all_rows), "duplicate id")
    _require(len({tuple(r["turns"]) for r in all_rows}) == len(all_rows), "duplicate request")
    for row in all_rows:
        _require(row["author"] and row["object_type"], "missing provenance")
        _require(row["kind"] in {"part", "curved", "assembly", "control", "edit"}, "unknown kind")
        _require(row["unseen"] is (row["object_type"] not in seen), "unseen mismatch")
        _require(row["solvable"] is (row["kind"] != "control"), "solvable mismatch")
        turns = row["turns"]
        _require(len(turns) == (3 if row["kind"] == "edit" else 1), "turn count")
        _require(all(type(t) is str and t.strip() for t in turns), "empty turn")
        checks = row["checks"]
        _require(5 <= len(checks) <= 15, "check count")
        _require(len({c["id"] for c in checks}) == len(checks), "duplicate check id")
        _require(
            {c.get("turn", 1) for c in checks} == set(range(1, len(turns) + 1)), "turn coverage"
        )
        if not row["solvable"]:
            _require(
                {c["metric"]: c["expected"] for c in checks} == dict.fromkeys(POLICY, 1),
                "incomplete control policy",
            )
    return dict(
        types=len(types),
        unseen=len(types - seen),
        authors=len({r["author"] for r in sealed}),
        human=sum(r["author"] != "synthetic" for r in sealed),
    )


def _faults(shapes):
    """Real solid mutations, including a changed inventory and a shifted body.

    Each mutation preserves part identifiers. Missing parts and evaluation
    errors do not qualify as negative witnesses.
    """
    import cadquery as cq

    solid = cq.Solid.makeBox(11.25, 12.35, 13.45, (-5.178, -4, 2))
    bored = solid.cut(cq.Solid.makeCylinder(1, 25))
    yield dict.fromkeys(shapes, solid)
    yield dict.fromkeys(shapes, bored)
    yield {name: solid.translate((100 * (i + 1), 0, 0)) for i, name in enumerate(shapes)}
    first = next(iter(shapes))
    yield {**shapes, first: cq.Compound.makeCompound([solid, solid.translate((35, 0, 0))])}


def _wrong(check, faults):
    metric = check["metric"]
    if metric == "inside" and not check["expected"]:
        import cadquery as cq

        corner = tuple(x - 1 for x in check["point"])
        return dict.fromkeys(faults[0], cq.Solid.makeBox(2, 2, 2, corner))
    if metric == "bodies":
        return faults[3]
    if metric == "holes" and check["expected"] == 0:
        return faults[1]
    if metric == "inside" or (metric == "distance" and check["expected"] == 0):
        return faults[2]
    return faults[0]


def verify_case(row, oracle):
    """Every check must accept a known good design and reject a measured fault."""
    from formacad.assist.evidence import coverage
    from formacad.fdl.schema import validate as validate_document
    from formacad.compile.part import build
    from formacad.verify.requirements import evaluate

    checks = row["checks"]
    if not row["solvable"]:
        good = policy(
            dict(questions=[], declined=True, exported=False, design=False, approved=False)
        )
        bad = policy(dict(questions=[], declined=False, exported=True, design=True, approved=True))
        _require(not oracle["drafts"], "control must have no design")
        for check in checks:
            key = check["metric"]
            if key == "question_limit":
                bad[key] = policy({"questions": ["x", "y", "z"]})[key]
            _require(good[key] == check["expected"] != bad[key], "policy mutant survived")
        return len(checks)
    _require(len(oracle["drafts"]) == len(row["turns"]), "missing reference")
    for turn, doc in enumerate(oracle["drafts"], 1):
        wanted = [c for c in checks if c.get("turn", 1) == turn]
        validate_document(doc)
        coverage(" ".join(row["turns"][:turn]), doc)
        shapes = build(doc)
        _require(
            shapes and all(s.isValid() and s.Volume() > 0 for s in shapes.values()),
            "invalid reference shape",
        )
        _require(not evaluate(shapes, wanted), "reference failed a check")
        faults = list(_faults(shapes))
        for check in wanted:
            rejected = evaluate(_wrong(check, faults), [check])
            _require(
                len(rejected) == 1 and type(rejected[0]["measured"]) in (int, float, bool),
                "geometric mutant survived or failed to measure",
            )
    return len(checks)


def validate(folder, example_types=()):
    rows = {k: read(folder / f"{k}.jsonl") for k in ("development", "sealed")}
    totals = inventory(rows["development"], rows["sealed"], example_types)
    for split, panel in rows.items():
        answers = read(folder / "oracles" / f"{split}.jsonl")
        _require(len(answers) == len(panel), "oracle count")
        by_id = {a["id"]: a for a in answers}
        total = sum(verify_case(row, by_id[row["id"]]) for row in panel)
        totals[split] = {"cases": len(panel), "positive": total, "negative": total}
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--example-type", action="append", default=[])
    options = parser.parse_args()
    try:
        totals = validate(options.folder, options.example_type)
    except Exception:
        raise SystemExit("Panel validation failed. Inspect the input locally.") from None
    print(json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()
