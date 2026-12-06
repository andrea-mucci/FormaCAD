"""End-to-end multi-source evaluation against independently dimensioned reference solids."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from . import constraints2, gen, gen2, links2, ops2
from .hybrid_native import require


def evaluate():
    evidence = links2.OUT / "constraints.json"
    checked = json.loads(evidence.read_text())
    models = dict(gen1=gen.load(), strict=gen2.load(strict=True), hybrid=gen2.load())
    rows = []
    for case, proof in zip(constraints2.cases(), checked["rows"], strict=True):
        require(
            proof["correct"]
            and all(proof[k] == v for k, v in case.items())
            and all(v["ok"] for v in proof["checks"]),
            "Changed multi-source evidence",
        )
        scores = {}
        for name, model in models.items():
            try:
                a = model.inspect(case["prompt"])
                exact = a["request"] == (case["target"] | dict(edits=[]))
                scores[name] = dict(
                    correct=exact,
                    request=a["request"],
                    route=a.get("route"),
                    program=a.get("program"),
                )
            except ValueError as exc:
                scores[name] = dict(correct=False, error=str(exc))
        rows.append(
            dict(id=case["id"], prompt=case["prompt"], target=case["target"], scores=scores)
        )
    return dict(
        proof_sha256=sha256(evidence.read_bytes()).hexdigest(),
        weights={
            p.name: sha256(p.read_bytes()).hexdigest() for p in (links2.WEIGHTS, ops2.WEIGHTS)
        },
        summary={k: sum(r["scores"][k]["correct"] for r in rows) for k in models},
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = evaluate()
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["summary"])
