"""Recheck the original 144 multi-source states and seven pinned upstream examples."""

import argparse
import json
from pathlib import Path
from . import bench3 as b, constraints2, constraints2_eval, transfer2
from .hybrid_native import require


def linear():
    rows = []
    for case in constraints2.cases():
        proof = constraints2_eval.assess(case)
        require(proof["correct"] and all(c["ok"] for c in proof["checks"]), "Reference failed")
        predictions = {m: b.predict(b.load(m), case["prompt"]) for m in b.MODELS}
        scores = {
            m: dict(all_states=a.get("request") == case["target"] | dict(edits=[]))
            for m, a in predictions.items()
        }
        rows.append(
            dict(
                id=case["id"],
                group=case["group"],
                prompt=case["prompt"],
                target=case["target"],
                checks=proof["checks"],
                predictions=predictions,
                scores=scores,
            )
        )
    return dict(
        weights=b.weights(),
        summary=b.stats(rows),
        states=sum(len(r["checks"]) for r in rows),
        rows=rows,
    )


def transfer(sources):
    pins = json.loads(Path(transfer2.__file__).with_name("transfer2_sources.json").read_text())
    rows = list(transfer2.cases())
    for r in rows:
        path = sources / r["name"]
        require(transfer2.fingerprint(path) == pins[r["name"]], "Changed upstream input")
        refs = transfer2.references(r, path)
        r.update(
            sha256=pins[r["name"]],
            predictions={m: transfer2.score(b.load(m), r, refs) for m in b.MODELS},
        )
    summary = {
        m: {k: sum(r["predictions"][m][k] for r in rows) for k in ("nominal", "edits", "ok")}
        for m in b.MODELS
    }
    return dict(weights=b.weights(), summary=summary, cases=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sources",
        type=Path,
        help="Optional directory of pinned originals for the additional transfer test",
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for name, fn in [("linear", linear), ("transfer", lambda: transfer(a.sources))]:
        if name == "transfer" and not a.sources:
            continue
        result = fn()
        b.dump(a.output / (name + ".json"), result)
        print(name, result["summary"], flush=True)
