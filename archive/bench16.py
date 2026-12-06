"""Private development comparison of unchanged, predicted and reference-assisted links."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from . import bench15 as b, gen15, gen16, relations16
from .hybrid_native import require


def evaluate(cases):
    old, new = gen15.load(), gen16.load()
    rows = []
    # All proposal and prediction stages finish before consulting reference geometry.
    for c in cases:
        baseline = b.predict(old, c["text"])
        current = b.predict(new, c["text"])
        try:
            predicted = gen16.hypothesis(current)
        except ValueError as exc:
            predicted = dict(abstention=str(exc))
        rows.append(
            dict(
                layout=c["layout"],
                mode=c["mode"],
                edits=c["edits"],
                proposals=dict(gen15=baseline, gen16=current, predicted=predicted),
            )
        )
    for c, r in zip(cases, rows, strict=True):
        q = c["request"]
        assisted = b.simulate(q, r["proposals"]["gen16"], gen16.answer)
        r["simulated_answers"] = assisted.get("answers", {})
        r["proposals"]["reference_assisted"] = assisted["proposal"]
        r["scores"] = {k: b.score(q, c["edits"], a) for k, a in r["proposals"].items()}
    return dict(
        summary={k: b.summarize([r["scores"][k] for r in rows]) for k in rows[0]["scores"]},
        rows=rows,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cards", nargs="+", type=Path, required=True)
    ap.add_argument("--edits", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    require(not args.output.exists(), "Use a fresh private report path.")
    cases, meta = b.cases(args.cards, json.loads(args.edits.read_text()) if args.edits else None)
    result = evaluate(cases)
    result.update(
        **meta,
        weights_sha256=hashlib.sha256(relations16.WEIGHTS.read_bytes()).hexdigest(),
        protocol="fixed" if args.edits else "one +0.5 mm edit per independent field",
        notice="Private. Predicted links are provisional. Reference-assisted uses the answer key.",
    )
    with open(args.output, "x", opener=lambda p, f: os.open(p, f, 0o600)) as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
