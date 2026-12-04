"""Build the offline comparison explorer and verify stored generated programs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import gen2  # noqa: E402


def main(output, audit):
    root = ROOT / "results/gen2"
    rows = [json.loads(line) for line in (root / "scores.jsonl").read_text().splitlines()]
    count = Counter()
    for r in rows:
        a = r["predictions"]["strict"]
        if "request" in a:
            if gen2.replay(a) != a["request"]:
                raise ValueError(f"Replay mismatch in {r['id']}")
            count[r["suite"]] += 1
    proof = dict(checked=sum(count.values()), by_suite=dict(count))
    if audit:
        audit.write_text(json.dumps(proof, indent=2) + "\n")
    for r in json.loads((root / "linear.json").read_text())["rows"]:
        predictions = r.pop("scores")
        rows.append(
            r
            | dict(
                suite="linear",
                group="multi-source",
                predictions=predictions,
                scores={k: dict(all_states=v["correct"]) for k, v in predictions.items()},
            )
        )
    data = json.dumps(dict(rows=rows, proof=proof), separators=(",", ":")).replace("<", "\\u003c")
    output.write_text(Path(__file__).with_suffix(".html").read_text().replace("/*DATA*/", data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--audit", type=Path)
    a = p.parse_args()
    main(a.output, a.audit)
