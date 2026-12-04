"""Record only changed Gen-1 decisions after the phrase boundary correction."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/gen"


def read(path):
    return json.loads(path.read_text())


def compare(folder):
    a, b = read(ROOT / "summary.json"), read(folder / "summary.json")
    if any(a[k] != b[k] for k in ("weights", "blind_sha256", "previous_sha256")):
        raise ValueError("Unmatched comparison")
    changes = []
    for file in ("scores.jsonl", "language.jsonl", "negative.jsonl"):

        def rows(path):
            return map(json.loads, (path / file).read_text().splitlines())

        for before, after in zip(rows(ROOT), rows(folder), strict=True):
            if any(before.get(k) != after.get(k) for k in ("id", "group", "prompt", "target")):
                raise ValueError("Different cases")

            def decision(r):
                p = r["predictions"]["gen"]
                return dict(
                    request=p.get("request"),
                    questions=p.get("questions"),
                    error=p.get("error"),
                    generated=p.get("generated"),
                    passed=r.get("scores", {}).get("gen", {}).get("all_states", "request" not in p),
                )

            old, new = decision(before), decision(after)
            if old != new:
                changes.append(
                    dict(file=file, id=before["id"], prompt=before["prompt"], before=old, after=new)
                )
    return dict(
        description="Post-benchmark phrase handling correction. Same weights and evaluation requests.",
        weights=b["weights"],
        overall=b["overall"],
        language=b["language"],
        negative=b["negative"],
        routing_control=b["routing_control"],
        changes=changes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(compare(args.folder), indent=2) + "\n")
