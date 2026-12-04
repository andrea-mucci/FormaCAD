"""Measure repeated token sequences after unit conversion and number masking."""

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench.unified import parse  # noqa: E402
from cadbench.unified_data import data  # noqa: E402
from cadbench.unified_replay import replay  # noqa: E402
from cadbench.unified_transfer import sources  # noqa: E402


def tokens(prompt):
    return tuple(tuple(w) for w, _ in parse(prompt))


def main():
    out = ROOT / "results/unified"
    train = set()
    held = []
    for r in data():
        if r["split"] == "train":
            train.add(tokens(r["prompt"]))
        elif r["split"] != "validation":
            held.append((r["split"], r["prompt"]))
    for line in (out / "challenge.jsonl").read_text().splitlines():
        held.append(("challenge", json.loads(line)["prompt"]))
    held.extend((family, r["prompt"]) for family, r, _ in sources())
    clauses = {w for prompt in train for w in prompt}
    clauses.update(tuple(w) for w, _, _ in replay())
    groups = {}
    for group, prompt in held:
        c = groups.setdefault(group, Counter())
        c["total"] += 1
        try:
            parts = tokens(prompt)
        except ValueError:
            c["unparseable"] += 1
            continue
        c["same_as_generated_training_sequence"] += int(parts in train)
        c["every_clause_seen"] += int(all(w in clauses for w in parts))
        c["some_clause_seen"] += int(any(w in clauses for w in parts))
        c["clauses"] += len(parts)
        c["seen_clauses"] += sum(w in clauses for w in parts)
    (out / "overlap.json").write_text(json.dumps(groups, indent=2) + "\n")


if __name__ == "__main__":
    main()
