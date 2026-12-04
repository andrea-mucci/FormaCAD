"""Package deterministic examples and training labels with their split provenance."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import unified as u  # noqa: E402
from cadbench.unified_data import data  # noqa: E402
from cadbench.unified_replay import replay  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results = ROOT / "results/unified"
    model = json.loads((results / "model.json").read_text())
    splits = {}
    digest = hashlib.sha256()
    for row in data():
        line = json.dumps(row, sort_keys=True)
        if row["split"] in ("train", "validation"):
            digest.update(line.encode())
        splits.setdefault(row["split"], []).append(line)
    extra = list(replay())
    if (
        digest.hexdigest() != model["train_validation_sha256"]
        or hashlib.sha256(json.dumps(extra, sort_keys=True).encode()).hexdigest()
        != model["replay_sha256"]
    ):
        raise ValueError("Generated supervision differs from checkpoint provenance.")
    with ZipFile(args.output, "x", ZIP_DEFLATED) as z:
        for name, lines in splits.items():
            z.writestr(name + ".jsonl", "\n".join(lines) + "\n")
        z.writestr(
            "replay-train.jsonl",
            "".join(json.dumps(dict(words=w, roles=r, tags=t)) + "\n" for w, r, t in extra),
        )
        z.writestr(
            "labels.json",
            json.dumps(
                dict(roles=u.ROLES, heads=u.HEADS, head_order=list(u.HEADS), ignore=-100), indent=2
            ),
        )
        for name in (
            "challenge.jsonl",
            "model.json",
            "data-check.json",
            "summary.json",
            "scores.jsonl",
        ):
            z.write(results / name, name)
        z.write(ROOT / "UNIFIED_DATA.md", "README.md")


if __name__ == "__main__":
    main()
