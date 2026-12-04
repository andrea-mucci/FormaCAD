"""Build a searchable offline comparison from the published Gen-8 scores."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen8"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render():
    summary = json.loads((OUT / "summary.json").read_text())
    language = json.loads((OUT / "wording8.json").read_text())
    scores = OUT / "scores.jsonl"
    if digest(scores) != summary["scores_sha256"] or language["weights"] != summary["weights"]:
        raise ValueError("Inconsistent benchmark files")
    for name, expected in summary["weights"].items():
        if digest(ROOT / "weights" / name) != expected:
            raise ValueError("Changed checkpoint " + name)
    if digest(ROOT / "cadbench/wording8_cases.py") != language["wording8_sha256"]:
        raise ValueError("Changed wording cases")
    corpus, overlap, initial, final = [
        json.loads((OUT / (name + ".json")).read_text())
        for name in ("corpus", "overlap", "check-initial", "check")
    ]
    if not (
        corpus["training_sha256"]
        == overlap["training_sha256"]
        == language["fresh_overlap"]["gen8"]["training_sha256"]
    ):
        raise ValueError("Different synthetic training examples")
    if overlap["weights_sha256"] != summary["weights"]["model8.pt"]:
        raise ValueError("Different reader in overlap audit")
    data = dict(
        corpus=corpus,
        overlap=overlap,
        initial=initial,
        final=final,
        language=language,
        summary=summary,
        earlier=[json.loads(line) for line in scores.read_text().splitlines()],
    )
    return (
        Path(__file__)
        .with_suffix(".html")
        .read_text()
        .replace("/*DATA*/", json.dumps(data, allow_nan=False).replace("<", "\\u003c"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.parse_args().output.write_text(render())
