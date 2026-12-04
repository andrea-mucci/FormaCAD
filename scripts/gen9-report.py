"""Build an offline explorer for the Gen-9 language, reference and transfer comparisons."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen9"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render():
    data = {
        k: json.loads((OUT / (k + ".json")).read_text())
        for k in ("summary", "wording9", "study", "pointers", "human", "corpus", "check")
    }
    summary, language, study = data["summary"], data["wording9"], data["study"]
    scores = OUT / "scores.jsonl"
    if digest(scores) != summary["scores_sha256"] or summary["weights"] != language["weights"]:
        raise ValueError("Inconsistent historical and language runs")
    weights = summary["weights"] | {"human9.pt": data["human"]["weights_sha256"]}
    for name, expected in weights.items():
        if digest(ROOT / "weights" / name) != expected:
            raise ValueError("Changed checkpoint " + name)
    if any(data[k]["weights_sha256"] != weights["model9.pt"] for k in ("study", "pointers")):
        raise ValueError("Different pointer checkpoint")
    if (
        study["inputs_sha256"] != language["inputs_sha256"]
        or digest(OUT / "human.json") != study["terminology_manifest"]
        or digest(ROOT / "cadbench/wording9_cases.py") != language["wording9_sha256"]
        or data["corpus"]["training_sha256"] != language["fresh_overlap"]["gen9"]["training_sha256"]
    ):
        raise ValueError("Different experiment inputs")
    data["earlier"] = [json.loads(line) for line in scores.read_text().splitlines()]
    return (
        Path(__file__)
        .with_suffix(".html")
        .read_text()
        .replace("/*DATA*/", json.dumps(data, allow_nan=False).replace("<", "\\u003c"))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.parse_args().output.write_text(render())
