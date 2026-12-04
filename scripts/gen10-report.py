"""Build an offline comparison from the published results and conversation snapshots."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen10"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render():
    data = {
        k: json.loads((OUT / (k + ".json")).read_text())
        for k in (
            "summary",
            "wording",
            "dialog",
            "scaling",
            "human",
            "measure",
            "conversation/session",
        )
    }
    summary = data["summary"]
    language = data["wording"]
    scores = OUT / "scores.jsonl"
    if digest(scores) != summary["scores_sha256"] or summary["weights"] != language["weights"]:
        raise ValueError("Inconsistent comparison runs")
    for name, expected in summary["weights"].items():
        if digest(ROOT / "weights" / name) != expected:
            raise ValueError("Changed checkpoint " + name)
    if digest(ROOT / "weights/human10.pt") != data["human"]["weights_sha256"]:
        raise ValueError("Changed historical detector")
    for name, checkpoint in data["scaling"]["checkpoints"].items():
        if summary["weights"][name] != checkpoint["sha256"]:
            raise ValueError("Scaling experiment used a different checkpoint")
    if data["measure"]["weights_sha256"] != summary["weights"]["model9.pt"]:
        raise ValueError("Changed small measurement checkpoint")
    paired = [r for r in language["rows"] if r["suite"].startswith("measure_")]
    for row, small in zip(paired, data["measure"]["rows"], strict=True):
        if any(row[k] != small[k] for k in ("text", "request", "edit", "suite", "layout")):
            raise ValueError("Different paired measurement inputs")
        row["small"] = small["small"]
    data["history"] = [json.loads(line) for line in scores.read_text().splitlines()]
    if len(data["history"]) != summary["n"]:
        raise ValueError("Missing historical cases")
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
