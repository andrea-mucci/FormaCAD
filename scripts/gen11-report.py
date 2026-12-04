"""Build the self-contained Gen-11 benchmark explorer from checked-in evidence."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen11"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render():
    data = {
        name: json.loads((OUT / (name + ".json")).read_text())
        for name in (
            "summary",
            "wording",
            "prose",
            "dialog",
            "scaling",
            "human",
            "repair",
            "corpus11",
            "demo/session",
            "demo/search",
        )
    }
    summary = data["summary"]
    scores = OUT / "scores.jsonl"
    if (
        digest(scores) != summary["scores_sha256"]
        or summary["weights"] != data["wording"]["weights"]
        or summary["weights"] != data["prose"]["weights"]
    ):
        raise ValueError("Inconsistent historical and wording results")
    weights = summary["weights"] | {"human11.pt": data["human"]["weights_sha256"]}
    weights["edit11.pt"] = data["dialog"]["training"]["weights_sha256"]
    for name in ("small", "large"):
        file = "model11_small.pt" if name == "small" else "model11.pt"
        if data["scaling"]["checkpoints"][name]["sha256"] != weights[file]:
            raise ValueError("Different long reader in scaling run")
    if data["scaling"]["training_sha256"] != data["corpus11"]["training_sha256"]:
        raise ValueError("Different training corpus")
    for name, expected in weights.items():
        if digest(ROOT / "weights" / name) != expected:
            raise ValueError("Changed checkpoint " + name)
    data["history"] = [json.loads(line) for line in scores.read_text().splitlines()]
    if len(data["history"]) != summary["n"]:
        raise ValueError("Missing historical cases")
    # Keep aggregate evidence and the rows that the explorer actually displays.
    for name in ("human", "scaling"):
        data[name].pop("rows")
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
