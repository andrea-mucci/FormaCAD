"""Build a portable, offline Gen-12 results explorer using only the standard library."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen12"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def render():
    data = {
        k: json.loads((OUT / (k + ".json")).read_text())
        for k in (
            "summary",
            "wording",
            "scaling",
            "scaling_repeats",
            "scaling_language",
            "diverse",
            "human",
            "repair",
            "corpus12",
            "demo/session",
            "demo/search",
            "demo/nearest",
        )
    }
    history = OUT / "scores.jsonl"
    s = data["summary"]
    check(digest(history) == s["scores_sha256"], "Changed historical cases")
    data["history"] = [json.loads(x) for x in history.read_text().splitlines()]
    check(len(data["history"]) == s["n"], "Incomplete historical suite")
    check(s["weights"] == data["wording"]["weights"], "Reader mismatch")
    weights = s["weights"] | {k + "12.pt": data[k]["weights_sha256"] for k in ("repair", "human")}
    for name, h in data["diverse"]["weights"].items():
        check(name not in weights or weights[name] == h, "Different primary reader")
        weights[name] = h
    for name, h in weights.items():
        check(digest(ROOT / "weights" / name) == h, "Changed checkpoint " + name)
    sc = data["scaling"]
    for size, name in [("small", "model12_small.pt"), ("large", "model12.pt")]:
        check(sc["checkpoints"][size]["sha256"] == weights[name], "Changed scaling reader")
    check(sc["training_sha256"] == data["corpus12"]["training_sha256"], "Different training corpus")
    check(
        data["scaling_repeats"]["primary_sha256"] == digest(OUT / "scaling.json"),
        "Changed primary run",
    )
    check(
        data["demo/search"]["weights_sha256"] == weights["repair12.pt"], "Changed correction model"
    )
    for name in ("scaling_language", "diverse"):
        check(
            data[name]["primary_sha256"] == digest(OUT / "scaling.json"),
            "Different paired evaluation",
        )
        data[name].pop("rows")
    sc.pop("rows")
    data["human"].pop("rows")
    for repeat in data["scaling_repeats"]["repeats"]:
        repeat.pop("scores")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return Path(__file__).with_suffix(".html").read_text().replace("/*DATA*/", payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.parse_args().output.write_text(render())
