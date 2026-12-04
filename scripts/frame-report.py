"""Build the offline comparison from measured per-design outcomes."""

from pathlib import Path
import argparse
import json
import hashlib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/frame"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = json.loads((OUT / "summary.json").read_text())
    raw = (OUT / "scores.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != report["scores_sha256"]:
        raise ValueError("Changed score file")
    rows = list(map(json.loads, raw.splitlines()))
    report["axis"] = json.loads((OUT / "axis-summary.json").read_text())
    if report["axis"]["baseline_sha256"] != report["scores_sha256"]:
        raise ValueError("Axis comparison uses another baseline")
    checked = list(map(json.loads, (OUT / "axis-scores.jsonl").read_text().splitlines()))
    rows.extend(a["probe"] for a in checked if a["probe"])
    for r, c in zip(rows, checked, strict=True):
        if (r["group"], r["id"]) != (c["group"], c["id"]):
            raise ValueError("Case mismatch")
        r["after"] = c["after"]
        r["changes"] = c["changes"]
        for k, a in r["predictions"].items():
            r["predictions"][k] = {
                key: a[key]
                for key in ("request", "questions", "error", "repairs", "trace")
                if key in a
            }
    payload = json.dumps(
        dict(report=report, rows=rows), allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    args.output.write_text(
        Path(__file__).with_suffix(".html").read_text().replace("/*RESULTS*/", payload)
    )


if __name__ == "__main__":
    main()
