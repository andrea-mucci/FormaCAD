"""Build a standalone, searchable comparison from the measured predictions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/context"


def render():
    report = json.loads((ROOT / "summary.json").read_text())
    raw = (ROOT / "scores.jsonl").read_bytes()
    if sha256(raw).hexdigest() != report["scores_sha256"]:
        raise ValueError("Changed scores")
    rows = []
    for line in raw.splitlines():
        row = json.loads(line)
        for key, a in row["predictions"].items():
            row["predictions"][key] = {
                k: a[k]
                for k in ("request", "questions", "raw_pointers", "error", "warnings")
                if k in a
            }
        rows.append(row)
    links = json.loads((ROOT / "links.json").read_text())
    transfer = json.loads((ROOT / "transfer.json").read_text())["independent"]
    data = json.dumps(
        dict(report=report, rows=rows, links=links, transfer=transfer),
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    return Path(__file__).with_suffix(".html").read_text().replace("/*DATA*/", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.parse_args().output.write_text(render())
