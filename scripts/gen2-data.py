"""Package the exact Gen-2 training splits and separate evaluation inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadbench import bench2, constraints2, links2, ops2  # noqa: E402


def encode(x):
    return json.dumps(x, sort_keys=True).encode()


def main(path):
    root = links2.OUT
    files = {}

    def add(name, rows):
        files[name + ".jsonl"] = b"".join(encode(x) + b"\n" for x in rows)

    for split, expected in json.loads((root / "training.json").read_text())["data"].items():
        rows = list(ops2.sources(split))
        if hashlib.sha256(b"".join(map(encode, rows))).hexdigest() != expected["sha256"]:
            raise ValueError("Operation data changed")
        add("operations/" + split, ({"source": s, "design": d} for s, d in rows))
    expected = json.loads((root / "links.json").read_text())["data"]
    for split, rows in links2.datasets().items():
        if hashlib.sha256(encode(rows)).hexdigest() != expected[split]["sha256"]:
            raise ValueError("Relationship data changed")
        add("relationships/" + split, rows)
    add("evaluation/comparison", bench2.trials())
    add("evaluation/multi-source", constraints2.cases())
    files[
        "README.txt"
    ] = b"""FormaCAD Gen-2. Each JSONL line is one example. Keep validation, test and
evaluation separate from training. Operation examples contain the source family
and design. Use cadbench.ops2.label for typed targets. Relationship examples
include replay from Gen-1. Evaluation inputs include historical development
cases and repeated layouts. See GEN2.md and BENCH2.md in the matching repository
for provenance, limitations, scoring and the required earlier model weights.
https://github.com/andrea-mucci/FormaCAD
"""
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in files.items()
    ).encode()
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr(k, v)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    main(p.parse_args().output)
