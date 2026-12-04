"""Reconstruct attributed human training and test excerpts and separate evaluation inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import bench4, bench4_fresh_cases, human4_source  # noqa: E402


def digest(data):
    return hashlib.sha256(data).hexdigest()


def export(repo, path):
    root = ROOT / "results/gen4/human"
    manifest = json.loads((root / "source.json").read_text())
    rows = human4_source.records(repo)
    for row, expected in zip(rows, manifest["rows"], strict=True):
        if digest(row["text"].encode()) != expected["text_sha256"] or any(
            row[k] != v for k, v in expected.items() if k not in ("predicted", "offered")
        ):
            raise ValueError("Human source or attribution changed")
    license = (root / "CadQuery-LICENSE.txt").read_bytes()
    if digest(license) != manifest["license_sha256"]:
        raise ValueError("License changed")
    files = {
        "human/CadQuery-LICENSE.txt": license,
        "human/source.json": (root / "source.json").read_bytes(),
    }

    def add(name, items):
        files[name + ".jsonl"] = b"".join(
            json.dumps(r, sort_keys=True, allow_nan=False).encode() + b"\n" for r in items
        )

    for split in ("train", "test"):
        add("human/" + split, (r for r in rows if r["split"] == split))
    add("evaluation/comparison", (bench4.metadata(r) for r in bench4.cases()))
    add("evaluation/fresh", bench4_fresh_cases.cases())
    files[
        "README.txt"
    ] = f"""FormaCAD Gen-4. Only human/train.jsonl trained the clarification adviser.
The human text consists of normalized comments and docstrings excerpted from
CadQuery revision {manifest["revision"]}. See human/source.json
for line attribution and hashes and human/CadQuery-LICENSE.txt for original
copyright and Apache 2.0 terms. FormaCAD selected spans, stripped formatting,
joined lines and supplied operation labels. The original authors did not supply
these labels. The historical attribution is evidence, not author attestation.
The separate human/test.jsonl is held out by file. No private submissions are included.
All evaluation files are for scoring only. They include synthetic examples.
Earlier CAD models retain their original training sets. See GEN4.md and HUMAN4.md
at https://github.com/andrea-mucci/FormaCAD for methods and limitations.
""".encode()
    files["SHA256SUMS"] = "".join(f"{digest(v)}  {k}\n" for k, v in files.items()).encode()
    with ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    export(a.repo, a.output)
