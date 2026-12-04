"""Export the three Gen-3 training datasets and separate, frozen evaluation inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadbench import bench3, blind3, constraints2, formula3_data, links3, segment3  # noqa: E402


def encode(x):
    return json.dumps(x, sort_keys=True, allow_nan=False).encode()


def export(path):
    files = {}

    def add(name, rows):
        files[name + ".jsonl"] = b"".join(encode(r) + b"\n" for r in rows)

    sharing = links3.datasets()
    for name, source in [
        ("links", sharing.__getitem__),
        ("segment", segment3.dataset),
        ("formula", formula3_data.data),
    ]:
        report = json.loads((bench3.OUT / (name + ".json")).read_text())
        for split, expected in report["data"].items():
            rows = list(source(split))
            if hashlib.sha256(encode(rows)).hexdigest() != expected["sha256"]:
                raise ValueError(f"Changed {name} {split}")
            add(name + "/" + split, rows)
    add("evaluation/new-layouts", blind3.inputs())
    add("evaluation/regression", bench3.b.trials())
    add("evaluation/multi-source", constraints2.cases())
    files["README.txt"] = b"""FormaCAD Gen-3 training data and evaluation inputs
One UTF-8 JSON record per line. Train only on train.jsonl in each component.
Segmentation starts are character offsets. Formula labels follow mention order
after lexing. Sharing targets are typed program tokens. Validation selects
checkpoints. Test and evaluation files are for scoring only. Templates, words
and some layouts recur across tasks. The new layouts were authored separately.
See GEN3.md, SEGMENT3.md and FORMULA3.md in the corresponding source checkout.
Earlier checkpoints and the pinned external CAD originals are separate.
https://github.com/andrea-mucci/FormaCAD
"""
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in files.items()
    ).encode()
    with ZipFile(path, "w") as z:
        for k, v in files.items():
            z.writestr(ZipInfo(k), v, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    export(p.parse_args().output)
