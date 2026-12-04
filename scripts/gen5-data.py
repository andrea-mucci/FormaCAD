"""Package only attributed training excerpts with pinned originals and their notices for local study."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def package(repo, train, output):
    manifest = json.loads((ROOT / "results/gen5/human/source.json").read_text())
    rev = manifest["revision"]
    rows = [json.loads(s) for s in train.read_text().splitlines()]
    expected = [r for r in manifest["rows"] if r["split"] == "train"]
    if not rows or [{k: v for k, v in r.items() if k != "text"} for r in rows] != expected:
        raise ValueError("Supply the verified public training export only.")

    def original(name):
        return subprocess.check_output(["git", "-C", str(repo), "show", rev + ":" + name])

    files = {
        "training.jsonl": train.read_bytes(),
        "HUMAN5.md": (ROOT / "HUMAN5.md").read_bytes(),
        "upstream/LICENSE": original("LICENSE"),
        "upstream/AUTHORS.md": original("AUTHORS.md"),
        "LGPL-2.1.txt": (ROOT / "results/gen5/human/LGPL-2.1.txt").read_bytes(),
    }
    for r in rows:
        name = "upstream/" + r["path"]
        if name not in files:
            files[name] = original(r["path"])
        if (
            sha256(files[name]).hexdigest() != r["file_sha256"]
            or sha256(r["text"].encode()).hexdigest() != r["text_sha256"]
        ):
            raise ValueError("Source or excerpt changed")
    files["README.txt"] = (
        "FormaCAD Gen-5 question adviser training data for local study.\n"
        "training.jsonl contains normalized, labelled excerpts with attribution and original line spans. "
        "Use only these records for training. The upstream directory preserves complete original files "
        "and notices. It is reference material and may contain held-out text. Keep it out of training. "
        "Read the source-specific notices and HUMAN5.md before redistributing.\n"
        + manifest["cadquery"]
        + "/tree/"
        + rev
        + "\n"
    ).encode()
    files["SHA256SUMS"] = "".join(
        sha256(v).hexdigest() + "  " + k + "\n" for k, v in sorted(files.items())
    ).encode()
    with ZipFile(output, "x") as z:
        for name, data in sorted(files.items()):
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    print(len(rows), "attributed training excerpts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("train", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    package(a.repo, a.train, a.output)
