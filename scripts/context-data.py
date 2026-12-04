"""Export the exact operation-level supervision, held-out tasks and provenance."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import context_data, context_eval, context_links, frame_data  # noqa: E402


def write(path):
    root = ROOT / "results/context"
    training = json.loads((root / "training.json").read_text())
    manifest = {}
    with ZipFile(path, "x", ZIP_DEFLATED) as z:

        def save(name, rows):
            raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
            z.writestr(name, raw)
            manifest[name] = dict(rows=raw.count(b"\n"), sha256=sha256(raw).hexdigest())

        for split in ("train", "validation"):
            rows = [r for r in frame_data.data() if r["split"] == split] + list(
                context_data.data(split)
            )
            digest = sha256()
            for row in rows:
                digest.update(json.dumps(row, sort_keys=True).encode())
            if digest.hexdigest() != training["data"][split]["sha256"]:
                raise ValueError("Changed training inputs")
            save(split + ".jsonl", rows)
        save("evaluation.jsonl", (dict(group=g, example=r) for g, r in context_eval.trials()))
        save("links.jsonl", context_links.cases())
        z.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
        for name in ("training.json", "data-check.json", "transfer.json"):
            z.write(root / name, name)
        z.write(ROOT / "CONTEXT_DATA.md", "CONTEXT_DATA.md")
        z.writestr(
            "README.txt",
            "The train and validation files contain the operation transformer inputs and labels in training order before batching. The frozen clause CNN comes from the previous milestone. Keep evaluation, link and transfer cases out of training. Use the matching project archive for code, checkpoints, reference constructors and complete benchmark results.\n",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    write(p.parse_args().output)
