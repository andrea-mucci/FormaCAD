"""Export reproducible Gen-1 supervision separately from geometry evaluation prompts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import gen_data, gen_affine, gen_eval, context_eval  # noqa: E402


def write(output):
    root = ROOT / "results/gen"
    training = json.loads((root / "training.json").read_text())
    manifest = {}
    with ZipFile(output, "x", ZIP_DEFLATED) as z:

        def save(name, rows):
            raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
            z.writestr(name, raw)
            manifest[name] = dict(count=raw.count(b"\n"), sha256=sha256(raw).hexdigest())

        for split in ("train", "validation", "test"):
            rows = list(gen_data.data(split))
            if (
                split in training["data"]
                and sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
                != training["data"][split]
            ):
                raise ValueError("Supervision changed")
            save(split + ".jsonl", rows)
        save(
            "evaluation/history.jsonl", (dict(group=g, example=r) for g, r in context_eval.trials())
        )
        save("evaluation/language.jsonl", gen_eval.language_cases())
        save("evaluation/negative.jsonl", gen_eval.negatives())
        save("evaluation/formulas.jsonl", gen_affine.cases())
        for name in ("training.json", "exclude.txt", "blind.json"):
            z.write(root / name, name)
        z.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
        z.writestr(
            "README.txt",
            "Only train.jsonl trains the generative model. Validation selects the checkpoint. Keep test and evaluation records separate. Some evaluation prompts share layouts and wording. Use the matching FormaCAD project for tokenization, reference constructors and the earlier frozen model weights.\n",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    write(p.parse_args().output)
