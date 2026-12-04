"""Export the exact token supervision, editable designs and evaluation prompts."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import general as g, general_data, unified_data, general_eval as ev  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    model = json.loads((g.OUT / "model.json").read_text())
    digest = hashlib.sha256()
    splits = defaultdict(list)
    clauses = set()
    for source, split, example in g.supervision():
        digest.update(json.dumps([source, split, example]).encode())
        words, roles, tags = example
        if split == "train":
            clauses.add(tuple(words))
        splits["tokens/" + split].append(
            json.dumps(dict(source=source, words=words, roles=roles, tags=tags))
        )
    if digest.hexdigest() != model["supervision_sha256"]:
        raise ValueError("Training labels differ from recorded checkpoint inputs.")
    for stream in (unified_data.data(), general_data.data()):
        for r in stream:
            if r["split"] in ("train", "validation"):
                splits["designs/" + r["split"]].append(json.dumps(r))
    overlap = defaultdict(Counter)
    for r in ev.trials():
        splits["evaluation/" + r["split"]].append(json.dumps(r))
        words = [tuple(w) for w, _ in g.parse(r["prompt"])]
        counts = overlap[r["split"]]
        counts["designs"] += 1
        counts["clauses"] += len(words)
        counts["seen_clauses"] += sum(w in clauses for w in words)
        counts["all_clauses_seen"] += all(w in clauses for w in words)
    (g.OUT / "overlap.json").write_text(json.dumps(overlap, indent=2) + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "x", ZIP_DEFLATED) as z:
        for name, lines in splits.items():
            z.writestr(name + ".jsonl", "\n".join(lines) + "\n")
        z.writestr(
            "labels.json",
            json.dumps(
                dict(
                    roles=g.ROLES,
                    role_maps=g.ROLE_MAPS,
                    heads=g.HEADS,
                    head_order=list(g.HEADS),
                    ignore=-100,
                ),
                indent=2,
            ),
        )
        for name in ("model.json", "data-check.json", "overlap.json"):
            z.write(g.OUT / name, name)
        for name in ("GENERAL_DATA.md", "UNIFIED_DATA.md", "ADVANCED_GEOMETRY.md"):
            z.write(ROOT / name, name)
        z.writestr(
            "README.md",
            """# Neural CAD supervision

Train only on tokens/train.jsonl. The validation file selects the checkpoint. Each row contains one clause, a role index per token and a list of categorical targets in head_order. Decode indices with labels.json. For concentric bosses, role_maps translates local CAD fields into common labels. The outer diameter uses mouth and the inner bore uses diameter. The value -100 masks an unused target. The @ marker represents a measurement and # represents a link. An explicit tilt has a degrees token before its measurement. The numeric value is copied separately when building the design.

The designs folder contains complete editable requests from both generators. Additional isolated paraphrase, replay and relative placement clauses appear only in the token files. Evaluation contains six separate sets. Keep their prompts, target requests, edits and bindings out of optimization. The historical specialist benchmarks and the source files linked in the guides are in the project archive.
""",
        )


if __name__ == "__main__":
    main()
