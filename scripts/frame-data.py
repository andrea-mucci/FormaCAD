"""Package exact supervision and measure held-out clause predictions before geometric decoding."""

from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import (  # noqa: E402
    frame as f,
    frame_eval as ev,
    frame_data,
    general_data,
    unified_data,
    unified as u,
)


@torch.inference_mode()
def raw(model, examples):
    counts = Counter()
    for words, y, t in examples:
        r, h = model.net(u.encode(f.g.normalize_spatial(words), model.vocab)[None, :])
        roles = [v for v in y if v != -100]
        pred = [
            v
            for v, w in zip(r[0].argmax(-1).tolist(), f.g.normalize_spatial(words), strict=True)
            if w in ("@", "#")
        ]
        ok = roles == pred
        counts["roles_exact"] += ok
        counts["clauses"] += 1
        for name, head, label in zip(f.HEADS, h, t, strict=True):
            if label == -100:
                continue
            hit = int(head.argmax()) == label
            counts[name] += 1
            counts[name + "_correct"] += hit
            ok = ok and hit
        counts["all_heads_and_roles"] += ok
    return dict(counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    digest = hashlib.sha256()
    groups = defaultdict(list)
    seen = set()
    for source, split, e in f.supervision():
        digest.update(json.dumps([source, split, e]).encode())
        words, y, t = e
        if split == "train":
            seen.add(tuple(words))
        groups["tokens/" + split].append(
            json.dumps(dict(source=source, words=words, roles=y, tags=t))
        )
    for kind in ("cnn", "transformer"):
        if (
            digest.hexdigest()
            != json.loads((f.OUT / (kind + ".json")).read_text())["supervision_sha256"]
        ):
            raise ValueError("Supervision differs from " + kind)
    for source in (unified_data, general_data, frame_data):
        for r in source.data():
            if r["split"] in ("train", "validation"):
                groups["designs/" + r["split"]].append(json.dumps(r))
    examples = defaultdict(list)
    for family, r in ev.trials():
        groups["evaluation/" + family].append(json.dumps(r))
        if family in ("frames", "independent", "reflections"):
            examples[family].extend(f.labels(r))
    groups["evaluation/axis_probe"] = (f.OUT / "axis-probe.jsonl").read_text().splitlines()
    report = {}
    models = {k: f.load(path) for k, path in zip(ev.MODELS[1:], ev.FILES[1:], strict=True)}
    for family, rows in examples.items():
        report[family] = dict(
            seen_before_normalization=sum(tuple(w) in seen for w, _, _ in rows),
            **{k: raw(m, rows) for k, m in models.items()},
        )
    (f.OUT / "raw.json").write_text(json.dumps(report, indent=2) + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "x", ZIP_DEFLATED) as z:
        for path, lines in groups.items():
            z.writestr(path + ".jsonl", "\n".join(lines) + "\n")
        z.writestr(
            "labels.json",
            json.dumps(
                dict(
                    roles=f.ROLES,
                    role_maps=f.g.ROLE_MAPS,
                    heads=f.HEADS,
                    head_order=list(f.HEADS),
                    ignore=-100,
                ),
                indent=2,
            ),
        )
        for name in ("cnn.json", "transformer.json", "data-check.json", "raw.json"):
            z.write(f.OUT / name, name)
        for name in (
            "FRAME_DATA.md",
            "FRAME_GEOMETRY.md",
            "GENERAL_DATA.md",
            "UNIFIED_DATA.md",
            "AXIS_PROBE.md",
        ):
            z.write(ROOT / name, name)
        z.writestr(
            "README.md",
            """# Frame training and evaluation data

Use tokens/train.jsonl for fitting and tokens/validation.jsonl for checkpoint selection. Each record is one clause. The role list follows token order. The tags follow head_order in labels.json. A target of −100 is ignored. For concentric bosses role_maps translates the local field names to common diameter labels. A measurement becomes @ and a link becomes #. Numeric values are copied at decoding.

The designs folder contains complete generated requests. Replay and augmentation also supply isolated clauses. Keep every file in evaluation out of optimization. Historical targets use the original specialist schemas. The remaining sets use the shared schema. All evaluation rows include edit probes that the model never sees at inference. Source links in the guides refer to the project archive.
""",
        )


if __name__ == "__main__":
    main()
