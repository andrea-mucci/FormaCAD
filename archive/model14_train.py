"""Train on independently shuffled stock dimensions and feature fields."""

import argparse
from pathlib import Path
from random import Random
import torch

from . import model9 as m, model9_train, model12_data as data, model13, model13_train, model14
from .hybrid_native import require


def render(q, r):
    p = q["parameters"]

    def value(key, label, post=None):
        v = f"[{key}:{p[key]}]"
        unit = r.choice([" mm", ""]) if key.startswith("f") else " mm"
        options = [f"{label} {v}{unit}", f"{label} should be {v}{unit}", f"{v}{unit} for {label}"]
        if post:
            options.extend([f"{v}{unit} {post}"] * 2)
        return r.choice(options)

    fields = [
        value(k, k, a) for k, a in zip(("width", "depth", "thickness"), ("wide", "deep", "thick"))
    ]
    r.shuffle(fields)
    parts = [
        r.choice(["Start with a", "I need a", "Cut the", "Use a"])
        + " [plate:plate] "
        + ", ".join(fields)
    ]
    layout = []
    for i, f in enumerate(q["features"], 1):
        op = f["kind"]
        entries = []
        values = []
        for field in m.w.FIELDS[op]:
            k = f[field]
            label = "depth" if field == "recess" else field
            if k in p:
                values.append(p[k])
                entries.append(value(k, label, data.AFTER.get(field)))
            else:
                rel = q["relations"][k]
                neg = rel["scale"] < 0
                source = rel["source"]
                j = int(source[1])
                values.append(("-" if neg else "") + source)
                verb = r.choice(
                    ["negative of", "opposite to"]
                    if neg
                    else ["matching", "same as", "linked to", "equal to"]
                )
                ref = r.choice([f"feature {j}", f"the {data.ORDINAL[j]}"])
                entries.append(f"{label} [{k}:{verb} {ref}]")
        r.shuffle(entries)
        layout.append((op, *values))
        lead = r.choice(
            [
                "Next form a",
                "Please include a",
                "Following this operation make a",
                "Finish this with a",
                "Add a",
                "I also require another",
            ]
        )
        parts.append(f"{lead} [f{i}:{r.choice(data.NAMES[op])}], " + ", ".join(entries))
    row = data.old.annotated(
        ". ".join(parts) + ".", layout, p["width"], p["depth"], p["thickness"], 8
    )
    require(row["request"] == q, "Changed training graph.")
    return row


def training():
    r = Random(1401)
    for i, row in enumerate(model13_train.training()):
        yield render(row["request"], r) if i % 4 in (0, 1) else row


def train(path, extra=(), *, device="cpu", seed=1402, epochs=6, legacy_scan=False):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    reader = model13 if legacy_scan else model14
    rows = [m.encode_row(row, scanner=reader.scan) for row in training()]
    count = len(rows)
    for row in extra:
        require(
            reader.validate_labels(row) == row["spans"], "Extra annotations must replay exactly."
        )
        rows.append(m.encode_row(row, scanner=reader.scan))
    model9_train.fit(
        path,
        rows,
        count,
        epochs,
        dict(width=96, layers=2, max_features=8),
        lr=0.00085,
        device=device,
        batch_size=32,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--legacy-scan", action="store_true")
    a = p.parse_args()
    train(a.output, device=a.device, legacy_scan=a.legacy_scan)
