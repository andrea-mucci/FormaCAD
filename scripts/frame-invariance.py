"""Check whether unit spelling and stock-clause order preserve the predicted editable request."""

from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench import frame as f, frame_eval as ev  # noqa: E402


def convert(match):
    if not match[1]:
        return match[0]
    v = Decimal(match[1]) * f.u.UNITS[match[2].lower()]
    if match[2].lower() == "cm":
        return format(v, "f") + " mm"
    return format(v / 10, "f") + " cm"


def variants(prompt):
    parts = re.split(r";|\.(?!\d)", prompt.strip().removesuffix("."))
    return dict(
        units=f.g.MARK.sub(convert, prompt),
        stock_last=". ".join([s.strip() for s in parts[1:] + parts[:1]]) + ".",
    )


def main():
    torch.set_num_threads(1)
    models = {k: f.load(p) for k, p in zip(ev.MODELS[1:], ev.FILES[1:], strict=True)}
    report = {}
    for group, row in ev.trials():
        if group not in ("frames", "independent", "reflections"):
            continue
        target = row["request"] | dict(edits=[])
        for name, model in models.items():
            original = ev.ge.predict(model, row["prompt"]).get("request")
            c = report.setdefault(group, {}).setdefault(name, Counter())
            c["total"] += 1
            c["original_returned"] += original is not None
            c["original_exact_request"] += original == target
            for change, prompt in variants(row["prompt"]).items():
                result = ev.ge.predict(model, prompt).get("request")
                c[change + "_identical_returned_request"] += (
                    original is not None and result == original
                )
                c[change + "_exact_request"] += result == target
    (f.OUT / "invariance.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
