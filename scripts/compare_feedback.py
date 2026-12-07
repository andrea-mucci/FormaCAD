"""Check a historical rebuild against trusted references, allowing only run accounting to vary."""

import argparse
import json
from pathlib import Path
import sys


def require(condition):
    if not condition:
        raise ValueError("historical rebuild mismatch")


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def compare_fit(left, right):
    import torch

    require(not left.samefile(right))
    pair = [torch.load(p, weights_only=True, map_location="cpu") for p in (left, right)]
    first, second = [item.pop("weights") for item in pair]
    for item in pair:
        for key in ("seconds", "peak_allocated"):
            item.pop(key)
    require(canonical(pair[0]) == canonical(pair[1]))
    require(bool(first) and first.keys() == second.keys())
    for name, tensor in first.items():
        other = second[name]
        require(tensor.dtype == other.dtype and torch.equal(tensor, other))
    return len(first)


def compare(study, reference, parents):
    from scripts.replay_feedback import verify
    from formacad.data.private_io import read_unique

    for root in (study, reference):
        verify(root, root, parents)
    tensors = 0
    for index in (1, 2):
        scores = [read_unique(root / f"score{index}.json") for root in (study, reference)]
        for arm in ("direct", "feedback"):
            path = Path(f"study{index}") / (arm + ".pt")
            tensors += compare_fit(study / path, reference / path)
            # verify() already checked each file digest. Elapsed time is serialized in it.
            for score in scores:
                score["weights"].pop(arm)
        require(canonical(scores[0]) == canonical(scores[1]))
    require((study / "summary.json").read_bytes() == (reference / "summary.json").read_bytes())
    return dict(fits=4, equal_tensors=tensors, equal_score_payloads=2, identical_summary=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "reference", "parents"):
        parser.add_argument(name, type=Path)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        result = compare(**vars(parser.parse_args()))
    except Exception:
        parser.exit(
            1, "Historical comparison failed. Check both complete local studies and parents.\n"
        )
    print(json.dumps(result))
