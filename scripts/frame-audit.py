"""Compile training and validation targets and independently rebuild a training sample."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench.design import build, compare_shapes  # noqa: E402
from cadbench.hybrid_data import worker  # noqa: E402
from cadbench.frame_data import COUNTS, data  # noqa: E402
from cadbench.unified_geometry import compile_graph, oracle  # noqa: E402


def sample(rows):
    """Balance attachment type and reflection, including both kinds of child together."""
    strata = {}
    for row in rows:
        if row["split"] != "train":
            continue
        features = row["request"]["features"]
        children = [f for f in features if "parent" in f]
        if children:
            mode = children[0]["kind"] if len(children) == 1 else "siblings"
            mirror = features[children[0]["parent"] - 1]["mirror"]
        else:
            mode = "compound"
            mirror = next(f["mirror"] for f in features if f["kind"] == "compound")
        strata.setdefault((mode, mirror), row)
    return [
        strata[k, m]
        for k in ("compound", "boss_hole", "boss_pocket", "siblings")
        for m in ("none", "x", "y", "both")
    ]


def verify(row):
    request = row["request"]
    try:
        graph = compile_graph(request)
        if not row.get("rebuild"):
            return None
        differences, bounds = [], []
        for edit in [{}, *request["edits"]]:
            actual = build(graph, edit or None)[0]
            match = compare_shapes(oracle(request, edit), actual)
            if not actual.isValid() or len(actual.Solids()) != 1 or not match["ok"]:
                raise ValueError(f"geometry mismatch for {edit}, {match.get('error')}")
            differences.append(match["relative_difference"])
            bounds.append(match["max_bound_error_mm"])
        return max(differences), max(bounds)
    except Exception as exc:
        raise RuntimeError(f"{row['id']} failed verification") from exc


def main():
    rows = [r for r in data() if r["split"] in ("train", "validation")]
    digest = hashlib.sha256()
    counts = {}
    for split in ("train", "validation"):
        subset = [r for r in rows if r["split"] == split]
        if len(subset) != COUNTS[split]:
            raise ValueError(f"incomplete {split} split")
        counts[split] = dict(
            rows=len(subset), edits=sum(len(r["request"]["edits"]) for r in subset)
        )
    for row in rows:
        digest.update(json.dumps(row, sort_keys=True).encode())
    selected = sample(rows)
    for row in selected:
        row["rebuild"] = True
    with ProcessPoolExecutor(max_workers=2, initializer=worker) as pool:
        checks = [v for v in pool.map(verify, rows, chunksize=4) if v is not None]
    if len(checks) != len(selected):
        raise ValueError("incomplete rebuild sample")
    report = dict(
        train_validation_sha256=digest.hexdigest(),
        compiled=counts,
        rebuilt_train=dict(
            method="First qualifying row per stratum, one for each combination of attachment type (no child, through hole, pocket or both siblings) and reflection mode of the parent boss or standalone compound hole. Compare each base and independent edit against the CadQuery workplane oracle and its analytic volume check.",
            rows=len(selected),
            edits=sum(len(r["request"]["edits"]) for r in selected),
            ids=[r["id"] for r in selected],
            feature_groups_by_kind=Counter(
                f["kind"] for r in selected for f in r["request"]["features"]
            ),
            max_relative_difference=max(d for d, _ in checks),
            max_bound_error_mm=max(b for _, b in checks),
        ),
        ok=True,
    )
    out = ROOT / "results/frame/data-check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
