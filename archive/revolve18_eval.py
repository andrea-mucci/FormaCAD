"""Evaluate fixed-axis approximation on every accepted record, with optional native builds."""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from . import organic16 as o, revolve18 as r


def run(roots, out, native=False):
    out.mkdir(parents=True)
    rows = []
    for root in roots:
        for line in (root / "index.jsonl").read_text().splitlines():
            entry = json.loads(line, object_pairs_hook=o.unique)
            o.authorize(entry["provenance"])
            raw = o.blob(root, entry["file"], o.LIMIT)
            o.check(o.digest(raw) == entry["sha256"], "surface digest mismatch")
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                points = data["points_mm"]
            row = dict(asset_id=entry["asset_id"], ok=False)
            rows.append(row)
            try:
                recipe, report = r.fit(points)
                row.update(recipe=recipe, fit=report)
                if native:
                    path = out / f"part-{len(rows)}"
                    row["build"] = r.export(recipe, path, native=True)
                    row["reverse_sample_gap_fraction"] = r.reverse_gap(
                        points, report, path / "part.stl"
                    )
                    row["directory"] = path.name
                row["ok"] = True
            except (ValueError, RuntimeError) as exc:
                row["error"] = str(exc)
    good = [x["fit"] for x in rows if x["ok"]]
    o.check(good, "no successful fits")

    def distances(k):
        return np.array([x[k]["mean_fraction"] for x in good])

    a, b = distances("envelope"), distances("cylinder")
    result = dict(
        scope="Fixed Z axis. One fifth of each object's points held out. One-way distance to a filled surface, normalized by fit-box diagonal. Success means execution, not fidelity.",
        attempted=len(rows),
        completed=len(good),
        native=native,
        better_than_cylinder=int((a < b).sum()),
        median_envelope=float(np.median(a)),
        median_cylinder=float(np.median(b)),
        rows=rows,
    )
    o.write(out / "results.json", result)
    return {k: v for k, v in result.items() if k != "rows"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.dataset, args.output, args.native), indent=2))
