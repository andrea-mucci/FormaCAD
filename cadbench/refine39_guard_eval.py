"""Retrospective first-seed comparison on paired, already scored real fields."""

import argparse
import os
from pathlib import Path

import numpy as np

from . import fusion38_data, organic16 as o, organic37_capture, refine39_data as data
from . import refine39_eval as evaluate, refine39_guard as g, refine39_train as train
from .organic16_mesh import check


def run(dataset, fields, output):
    items, _ = train.rows(dataset)
    records = []
    check(not output.exists(), "choose fresh output")
    for directory, row in items:
        if row["group"] != "real_test":
            continue
        a = data.read(directory, row)
        for condition in fusion38_data.CONDITIONS:
            path = fields / row["key"] / condition
            linear, c, s, m = organic37_capture.archive(path / "linear.npz")
            pred, d, t, n = organic37_capture.archive(path / "adaptive.npz")
            check(
                np.array_equal(c, d)
                and np.array_equal(s, t)
                and np.array_equal(c, a["center"])
                and np.array_equal(s, a["span"])
                and m["weights"] == n["weights"]
                and m["available_xyz"]
                == n["available_xyz"]
                == fusion38_data.KEEP[fusion38_data.CONDITIONS.index(condition)].tolist(),
                "incompatible fields",
            )
            guarded = g.guard(linear, pred)
            scores = {
                name: evaluate.metrics(p, a["truth"], row["source"])
                for name, p in (("linear", linear), ("adaptive", pred), ("guarded", guarded))
            }
            records.append(
                dict(
                    key=row["key"],
                    condition=condition,
                    linear=m["source"],
                    adaptive=n["source"],
                    scores=scores,
                    proposed=int(((linear >= 0.5) != (pred >= 0.5)).sum()),
                    accepted=int(((linear >= 0.5) != (guarded >= 0.5)).sum()),
                )
            )
        print(len(records), flush=True)
    check(records, "missing real evaluation")
    summary = {
        name: {
            metric: float(np.mean([r["scores"][name][metric] for r in records]))
            for metric in ("iou", "boundary_f1", "grid_exact", "source_exact", "tunnels_exact")
        }
        for name in ("linear", "adaptive", "guarded")
    }
    o.write(output, dict(private=True, retrospective=True, records=records, summary=summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    for name in ("fields", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    os.umask(0o077)
    run(**vars(parser.parse_args()))
