"""Score frozen attention checkpoints by project on a private evaluation release."""

import argparse
import json
import os
from pathlib import Path

from . import adaptive25, benchmark23, learn18_data, organic16, topology23
from .organic16_mesh import check, inspect, targets


def evaluate(root, weights, output):
    from .adapt25 import check_release

    for path in weights:
        check_release(path, root)
    models = [adaptive25.load(f) for f in weights]
    totals = [
        dict(sections=0, exact=0, projects=0, checkpoint=organic16.digest(f.read_bytes()))
        for f in weights
    ]
    for row, fp in benchmark23.release(root, per_project=True):
        tri = learn18_data.triangles(root, row)
        check(inspect(tri)[0]["normalized_sha256"] == fp, "changed mesh")
        arrays = targets(tri)[1]
        predictions = [adaptive25.predict_registered(m, arrays) for m in models]
        truth = topology23.reference(tri)
        for total, pred in zip(totals, predictions, strict=True):
            n = benchmark23.profile(truth, pred)
            total["sections"] += n
            total["exact"] += int(n == 8)
            total["projects"] += 1
    check(totals and totals[0]["projects"], "empty evaluation")
    with output.open("x") as stream:
        json.dump(
            dict(
                index=organic16.digest((root / "bounded/index.jsonl").read_bytes()), models=totals
            ),
            stream,
            indent=2,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    evaluate(**vars(parser.parse_args()))
