"""Compare standalone translators on exactly the same new sharing instructions."""

import argparse
from pathlib import Path
from . import bench3, gen_model, links2, links3


def evaluate():
    rows = links3.datasets()["test"]
    result = dict(weights=bench3.weights(), test_sha256=bench3.b.fingerprint(rows), n=len(rows))
    for name, path in [("links2", links2.WEIGHTS), ("links3", links3.WEIGHTS)]:
        model = gen_model.load(path)
        correct = rejected = 0
        for r in rows:
            try:
                correct += model.translate(r["text"], "link")["tokens"] == r["tokens"]
            except ValueError:
                rejected += 1
        result[name] = dict(
            correct=correct, rejected=rejected, wrong=len(rows) - correct - rejected
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    bench3.dump(p.parse_args().output, evaluate())
