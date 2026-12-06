"""Generate new paired fluted shapes and check prior shape exclusions."""

import formacad.data.sources as sources_module
import formacad.models.train_fusion as train_fusion_module
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

import formacad.data.paired_examples as paired_examples_module
import formacad.models.train_shared as train_shared_module  # noqa: F401  (legacy module export)
from formacad.data.mesh_io import check

START = dict(train=6100000, test=6300000)


def validate(groups, historical, prior):
    check(set(groups) == set(START), "invalid splits")
    for k, rows in groups.items():
        check(
            0 < len(rows) <= 100000
            and [r["index"] for r in rows] == list(range(START[k], START[k] + len(rows))),
            "invalid range",
        )
    train_fusion_module.validate(
        dict(**historical, new_train=groups["train"], new_test=groups["test"])
    )
    check(
        not prior.intersection(r["key"] for rows in groups.values() for r in rows), "previous shape"
    )


def exclusions(dataset, paired, views, joint):
    real = json.loads((dataset / "manifest.json").read_text())["groups"]
    pairs = json.loads((paired / "manifest.json").read_text())
    prior = set()
    for root in (views, joint):
        for split in ("train", "cal", "test"):
            with np.load(root / f"{split}.npz", allow_pickle=False) as a:
                prior.update(a["hashes"].tolist())
    return dict(**real, old_train=pairs["train"], old_test=pairs["test"]), prior


def build(dataset, paired, views, joint, output, train, test, workers):
    historical, prior = exclusions(dataset, paired, views, joint)
    check(1 <= workers <= 8 and 1 <= min(train, test) <= max(train, test) <= 100000, "bad sizes")
    output.mkdir(parents=True, exist_ok=False)
    groups = {}
    with ProcessPoolExecutor(workers) as pool:
        for split, n in (("train", train), ("test", test)):
            rows = []
            for row in pool.map(
                paired_examples_module.case,
                ((output, i) for i in range(START[split], START[split] + n)),
            ):
                rows.append(row)
                if len(rows) % 32 == 0:
                    print(split, len(rows), flush=True)
            groups[split] = rows
    validate(groups, historical, prior)
    sources_module.write(output / "manifest.json", groups)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "paired", "views", "joint", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    for k, n in (("train", 640), ("test", 96), ("workers", 2)):
        p.add_argument("--" + k, type=int, default=n)
    build(**vars(p.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"d": "paired_examples_module", "tr": "train_shared_module"}
)
