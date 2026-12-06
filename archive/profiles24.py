"""Compare registered section counts on the same project selection as the CAD benchmark."""

import argparse
import json
import os
from pathlib import Path

import torch

from . import benchmark23, learn18_data, observations23, organic16 as o, topology23 as t, unified24
from .organic16_mesh import check, targets


def run(root, previous, primary, adapted, output):
    index = o.digest((root / "bounded/index.jsonl").read_bytes())
    manifest = json.loads((adapted.parent / "manifest.json").read_text())
    check(
        index in manifest["protected_indexes"]
        and manifest["parent"] == o.digest(primary.read_bytes()),
        "unprotected release or changed parent",
    )
    prior = t.load(previous)
    models = dict(primary=unified24.load(primary), adapted=unified24.load(adapted))
    output.mkdir(parents=True)
    rows = []
    for row, fp in benchmark23.release(root, per_project=True):
        tri = learn18_data.triangles(root, row)
        meta, a = targets(tri)
        check(meta["normalized_sha256"] == fp, "changed source")
        x = observations23.features(a)
        predictions = {
            k: t.unpack(v[0].numpy())
            for k, v in t.profiles(prior, torch.from_numpy(x)[None]).items()
        }
        predictions["previous"] = predictions.pop("network")
        predictions.update({k: unified24.decode(m, x) for k, m in models.items()})
        truth = t.reference(tri)
        rows.append(
            dict(
                project=row["project_id"],
                **{k: benchmark23.profile(truth, v) for k, v in predictions.items()},
            )
        )
    scores = {
        k: dict(correct=sum(r[k] for r in rows), exact=sum(r[k] == 8 for r in rows))
        for k in predictions
    }
    result = dict(projects=len(rows), sections=8 * len(rows), scores=scores)
    o.write(
        output / "cases.json",
        dict(
            index=index,
            rows=rows,
            weights=[o.digest(f.read_bytes()) for f in (previous, primary, adapted)],
        ),
    )
    o.write(output / "summary.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "primary", "adapted", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    os.umask(0o077)
    torch.set_num_threads(1)
    print(run(**vars(p.parse_args())))
