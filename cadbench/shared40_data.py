"""Expand paired training and reserve unseen shapes before fitting either model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import torch

from . import shared39_cache as cache, intake39, fusion38_prepare as prep
from .organic16_mesh import check

d, tr = cache.d, cache.tr
START = dict(train=7100000, test=7300000)


def build(output, train, test, workers, starts=START):
    check(1 <= workers <= 8 and all(1 <= n <= 100000 for n in (train, test)), "invalid sizes")
    output.mkdir(parents=True, exist_ok=False)
    groups = {}
    with ProcessPoolExecutor(workers) as pool:
        for k, count in dict(train=train, test=test).items():
            groups[k] = []
            for r in pool.map(d.d.case, ((output, i) for i in range(starts[k], starts[k] + count))):
                groups[k].append(r)
                if len(groups[k]) % 32 == 0:
                    print(k, len(groups[k]), flush=True)
    tr.ft.validate(groups)
    d.d.f.o.write(output / "manifest.json", groups)


def read(root):
    return json.loads((root / "manifest.json").read_text())


def releases(batch, external, extra, dataset, hist, output, previous_indexes=()):
    s = prep.s
    protected = read(external)
    check(protected["role"] == "evaluation_only", "missing previous evaluation")
    required = set(
        protected["indexes"]
        + read(extra)["indexes"]
        + read(dataset)["protected_indexes"]
        + read(dataset)["training_indexes"]
    )
    required.update(previous_indexes)
    hist["previous_external"] = protected["rows"]
    info = {}
    seen = {r["grid"] for rows in hist.values() for r in rows}
    for role, name, policy in (
        ("evaluation_only", "evaluation", "evaluation-policy.json"),
        ("training", "training", "policy.json"),
    ):
        root = batch / name
        history = prep.paths(batch / (name + "-roots"))
        paths = history + [root / "bounded"]
        indexes = s.intake32.indexes(paths)
        check(
            len(set(indexes)) == len(indexes) and required <= set(indexes[:-1]), "missing exclusion"
        )
        train = role == "training"
        rows = intake39.cohort(root, train=train)
        # Reuse the completed local provenance replay when its ordered dependencies
        # still match. Mesh bytes and normalized geometry are checked again below.
        labels = batch / ("labels-" + name)
        if (labels / "manifest.json").exists():
            proof = read(labels)
            check(
                proof["schema"] == "formacad.private.children39.v1"
                and proof["role"] == role
                and proof["supervision_only"] is True
                and proof["redistribution"] == proof["weight_release"] == "deny"
                and proof["protected"] + [proof["index"]] == indexes
                and proof["credits"] == tr.digest(root / "CREDITS.txt")
                and proof["policy"] == tr.digest(batch / policy)
                and [(r["asset"], r["geometry"], r["license"]) for r in proof["rows"]]
                == [(r["asset_id"], key, r["rights"]["license"]) for r, key in rows],
                "changed provenance replay",
            )
            n = len(proof["rows"])
        else:
            n = s.intake32.verify(root, role, history, batch, policy=s.read(batch / policy))
        check(
            len(rows) == n > 0
            and (not train or all(r["rights"]["license"] == "CC BY-SA 4.0" for r, _ in rows)),
            "wrong release",
        )
        kept = []
        duplicate = []
        for row, key in rows:
            r = prep.data.cache(
                (output, "real", (root, row, key)), raster=intake39.raster, allow_full=True
            )
            if r["grid"] in seen and train:
                duplicate.append(key)
                continue
            seen.add(r["grid"])
            kept.append(r)
        check(indexes == s.intake32.indexes(paths), "changed release")
        required.update(indexes)
        info[name] = dict(indexes=indexes, rows=kept, duplicate=duplicate, role=role)
        hist["latest_" + name] = kept
    tr.ft.validate(hist)
    return info


def prepare(
    dataset, paired, views, joint, earlier, extra, old, parent, new, output, device, batch, external
):
    hashes = read(old)["hashes"]
    for key, root in dict(dataset=dataset, paired=paired, new=earlier, extra=extra).items():
        check(hashes[key] == tr.digest(root / "manifest.json"), "wrong source manifest")
    check(hashes["parent"] == tr.digest(parent), "wrong spatial parent")
    hist, prior = d.exclusions(dataset, paired, views, joint)
    hist["extra"] = read(extra)["rows"]
    d.validate(read(earlier), hist, prior)
    hist.update({f"previous_{k}": v for k, v in read(earlier).items()})
    groups = read(new)
    check(set(groups) == set(START), "wrong splits")
    hist.update(new_train=groups["train"], new_test=groups["test"])
    tr.ft.validate(hist)
    for k, rows in groups.items():
        check(
            len(rows) <= 100000
            and all(
                r["index"] == START[k] + i and r["key"] not in prior for i, r in enumerate(rows)
            ),
            "wrong or repeated shape",
        )
    output.mkdir(parents=True, exist_ok=False)
    model = cache.m.s.load(parent).to(device)
    files = {}
    info = releases(batch, external, extra, dataset, hist, output)
    for k, name in (("real", "training"), ("external", "evaluation")):
        path = output / (k + ".pt")
        torch.save(cache.collect(model, device, output, info[name]["rows"], True), path)
        files[k] = tr.digest(path)
    for k, rows in groups.items():
        path = output / (k + ".pt")
        torch.save(cache.collect(model, device, new, rows, False), path)
        files[k] = tr.digest(path)
    cache.q.tools34.save(
        output / "manifest.json",
        dict(
            private=True,
            redistribution="deny",
            weight_release="deny",
            old=tr.digest(old / "manifest.json"),
            new=tr.digest(new / "manifest.json"),
            releases=info,
            files=files,
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("build")
    a.set_defaults(run=build)
    a.add_argument("--output", type=Path, required=True)
    for k, n in dict(train=512, test=128, workers=2).items():
        a.add_argument("--" + k, type=int, default=n)
    b = sub.add_parser("prepare")
    b.set_defaults(run=prepare)
    keys = "dataset paired views joint earlier extra old parent new output batch external"
    for k in keys.split():
        b.add_argument("--" + k, type=Path, required=True)
    b.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = vars(p.parse_args())
    args.pop("run")(**args)
