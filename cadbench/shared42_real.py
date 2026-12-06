"""Replay real releases and historical exclusions before training a shared editor."""

import argparse
import json
import os
from pathlib import Path

import torch

from . import shared42 as m, intake42
from .organic16_mesh import check

s = m.s
read = s.data.read


def sources(old, previous, last, parent, dataset):
    roots = dict(old=old, previous=previous, last=last, dataset=dataset)
    hashes = {k: s.digest(root / "manifest.json") for k, root in roots.items()}
    hashes["parent"] = s.digest(parent)
    meta = torch.load(parent, map_location="cpu", weights_only=True)
    chain = read(last)["hashes"]
    check(
        meta["generation"] == 41
        and meta["arm"] == "metric"
        and meta["hashes"] == dict(chain, cache=hashes["last"])
        and chain["old"] == hashes["old"] == read(previous)["old"]
        and chain["previous"] == hashes["previous"],
        "changed parent or history",
    )
    return hashes


def prepare(
    old,
    previous,
    last,
    parent,
    dataset,
    fusion,
    paired,
    views,
    joint,
    earlier,
    extra,
    prior,
    recent,
    feedback,
    batch,
    external,
    output,
    device,
):
    hashes = sources(old, previous, last, parent, dataset)
    historical = read(old)["hashes"]
    for k, root in dict(dataset=fusion, paired=paired, new=earlier, extra=extra).items():
        check(historical[k] == s.digest(root / "manifest.json"), "changed historical release")
    check(
        read(previous)["new"] == s.digest(prior / "manifest.json")
        and read(last)["new"] == s.digest(recent / "manifest.json"),
        "changed paired history",
    )
    groups = read(dataset)
    m.data.validate(groups)
    hist, excluded = s.data.d.exclusions(fusion, paired, views, joint)
    fb = m.f.data.manifest(feedback)
    excluded.update(r["key"] for k in m.data.START for r in fb[k])
    check(
        not any(r["key"] in excluded for rows in groups.values() for r in rows), "historical shape"
    )
    hist["extra"] = read(extra)["rows"]
    for i, root in enumerate((earlier, prior, recent, dataset)):
        hist.update({f"paired_{i}_{k}": rows for k, rows in read(root).items()})
    indexes = set()
    for i, root in enumerate((previous, last)):
        for k, v in read(root)["releases"].items():
            indexes.update(v["indexes"])
            hist[f"release_{i}_{k}"] = v["rows"]
    receipts = {}
    for k, role, policy in (
        ("training", "training", "policy.json"),
        ("evaluation", "evaluation_only", "evaluation-policy.json"),
    ):
        path = batch / (k + "-notices.json")
        receipt = intake42.receipt(
            batch / k, batch, json.loads((batch / policy).read_bytes()), role
        )
        check(json.loads(path.read_bytes()) == receipt, "changed notices")
        receipts[k] = s.digest(path)
    output.mkdir(parents=True)
    info = s.data.releases(batch, external, extra, fusion, hist, output, indexes)
    net = s.m.load(parent).to(device)
    files = {}
    for k, v in info.items():
        check(v["rows"], "empty release")
        path = output / (k + ".pt")
        torch.save(s.c.collect(net, device, output, v["rows"], True, legacy=False), path)
        files[k] = s.digest(path)
    check(hashes == sources(old, previous, last, parent, dataset), "changed sources")
    m.f.organic16.write(
        output / "manifest.json",
        dict(
            **m.PRIVATE,
            hashes=hashes,
            feedback=s.digest(feedback / "manifest.json"),
            releases=info,
            notices=receipts,
            files=files,
        ),
    )


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "old previous last parent dataset fusion paired views joint earlier extra "
        "prior recent feedback batch external output"
    ).split():
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    prepare(**vars(p.parse_args()))
