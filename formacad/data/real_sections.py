"""Replay real releases and historical exclusions before training a shared editor."""

import formacad.data.feedback_examples as feedback_examples_module
import formacad.data.late_fusion_examples as late_fusion_examples_module
import formacad.models.measured_encoder as measured_encoder_module
import formacad.models.metric_encoder as metric_encoder_module
import formacad.data.metric_examples as metric_examples_module
import formacad.data.observation_cache as observation_cache_module
import formacad.data.shared_feedback_examples as shared_feedback_examples_module
import formacad.data.sources as sources_module
import argparse
import json
import os
from pathlib import Path

import torch

import formacad.models.feedback_encoder as feedback_encoder_module
import formacad.data.measurement_intake as measurement_intake_module
from formacad.data.mesh_io import check

read = metric_examples_module.read


def sources(old, previous, last, parent, dataset):
    roots = dict(old=old, previous=previous, last=last, dataset=dataset)
    hashes = {
        k: measured_encoder_module.digest(root / "manifest.json") for k, root in roots.items()
    }
    hashes["parent"] = measured_encoder_module.digest(parent)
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
        check(
            historical[k] == measured_encoder_module.digest(root / "manifest.json"),
            "changed historical release",
        )
    check(
        read(previous)["new"] == measured_encoder_module.digest(prior / "manifest.json")
        and read(last)["new"] == measured_encoder_module.digest(recent / "manifest.json"),
        "changed paired history",
    )
    groups = read(dataset)
    shared_feedback_examples_module.validate(groups)
    hist, excluded = late_fusion_examples_module.exclusions(fusion, paired, views, joint)
    fb = feedback_examples_module.manifest(feedback)
    excluded.update(r["key"] for k in shared_feedback_examples_module.START for r in fb[k])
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
        receipt = measurement_intake_module.receipt(
            batch / k, batch, json.loads((batch / policy).read_bytes()), role
        )
        check(json.loads(path.read_bytes()) == receipt, "changed notices")
        receipts[k] = measured_encoder_module.digest(path)
    output.mkdir(parents=True)
    info = metric_examples_module.releases(batch, external, extra, fusion, hist, output, indexes)
    net = metric_encoder_module.load(parent).to(device)
    files = {}
    for k, v in info.items():
        check(v["rows"], "empty release")
        path = output / (k + ".pt")
        torch.save(
            observation_cache_module.collect(net, device, output, v["rows"], True, legacy=False),
            path,
        )
        files[k] = measured_encoder_module.digest(path)
    check(hashes == sources(old, previous, last, parent, dataset), "changed sources")
    sources_module.write(
        output / "manifest.json",
        dict(
            **feedback_encoder_module.PRIVATE,
            hashes=hashes,
            feedback=measured_encoder_module.digest(feedback / "manifest.json"),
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


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "m": "feedback_encoder_module",
        "intake42": "measurement_intake_module",
        "s": "measured_encoder_module",
    },
)
