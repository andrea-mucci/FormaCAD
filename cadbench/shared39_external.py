"""Score section masks on a later, verified evaluation-only release."""

import argparse
import os
from pathlib import Path

import torch

from . import intake39 as intake, shared39_eval as ev
from .organic16_mesh import check

s = intake.segment35
m = ev.m
tr = ev.tr


def prepare(batch, output):
    root = batch / "evaluation"
    history = [Path(v) for v in (batch / "evaluation-roots").read_text().splitlines()]
    paths = history + [root / "bounded"]
    before = s.intake32.indexes(paths)
    check(len(set(before)) == len(before), "repeated history")
    n = s.intake32.verify(
        root, "evaluation_only", history, batch, policy=s.read(batch / "evaluation-policy.json")
    )
    rows = intake.cohort(root, train=False)
    check(len(rows) == n > 0, "incomplete evaluation")
    output.mkdir(parents=True, exist_ok=False)
    records = [
        tr.f.data.cache((output, "real", (root, row, key)), raster=intake.raster, allow_full=True)
        for row, key in rows
    ]
    check(before == s.intake32.indexes(paths), "changed release")
    tr.q.tools34.save(
        output / "manifest.json",
        dict(private=True, role="evaluation_only", indexes=before, rows=records),
    )


@torch.inference_mode()
def score(cache, dataset, paired, new, extra, weights, output, device):
    check(not output.exists(), "choose a fresh report")
    manifest = s.read(cache / "manifest.json")
    training = s.read(extra / "manifest.json")
    before = manifest["indexes"]
    check(
        manifest["private"] is True
        and manifest["role"] == "evaluation_only"
        and set(training["indexes"]) <= set(before[:-1])
        and before[-1] not in before[:-1],
        "missing exclusions",
    )
    records = manifest["rows"]
    real = s.read(dataset / "manifest.json")["groups"]
    old = s.read(paired / "manifest.json")
    fresh = s.read(new / "manifest.json")
    tr.ft.validate(
        dict(
            **real,
            earlier=old["train"],
            paired=fresh["train"],
            extra=training["rows"],
            later=records,
        )
    )
    results = []
    for path in weights:
        info = torch.load(path, map_location="cpu", weights_only=True)
        for k, root in dict(extra=extra, dataset=dataset, paired=paired, new=new).items():
            check(info["parents"][k] == tr.digest(root / "manifest.json"), "wrong training release")
        net = m.load(path).to(device)
        scores = []
        for row in records:
            a = tr.f.data.read(cache, row)
            x = torch.stack(
                [torch.from_numpy(tr.f.data.view(a, k)) for k in tr.f.data.CONDITIONS]
            ).to(device)
            y = m.sections(torch.from_numpy(a["truth"])[None]).to(device)
            planes = m.evidence(net.field(x).sigmoid())
            _, maps, _ = net.bridge(torch.zeros(1, 11, 130, device=device), planes)
            scores.append(
                dict(raw=ev.overlap(planes[:, :2], y), learned=ev.overlap(maps.sigmoid(), y))
            )
        results.append(dict(weights=tr.digest(path), connected=net.connected, scores=scores))
    tr.q.tools34.save(output, dict(private=True, index=before[-1], results=results))


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("prepare")
    a.set_defaults(run=prepare)
    for k in ("batch", "output"):
        a.add_argument("--" + k, type=Path, required=True)
    b = sub.add_parser("score")
    b.set_defaults(run=score)
    for k in ("cache", "dataset", "paired", "new", "extra", "output"):
        b.add_argument("--" + k, type=Path, required=True)
    b.add_argument("--weights", type=Path, nargs="+", required=True)
    b.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = vars(p.parse_args())
    args.pop("run")(**args)
