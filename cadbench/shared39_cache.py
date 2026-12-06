"""Cache frozen field evidence once per parent for paired training and evaluation."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import shared39 as m, shared39_data as d
from .organic16_mesh import check

tr = d.tr
q = m.q


def lineage(dataset, paired, views, joint, new, extra, parent, field, editor):
    real, pairs = tr.inputs(dataset, paired, field, editor)
    tr.verify_pairs(views, editor, paired, pairs)
    groups = json.loads((new / "manifest.json").read_text())
    historical, prior = d.exclusions(dataset, paired, views, joint)
    if extra is not None:
        ext = json.loads((extra / "manifest.json").read_text())
        check(
            ext["private"] is True
            and ext["weight_release"] == ext["redistribution"] == "deny"
            and ext["license"] == "CC BY-SA 4.0",
            "wrong extra release",
        )
        real["extra"] = ext["rows"]
        historical["extra"] = ext["rows"]
    d.validate(groups, historical, prior)
    hashes = dict(
        dataset=tr.digest(dataset / "manifest.json"),
        paired=tr.digest(paired / "manifest.json"),
        field=tr.digest(field),
        editor=tr.digest(editor),
    )
    meta = torch.load(parent, map_location="cpu", weights_only=True)
    check(all(meta[k] == v for k, v in hashes.items()), "wrong spatial parent")
    hashes.update(
        extra=tr.digest(extra / "manifest.json") if extra else None,
        parent=tr.digest(parent),
        new=tr.digest(new / "manifest.json"),
    )
    return hashes, real, pairs, groups


@torch.no_grad()
def collect(model, device, root, rows, real, legacy=True):
    data = []
    scores = []
    for i, row in enumerate(rows):
        a = tr.f.data.read(root, row)
        check(tr.f.o.digest(np.packbits(a["truth"]).tobytes()) == row["grid"], "changed grid")
        if real:
            modes = tr.f.data.CONDITIONS
            x = np.stack([tr.f.data.view(a, mode) for mode in modes])
        else:
            x = a["x"][None]
        grid, mixed = model.field(torch.from_numpy(x).to(device), return_features=True)
        grid = grid.cpu()
        y = torch.as_tensor(a["truth"], dtype=torch.float32)[None].expand(len(x), -1, -1, -1)
        data.append((m.evidence(grid.sigmoid()), m.sections(y), m.sections(grid.sigmoid())))
        if not real:
            old = (
                model.connect(torch.from_numpy(a["t"])[None].to(device), mixed).cpu()[0]
                if legacy
                else None
            )
            scores.append((a["t"], row["index"], old))
        if (i + 1) % 128 == 0:
            print(i + 1, flush=True)
    planes, truth, raw = [torch.cat(z) for z in zip(*data, strict=True)]
    out = dict(planes=planes, truth=truth, raw=raw)
    if scores:
        t, ids, old = zip(*scores, strict=True)
        out.update(t=torch.from_numpy(np.stack(t)), ids=list(ids))
        if legacy:
            out["old"] = torch.stack(old)
    return out


def run(dataset, paired, views, joint, new, extra, parent, field, editor, output, device):
    hashes, real, pairs, groups = lineage(
        dataset, paired, views, joint, new, extra, parent, field, editor
    )
    output.mkdir(parents=True, exist_ok=False)
    model = m.s.load(parent).to(device)
    files = {}
    for name, root, rows, is_real in (
        ("real", dataset / "cache", real["train"], True),
        ("extra", extra, real.get("extra"), True),
        (
            "real_test",
            dataset / "cache",
            sum((real[k] for k in ("evaluation", "organic-release", "git")), []),
            True,
        ),
        ("old_train", paired, pairs["train"], False),
        ("old_test", paired, pairs["test"], False),
        ("train", new, groups["train"], False),
        ("test", new, groups["test"], False),
    ):
        if rows is None:
            continue
        print(name, len(rows), flush=True)
        path = output / (name + ".pt")
        torch.save(collect(model, device, root, rows, is_real), path)
        files[name] = tr.digest(path)
    q.tools34.save(
        output / "manifest.json",
        dict(
            private=True, redistribution="deny", weight_release="deny", hashes=hashes, files=files
        ),
    )


def read(root, name):
    meta = json.loads((root / "manifest.json").read_text())
    check(
        meta["private"] is True and meta["redistribution"] == meta["weight_release"] == "deny",
        "missing restrictions",
    )
    path = root / (name + ".pt")
    check(tr.digest(path) == meta["files"][name], "changed cache")
    return torch.load(path, map_location="cpu", weights_only=True)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "dataset",
        "paired",
        "views",
        "joint",
        "new",
        "parent",
        "field",
        "editor",
        "output",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--extra", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(**vars(p.parse_args()))
