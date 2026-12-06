"""Cache frozen proposals and renders independently of any recipe targets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import torch

from . import shared42 as m, shared42_field
from .organic16_mesh import check

s, d = m.s, m.data


def encode(job):
    root, row, fast = job
    a = d.d.f.read(root, row)
    y = a.pop("truth")
    noisy = a.pop("noisy_truth")
    check(d.d.f.o.digest(np.packbits(y).tobytes()) == row["grid"], "changed truth")
    result = []
    for obs, grid in ((a, y), (d.jitter(a, row["index"]), noisy)):
        if fast:
            x, t = None, d.j.observe(obs, partial=True)
        else:
            x, t, _, _ = d.d.encode(obs)
        result.append((obs, x, t, grid))
    return result


def describe(job):
    return m.descriptors(*job).numpy()


def finish(part):
    part["features"] = torch.from_numpy(np.stack([f.result() for f in part["features"]]))


@torch.inference_mode()
def build(dataset, parents, output, workers, device, fast=False):
    check(1 <= workers <= 8 and len(parents) > 0, "bad workers or parents")
    groups = s.data.read(dataset)
    d.validate(groups)
    before = [s.digest(dataset / "manifest.json"), *[s.digest(p) for p in parents]]
    check(len(set(before)) == len(before), "duplicate parent")
    nets = [s.m.load(p).to(device) for p in parents]
    output.mkdir(parents=True)
    files = [{} for _ in parents]
    for i in range(len(parents)):
        (output / str(i + 1)).mkdir()
    with ProcessPoolExecutor(workers) as pool:
        for k, rows in groups.items():
            batches = [[] for _ in parents]
            # Prefetch only a bounded number of full field tensors.
            pending = list(pool.submit(encode, (dataset, r, fast)) for r in rows[:16])
            for n in range(0, len(rows), 8):
                items = sum((future.result() for future in pending[:8]), [])
                pending = pending[8:] + [
                    pool.submit(encode, (dataset, r, fast)) for r in rows[n + 16 : n + 24]
                ]
                obs, x, t, y = zip(*items, strict=True)
                x = (
                    torch.stack([shared42_field.encode(a, device) for a in obs])
                    if fast
                    else torch.from_numpy(np.stack(x)).to(device)
                )
                t = torch.from_numpy(np.stack(t)).to(device)
                truth = s.m.base.sections(torch.tensor(np.stack(y), dtype=torch.float32))
                words = torch.zeros((len(t), m.q.m.LENGTH), dtype=torch.long, device=device)
                for net, parts in zip(nets, batches, strict=True):
                    planes = s.m.base.evidence(net.field(x).sigmoid())
                    tokens = net.bridge(t, planes)[0]
                    out = tuple(z.cpu() for z in net.editor(tokens, words))
                    drafts = [m.decode(tuple(z[i : i + 1] for z in out)) for i in range(len(t))]
                    features = list(
                        pool.submit(describe, pair) for pair in zip(drafts, obs, strict=True)
                    )
                    parts.append(
                        dict(t=t.cpu(), planes=planes.cpu(), truth=truth, features=features)
                    )
                # Overlap CPU rendering with the next batch of field inference.
                for parts in batches:
                    if len(parts) > 1:
                        finish(parts[-2])
                if n % 32 == 0:
                    print(k, n, flush=True)
            for i, parts in enumerate(batches):
                finish(parts[-1])
                for offset, condition in enumerate(d.CONDITIONS):
                    name = k + "_" + condition
                    path = output / str(i + 1) / (name + ".pt")
                    tensors = {
                        key: torch.cat([b[key][offset::2] for b in parts]) for key in parts[0]
                    }
                    torch.save(dict(ids=[r["index"] for r in rows], **tensors), path)
                    files[i][name] = s.digest(path)
    check(
        before == [s.digest(dataset / "manifest.json"), *[s.digest(p) for p in parents]],
        "changed inputs",
    )
    for i, p in enumerate(parents):
        m.f.organic16.write(
            output / str(i + 1) / "manifest.json",
            dict(**m.PRIVATE, parent=before[i + 1], dataset=before[0], fast=fast, files=files[i]),
        )


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--parents", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--fast", action="store_true")
    build(**vars(p.parse_args()))
