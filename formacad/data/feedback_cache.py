"""Cache frozen proposals and renders independently of any recipe targets."""

import formacad.models.channel_edits as channel_edits_module
import formacad.data.fusion_examples as fusion_examples_module
import formacad.data.intent_examples as intent_examples_module
import formacad.models.late_fusion as late_fusion_module
import formacad.models.measured_encoder as measured_encoder_module
import formacad.models.metric_encoder as metric_encoder_module
import formacad.data.metric_examples as metric_examples_module
import formacad.data.paired_examples as paired_examples_module
import formacad.data.shared_feedback_examples as shared_feedback_examples_module
import formacad.data.sources as sources_module
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import torch

import formacad.models.feedback_encoder as feedback_encoder_module
import formacad.models.feedback_field as feedback_field_module
from formacad.data.mesh_io import check


def encode(job):
    root, row, fast = job
    a = fusion_examples_module.read(root, row)
    y = a.pop("truth")
    noisy = a.pop("noisy_truth")
    check(sources_module.digest(np.packbits(y).tobytes()) == row["grid"], "changed truth")
    result = []
    for obs, grid in ((a, y), (shared_feedback_examples_module.jitter(a, row["index"]), noisy)):
        if fast:
            x, t = None, intent_examples_module.observe(obs, partial=True)
        else:
            x, t, _, _ = paired_examples_module.encode(obs)
        result.append((obs, x, t, grid))
    return result


def describe(job):
    return feedback_encoder_module.descriptors(*job).numpy()


def finish(part):
    part["features"] = torch.from_numpy(np.stack([f.result() for f in part["features"]]))


@torch.inference_mode()
def build(dataset, parents, output, workers, device, fast=False):
    check(1 <= workers <= 8 and len(parents) > 0, "bad workers or parents")
    groups = metric_examples_module.read(dataset)
    shared_feedback_examples_module.validate(groups)
    before = [
        measured_encoder_module.digest(dataset / "manifest.json"),
        *[measured_encoder_module.digest(p) for p in parents],
    ]
    check(len(set(before)) == len(before), "duplicate parent")
    nets = [metric_encoder_module.load(p).to(device) for p in parents]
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
                    torch.stack([feedback_field_module.encode(a, device) for a in obs])
                    if fast
                    else torch.from_numpy(np.stack(x)).to(device)
                )
                t = torch.from_numpy(np.stack(t)).to(device)
                truth = late_fusion_module.sections(torch.tensor(np.stack(y), dtype=torch.float32))
                words = torch.zeros(
                    (len(t), channel_edits_module.LENGTH), dtype=torch.long, device=device
                )
                for net, parts in zip(nets, batches, strict=True):
                    planes = late_fusion_module.evidence(net.field(x).sigmoid())
                    tokens = net.bridge(t, planes)[0]
                    out = tuple(z.cpu() for z in net.editor(tokens, words))
                    drafts = [
                        feedback_encoder_module.decode(tuple(z[i : i + 1] for z in out))
                        for i in range(len(t))
                    ]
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
                for offset, condition in enumerate(shared_feedback_examples_module.CONDITIONS):
                    name = k + "_" + condition
                    path = output / str(i + 1) / (name + ".pt")
                    tensors = {
                        key: torch.cat([b[key][offset::2] for b in parts]) for key in parts[0]
                    }
                    torch.save(dict(ids=[r["index"] for r in rows], **tensors), path)
                    files[i][name] = measured_encoder_module.digest(path)
    check(
        before
        == [
            measured_encoder_module.digest(dataset / "manifest.json"),
            *[measured_encoder_module.digest(p) for p in parents],
        ],
        "changed inputs",
    )
    for i, p in enumerate(parents):
        sources_module.write(
            output / str(i + 1) / "manifest.json",
            dict(
                **feedback_encoder_module.PRIVATE,
                parent=before[i + 1],
                dataset=before[0],
                fast=fast,
                files=files[i],
            ),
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


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "m": "feedback_encoder_module",
        "shared42_field": "feedback_field_module",
        "s": "measured_encoder_module",
        "d": "shared_feedback_examples_module",
    },
)
