"""Freeze new captures, Gen-40 editable drafts and their registered renders."""

import formacad.models.channel_edits as channel_edits_module
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import numpy as np
import torch

import formacad.models.channel_encoder as channel_encoder_module
import formacad.data.intent_examples as intent_examples_module
import formacad.data.sources as sources_module
import formacad.data.fluted as fluted_module
import formacad.data.paired_examples as paired_examples_module
import formacad.models.late_fusion as late_fusion_module
import formacad.models.metric_encoder as metric_encoder_module
from formacad.eval.occupancy_benchmark import digest
from formacad.data.mesh_io import check, depth_views

START = dict(train=8100000, test=8300000)
PRIVATE = dict(private=True, redistribution="deny", weight_release="deny")


@torch.inference_mode()
def predict(net, obs):
    x, t, _, _ = paired_examples_module.encode(obs)
    prob = net.field(torch.from_numpy(x)[None]).sigmoid()
    features, _, _ = net.bridge(torch.from_numpy(t)[None], late_fusion_module.evidence(prob))
    _, s, lobes, p = net.editor(
        features, torch.zeros((1, channel_edits_module.LENGTH), dtype=torch.long)
    )
    return channel_encoder_module.recipe(s.argmax().item(), lobes.argmax().item(), p[0].numpy())


def render(recipe, obs):
    d, m, _ = depth_views(
        fluted_module.mesh(recipe),
        dict(center_mm=obs["center_mm"], extent_mm=[float(obs["pitch_mm"]) * 62] * 3),
    )
    return dict(depth_mm=d, mask=m, center_mm=obs["center_mm"], pitch_mm=obs["pitch_mm"])


@lru_cache(maxsize=1)
def model(path):
    torch.set_num_threads(1)
    return metric_encoder_module.load(path)


def case(job):
    editor, folder, index = job
    recipe = fluted_module.design(index)
    meta, a = fluted_module.sample(recipe)
    a.pop("triangles_mm")
    obs = intent_examples_module.degraded(a, np.random.default_rng([41, index]))
    draft = predict(model(editor), obs)
    image = render(draft, obs)
    path = folder / f"{index}.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **obs, render_depth=image["depth_mm"], render_mask=image["mask"])
    return dict(index=index, key=meta["normalized_sha256"], draft=draft, sha256=digest(path))


def validate(meta):
    check(all(meta.get(k) == v for k, v in PRIVATE.items()), "restricted dataset required")
    seen = set()
    for split, start in START.items():
        rows = meta[split]
        check(0 < len(rows) <= 100000, "invalid split")
        for i, r in enumerate(rows):
            check(r["index"] == start + i and r["key"] not in seen, "duplicate or wrong split")
            seen.add(r["key"])


def read(root, row):
    path = root / f"{row['index']}.npz"
    check(digest(path) == row["sha256"], "changed capture")
    with np.load(path, allow_pickle=False) as a:
        obs = dict(a)
    image = dict(
        depth_mm=obs.pop("render_depth"),
        mask=obs.pop("render_mask"),
        center_mm=obs["center_mm"],
        pitch_mm=obs["pitch_mm"],
    )
    return obs, image


def manifest(root):
    meta = json.loads((root / "manifest.json").read_text())
    validate(meta)
    return meta


def build(editor, output, train, test, workers):
    check(
        1 <= workers <= 8 and 1 <= min(train, test) <= max(train, test) <= 100000, "invalid counts"
    )
    output.mkdir(parents=True, mode=0o700)
    meta = dict(**PRIVATE, editor=digest(editor))
    with ProcessPoolExecutor(workers) as pool:
        for split, count in dict(train=train, test=test).items():
            rows = meta[split] = []
            for row in pool.map(case, ((editor, output, START[split] + i) for i in range(count))):
                rows.append(row)
                if len(rows) % 32 == 0:
                    print(split, len(rows), flush=True)
    validate(meta)
    check(digest(editor) == meta["editor"], "changed editor")
    sources_module.write(output / "manifest.json", meta)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("editor", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    for k, n in dict(train=640, test=96, workers=2).items():
        p.add_argument("--" + k, type=int, default=n)
    build(**vars(p.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "j": "channel_encoder_module",
        "joint37_data": "intent_examples_module",
        "organic16": "sources_module",
        "organic28": "fluted_module",
        "shared38_data": "paired_examples_module",
        "shared39": "late_fusion_module",
        "shared40": "metric_encoder_module",
    },
)
